"""照片转图纸与已有网格图纸识别的 Python 接口。"""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from math import ceil, floor

import numpy as np
from PIL import Image, ImageOps

from .cell_ocr import CellOCR, read_cell_codes
from .dense_cells import page_matches, read_printed, regular_samples
from .grid import GridDetectionError, locate_grid
from .legend import Legend, LegendGridEvidence, OCRUnavailableError, read_legend
from .numbered_grid import strip_scales
from .palette import EXAMPLE_PALETTE, Palette, Swatch
from .screenshot import prepare_screenshot


@dataclass(frozen=True)
class Pattern:
    codes: list[list[str | None]]
    counts: dict[str, int]

    @property
    def rows(self) -> int:
        return len(self.codes)

    @property
    def columns(self) -> int:
        return len(self.codes[0])

    def to_payload(self, palette: Palette) -> dict:
        return {"palette": palette.name, "rows": self.rows, "columns": self.columns, **asdict(self)}


@dataclass(frozen=True)
class UncertainCell:
    row: int
    column: int
    code: str | None
    confidence: float


@dataclass(frozen=True)
class SuspiciousCell(UncertainCell):
    candidate_codes: list[str | None]
    reasons: list[str]


@dataclass(frozen=True)
class ColorStat:
    code: str
    recognized: int
    legend: int | None
    delta: int | None


@dataclass(frozen=True)
class HintCell:
    row: int
    column: int
    basis: str


@dataclass(frozen=True)
class MissingColorHint:
    code: str
    missing_count: int
    candidate_cells: list[HintCell]


@dataclass(frozen=True)
class Recognition(Pattern):
    confidence: list[list[float]]
    low_confidence: list[UncertainCell]
    x_lines: list[float]
    y_lines: list[float]
    image_to_grid: list[list[float]]
    blank_code: str | None
    color_stats: list[ColorStat]
    legend: Legend
    suspicious_cells: list[SuspiciousCell]
    missing_color_hints: list[MissingColorHint]
    confidence_threshold: float
    review_limit: int | None
    suspicious_total: int
    status: str = "ok"
    model_version: str = "core-review-v8"
    cell_ocr: CellOCR = CellOCR("not_found")

    def to_payload(self, palette: Palette) -> dict:
        payload = super().to_payload(palette)
        if not self.legend.unread_slots:
            payload["legend"].pop("unread_slots")
        return payload


DEFAULT_CONFIDENCE_THRESHOLD = 0.70
DEFAULT_REVIEW_LIMIT = 40
_LUMA = np.array([0.299, 0.587, 0.114])


def _rgb_image(image: Image.Image) -> Image.Image:
    oriented = ImageOps.exif_transpose(image)
    if "A" in oriented.getbands() or "a" in oriented.getbands() or "transparency" in oriented.info:
        background = Image.new("RGBA", oriented.size, "white")
        return Image.alpha_composite(background, oriented.convert("RGBA")).convert("RGB")
    return oriented.convert("RGB")


def _codes(indices: np.ndarray, palette: Palette) -> list[list[str]]:
    codes = np.asarray([color.code for color in palette.colors])
    return codes[indices].tolist()


def _counts(codes: list[list[str | None]]) -> dict[str, int]:
    return dict(sorted(Counter(code for row in codes for code in row if code is not None).items()))


def photo_to_pattern(
    image: Image.Image, columns: int, rows: int, palette: Palette = EXAMPLE_PALETTE,
) -> Pattern:
    """按目标宽高比居中裁剪，用 BOX 像素化并统计每种色号的颗数。"""
    if columns < 1 or rows < 1:
        raise ValueError("目标格数的宽和高都必须为正整数")
    resized = ImageOps.fit(_rgb_image(image), (columns, rows), method=Image.Resampling.BOX)
    indices, _, _ = palette.match(np.asarray(resized))
    codes = _codes(indices, palette)
    return Pattern(codes, _counts(codes))


def _interiors(lines: np.ndarray, limit: int) -> list[slice]:
    bounds = []
    for start, end in zip(lines, lines[1:]):
        inset = (end - start) * 0.25
        bounds.append(slice(max(0, ceil(start + inset)), min(limit, floor(end - inset) + 1)))
    return bounds


def _corner_pixels(lines: np.ndarray, limit: int, offsets: tuple[float, ...]) -> np.ndarray:
    starts, widths = lines[:-1, None], np.diff(lines)[:, None]
    return np.clip(np.rint(starts + widths * offsets).astype(int), 0, limit - 1)


def _sample_cells(pixels: np.ndarray, rows, columns, use_corners: bool):
    """Measure equal-sized interiors together while bounding the pixel workspace."""
    shape = (len(rows), len(columns))
    samples = np.empty((*shape, 3))
    bright_samples = np.empty_like(samples)
    spread = np.empty(shape)

    def by_length(bounds):
        groups = {}
        for index, bound in enumerate(bounds):
            addresses = bound if use_corners else np.arange(bound.start, bound.stop)
            groups.setdefault(len(addresses), []).append((index, addresses))
        return [(np.array(indices), np.stack(addresses)) for group in groups.values()
                for indices, addresses in [zip(*group)]]

    column_groups = by_length(columns)
    for row_ids, ys in by_length(rows):
        for col_ids, xs in column_groups:
            height, width = ys.shape[1], xs.shape[1]
            area = height * width
            step = max(1, 240_000 // max(1, area * len(col_ids)))
            for start in range(0, len(row_ids), step):
                batch = slice(start, start + step)
                flat = pixels[ys[batch, None, :, None], xs[None, :, None, :]].reshape(-1, len(col_ids), area, 3)
                coords = np.ix_(row_ids[batch], col_ids)
                center = np.median(flat, axis=2)
                samples[coords] = center
                ordered = np.argsort(flat @ _LUMA, axis=2, kind="stable")
                bright = np.take_along_axis(flat, ordered[:, :, area // 3:, None], axis=2)
                bright_samples[coords] = np.median(bright, axis=2)
                deviations = np.abs(flat - center[..., None, :]).mean(axis=3)
                variation = np.percentile(deviations, 80, axis=2)
                if min(height, width) >= 12:
                    # 上下边带保留被居中文字遮住的底色证据。
                    band = (height // 5) * width
                    edges = np.concatenate((deviations[..., :band], deviations[..., -band:]), axis=2)
                    variation = np.minimum(variation, np.percentile(edges, 80, axis=2))
                spread[coords] = variation
    return samples, bright_samples, spread


def _calibrate_palette(palette: Palette, samples: np.ndarray, anchors: dict[tuple[int, int], str],
                       blank_code: str | None) -> Palette:
    """用用户确认的格子生成本图的色值，保留其余色号的参考 RGB。"""
    known = {swatch.code: swatch.rgb for swatch in palette.colors}
    observations: dict[str, list[np.ndarray]] = {}
    for (row, column), code in anchors.items():
        if not (1 <= row <= samples.shape[0] and 1 <= column <= samples.shape[1]):
            raise ValueError(f"校准坐标 R{row}C{column} 超出网格")
        if code not in known and code != blank_code:
            raise ValueError(f"校准色号 {code} 不在所用色卡中")
        observations.setdefault(code, []).append(samples[row - 1, column - 1])
    for code, observed in observations.items():
        known[code] = tuple(np.rint(np.median(observed, axis=0)).astype(int).tolist())
    return Palette(palette.name, tuple(Swatch(code, rgb) for code, rgb in known.items()))


def _color_shift(samples: np.ndarray, palette: Palette, indices: np.ndarray, distances: np.ndarray,
                 blank_code: str | None) -> np.ndarray:
    if len(palette.colors) < 3:
        return np.zeros(3)
    reliable = (distances[..., 0] < 10) & (distances[..., 0] < 0.6 * distances[..., 1])
    residuals = []
    for index in np.unique(indices[..., 0][reliable]):
        swatch = palette.colors[index]
        mask = reliable & (indices[..., 0] == index)
        if swatch.code != blank_code and np.count_nonzero(mask) >= 3:
            residuals.append(np.median(samples[mask] - swatch.rgb, axis=0))
    if len(residuals) < 3:
        return np.zeros(3)

    residuals = np.asarray(residuals)
    near = np.max(np.abs(residuals[:, None] - residuals[None, :]), axis=-1) <= 4
    support = near.sum(axis=1)
    strongest = np.argmax(support)
    offset = np.median(residuals[near[strongest]], axis=0)
    if support[strongest] >= max(3, 0.6 * len(residuals)) and 4 <= np.max(np.abs(offset)) <= 24:
        return offset
    return np.zeros(3)


def _visual_matches(samples, bright_samples, palette, blank_code, *, calibrate):
    indices, distances = palette.nearest(samples, 3)
    offset = _color_shift(samples, palette, indices, distances, blank_code) if calibrate else np.zeros(3)
    changed = np.zeros(samples.shape[:2], dtype=bool)
    if np.any(offset):
        samples = np.clip(samples - offset, 0, 255)
        bright_samples = np.clip(bright_samples - offset, 0, 255)
        corrected, distances = palette.nearest(samples, 3)
        changed = indices[..., 0] != corrected[..., 0]
        indices = corrected

    candidates = np.asarray([color.code for color in palette.colors])[indices]
    return samples, bright_samples, indices, distances, changed, candidates


def _missing_hints(
    stats: list[ColorStat], codes: np.ndarray, candidates: np.ndarray, distances: np.ndarray,
    blank_code: str | None,
) -> list[MissingColorHint]:
    hints = []
    surplus = np.isin(codes, [stat.code for stat in stats if stat.delta is not None and stat.delta > 0])
    blanks = np.equal(codes, blank_code)
    plausible = (distances[..., 1:] <= 23) & (distances[..., 1:] - distances[..., :1] <= 12)
    for stat in stats:
        if not stat.delta or stat.delta >= 0 or stat.recognized != 0:
            continue
        visually_close = np.any((candidates[..., 1:] == stat.code) & plausible, axis=-1)
        visual_review = (surplus | blanks) & visually_close
        ranked = []
        for row, column in np.argwhere(visual_review | blanks):
            if visual_review[row, column]:
                rank = np.flatnonzero(candidates[row, column] == stat.code)[0]
                distance = float(distances[row, column, rank])
            else:
                distance = float("inf")
            basis = "blank" if blanks[row, column] else "color_similarity"
            ranked.append((distance, int(row), int(column), basis))
        cells = [HintCell(row + 1, column + 1, basis)
                 for _, row, column, basis in sorted(ranked)[:-stat.delta]]
        hints.append(MissingColorHint(stat.code, -stat.delta, cells))
    return hints


def _review_scores(
    samples: np.ndarray, bright_samples: np.ndarray, spread: np.ndarray, palette: Palette,
    indices: np.ndarray, distances: np.ndarray, candidates: np.ndarray, codes: np.ndarray, stats: list[ColorStat],
    hints: list[MissingColorHint],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matched_rgb = np.asarray([swatch.rgb for swatch in palette.colors])[indices]
    best = distances[..., 0]
    luma_error = np.abs((samples - matched_rgb[..., 0, :]) @ _LUMA)
    bright_distances = palette.distances_to(bright_samples, indices)
    bright_index = bright_distances.argmin(axis=-1)[..., None]
    bright_code = np.take_along_axis(candidates, bright_index, axis=-1)[..., 0]
    bright_advantage = bright_distances[..., 0] - bright_distances.min(axis=-1)
    # 限制亮度偏差的权重，减少整片阴影抢占复核列表。较亮像素支持其他色号时提高优先级。
    risk = (best / 38) ** 2 + (np.minimum(luma_error, 10) / 14) ** 2 + (spread / 60) ** 2
    risk += 0.10 * np.minimum(bright_advantage, 8)
    surplus = np.isin(codes, [stat.code for stat in stats if (stat.delta or 0) > 0])
    deficits = [stat.code for stat in stats if (stat.delta or 0) < 0]
    legend_risk = 0.25 * (surplus & np.isin(bright_code, deficits))
    if len(palette.colors) > 1:
        gap = distances[..., 1] - best
        risk += np.maximum(0, 1 - gap / 5) * (0.3 + np.minimum(best / 8, 1))
        duplicates = np.all(matched_rgb[..., 0, :] == matched_rgb[..., 1, :], axis=-1)
        risk += duplicates * 2
        legend_risk += 0.50 * (surplus & np.isin(candidates[..., 1], deficits) & (gap < 12))
    visual = np.round(np.exp(-0.35 * risk), 3)
    confidence = np.round(np.exp(-0.35 * (risk + legend_risk)), 3)
    legend_review = legend_risk > 0
    for hint in hints:
        for cell in hint.candidate_cells:
            row, column = cell.row - 1, cell.column - 1
            legend_review[row, column] = True
            confidence[row, column] = min(confidence[row, column], 0.60)
    return visual, confidence, legend_review


def recognize_pattern(
    image: Image.Image,
    palette: Palette = EXAMPLE_PALETTE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    *,
    blank_code: str | None = None,
    review_limit: int | None = DEFAULT_REVIEW_LIMIT,
    expected_size: tuple[int, int] | None = None,
    require_ocr: bool = False,
    anchors: dict[tuple[int, int], str] | None = None,
) -> Recognition:
    """自动定位网格，返回逐格色号、置信度和从 1 开始编号的待复核坐标。"""
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("置信度阈值必须在 0 到 1 之间")
    if review_limit is not None and (type(review_limit) is not int or review_limit < 1):
        raise ValueError("可疑清单上限必须是正整数")
    if expected_size is not None and (len(expected_size) != 2
                                      or any(type(size) is not int or size < 2 for size in expected_size)):
        raise ValueError("预期尺寸需要至少为 2 的列数和行数")
    palette_codes = {color.code for color in palette.colors}
    if blank_code is not None and blank_code not in palette_codes and blank_code not in (anchors or {}).values():
        raise ValueError("空白色号必须在所用色卡中")
    rgb = np.asarray(_rgb_image(image))
    screenshot = prepare_screenshot(rgb)
    if screenshot is None:
        pixels, x_lines, y_lines, transform = locate_grid(rgb)
    else:
        pixels, x_lines, y_lines, transform = (
            screenshot.pixels, screenshot.x_lines, screenshot.y_lines, screenshot.transform,
        )
    indexed = screenshot is not None and screenshot.indexed
    if (screenshot is not None and screenshot.framed) or pixels is rgb:
        width = len(x_lines)
        x_lines, y_lines = strip_scales(pixels, x_lines, y_lines)
        indexed = width != len(x_lines)
    size = (len(x_lines) - 1, len(y_lines) - 1)
    if expected_size is not None and size != expected_size:
        raise GridDetectionError(f"网格尺寸为 {size[0]}×{size[1]}，预期为 {expected_size[0]}×{expected_size[1]}，"
                                 "请重新拍摄或校正")
    dense = None
    if screenshot is not None and (screenshot.framed or indexed) and not anchors and blank_code is None:
        dense = read_printed(pixels, x_lines, y_lines, screenshot.legend, palette, require_ocr, indexed)
    if dense is not None:
        samples = dense.samples.fill
        bright_samples = samples
        spread = np.zeros(samples.shape[:2])
        if dense.closed:
            palette = Palette(palette.name, tuple(c for c in palette.colors if c.code in dense.footer.labels))
    else:
        columns = _interiors(x_lines, pixels.shape[1])
        rows = _interiors(y_lines, pixels.shape[0])
        if anchors:
            # 取避开格线和居中文字的四角内侧，仍使用去摩尔纹后的取色图。
            columns = _corner_pixels(x_lines, pixels.shape[1], (0.17, 0.24, 0.31, 0.69, 0.76, 0.83))
            rows = _corner_pixels(y_lines, pixels.shape[0], (0.14, 0.20, 0.26, 0.74, 0.80, 0.86))
        samples, bright_samples, spread = _sample_cells(pixels, rows, columns, bool(anchors))

    if anchors:
        palette = _calibrate_palette(palette, samples, anchors, blank_code)
        palette_codes = {color.code for color in palette.colors}
    auto = dense.samples if dense is not None else None
    eligible = np.ones(samples.shape[:2], dtype=bool)
    if blank_code is not None:
        palette_codes.remove(blank_code)
        samples, bright_samples, indices, distances, changed, candidates = _visual_matches(
            samples, bright_samples, palette, blank_code, calibrate=not anchors,
        )
        eligible = candidates[..., 0] != blank_code
    if dense is not None:
        legend_counts = dense.footer.counts
        unread_slots = dense.footer.unread
        legend_status = "available" if dense.closed else "partial"
        printed, cell_ocr = dense.printed, dense.info
    else:
        grid_evidence = LegendGridEvidence()
        swatches = []
        unread_slots = []
        legend_error = None
        try:
            legend_status, legend_counts = read_legend(
                pixels, x_lines, y_lines, palette_codes, require_ocr=require_ocr, grid_evidence=grid_evidence,
                legend_strip=screenshot.legend if screenshot is not None else None, unread=unread_slots,
                swatches=swatches,
                palette_rgb={color.code: color.rgb for color in palette.colors if color.code in palette_codes},
            )
        except OCRUnavailableError as exc:
            # Preserve the more specific grid OCR error when both stages lack the same engine.
            legend_error = exc
            legend_status, legend_counts = "unavailable", {}
        # Keep initial swatch evidence separate. Supplemental pairs can support
        # small print with independent stroke and corner-color evidence.
        printed, cell_ocr = read_cell_codes(
            rgb, pixels, x_lines, y_lines, transform, eligible, palette_codes,
            require_ocr=require_ocr, palette=palette,
            legend_counts=grid_evidence.counts if legend_status != "unavailable" else {},
            legend_swatches=grid_evidence.swatches if legend_status != "unavailable" else (),
            verified_counts=legend_counts,
        )
        if legend_error is not None:
            raise legend_error
        if not anchors and blank_code is None:
            auto = regular_samples(rgb, x_lines, y_lines, transform, printed)
            if auto is not None:
                samples = bright_samples = auto.fill
                spread = np.zeros_like(auto.contrast)
    if blank_code is None:
        samples, bright_samples, indices, distances, changed, candidates = _visual_matches(
            samples, bright_samples, palette, blank_code, calibrate=not anchors and auto is None,
        )
    visual_codes = candidates[..., 0]
    fallback = {}
    if auto is not None and dense is None:
        printed, fallback = page_matches(auto, printed, swatches, palette, visual_codes)
        cell_ocr = replace(cell_ocr, status="available" if printed else "not_found", accepted=len(printed))
    selected = visual_codes.copy()
    for cell, code in printed.items():
        selected[cell] = code
    conflicts = selected != visual_codes
    cell_ocr = replace(cell_ocr, conflicts=int(conflicts.sum()))
    for cell, code in fallback.items():
        selected[cell] = code
    inferred = (selected != visual_codes) & ~conflicts
    if auto is not None and auto.blank.any():
        selected = selected.astype(object)
        selected[auto.blank] = None
    codes = selected.tolist()
    counts = _counts(codes)
    if blank_code is not None:
        counts.pop(blank_code, None)
    unread_codes = {slot.code for slot in unread_slots if slot.code is not None}
    stats = []
    for code in sorted(counts.keys() | legend_counts.keys() | unread_codes):
        recognized, listed = counts.get(code, 0), legend_counts.get(code)
        stats.append(ColorStat(code, recognized, listed, recognized - listed if listed is not None else None))
    legend = Legend(legend_status, legend_counts, [stat.code for stat in stats if stat.delta not in (0, None)],
                    unread_slots)
    hints = _missing_hints(stats, selected, candidates, distances, blank_code)
    visual, confidence, legend_review = _review_scores(
        samples, bright_samples, spread, palette, indices, distances, candidates, selected, stats, hints,
    )
    conflict_score = round(max(0, min(0.60, confidence_threshold - 0.001)), 3)
    confidence[conflicts] = np.minimum(confidence[conflicts], conflict_score)
    confidence[inferred] = np.minimum(confidence[inferred], .60)
    if auto is not None:
        confidence[auto.blank & ~legend_review] = .95
    if dense is not None:
        confidence[dense.uncertain] = np.minimum(confidence[dense.uncertain], .60)
    flagged = np.argwhere((confidence < confidence_threshold) | conflicts)
    # np.argwhere 已按行列排序。先列出证据冲突，再按分数和行列排序。
    coordinates = tuple(flagged.T)
    order = np.lexsort((confidence[coordinates], ~conflicts[coordinates]))
    suspicious = []
    for row, column in flagged[order[:review_limit]]:
        reasons = []
        if (visual[row, column] < confidence_threshold or inferred[row, column]
                or (dense is not None and dense.uncertain[row, column])):
            reasons.append("low_visual_confidence")
        if changed[row, column]:
            reasons.append("color_shift")
        if legend_review[row, column]:
            reasons.append("legend_mismatch")
        if conflicts[row, column]:
            reasons.append("cell_ocr_conflict")
        code = codes[row][column]
        alternatives = list(dict.fromkeys([code, *candidates[row, column].tolist()]))[:3]
        suspicious.append(SuspiciousCell(int(row) + 1, int(column) + 1, code,
                                         float(confidence[row, column]), alternatives, reasons))
    low_confidence = [UncertainCell(cell.row, cell.column, cell.code, cell.confidence) for cell in suspicious]
    return Recognition(codes, counts, confidence.tolist(), low_confidence, x_lines.tolist(), y_lines.tolist(),
                       transform.tolist(), blank_code, stats, legend, suspicious, hints,
                       confidence_threshold, review_limit, len(flagged), cell_ocr=cell_ocr)
