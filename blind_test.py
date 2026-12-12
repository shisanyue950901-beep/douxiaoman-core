"""生成有真值的图纸，走公开识别入口，输出可复跑的中文报告。"""

import argparse
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from platform import python_version

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, __version__ as pillow_version

from .grid import GridDetectionError
from .palette import EXAMPLE_PALETTE, Palette, Swatch
from .recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT, Recognition, recognize_pattern


@dataclass(frozen=True)
class Sample:
    name: str
    columns: int
    rows: int
    colors: int
    seed: int
    pitch: tuple[int, int] = (12, 12)
    line_width: int = 1
    margin: tuple[int, int, int, int] = (12, 10, 11, 13)
    line_rgb: tuple[int, int, int] = (57, 59, 62)
    background: tuple[int, int, int] = (248, 248, 248)
    noise: float = 0.0
    jpeg: int | None = None
    swatches: tuple[str, ...] = ()
    tint: tuple[int, int, int] | None = None
    rotation: float = 0.0
    scale: float = 1.0
    legend: str = ""
    watermark: int = 0
    perspective: int = 0
    screenshot: bool = False
    erased: int = 0

    @property
    def stress(self) -> bool:
        return self.tint is not None or self.rotation != 0

    @property
    def blank_code(self) -> str | None:
        return "BLANK" if self.erased else None


SAMPLES = (
    Sample("干净网格", 8, 8, 4, 206, pitch=(18, 18)),
    Sample("矩形粗线", 21, 13, 8, 141, pitch=(14, 11), line_width=3),
    Sample("白线同底", 12, 16, 7, 358, line_rgb=(251, 251, 251), background=(251, 251, 251), noise=1.1),
    Sample("轻噪声与压缩", 32, 24, 12, 483, pitch=(11, 11), noise=1.8, jpeg=81),
    Sample("52 格方图", 52, 52, 16, 615, pitch=(9, 9), line_width=2, noise=1.6, jpeg=86),
    Sample("无留白密网格", 36, 20, 10, 759, pitch=(8, 8), margin=(0, 0, 0, 0), noise=1.3, jpeg=79),
    Sample("单色图纸", 7, 11, 1, 862, line_width=2, swatches=("S14",)),
    Sample("缩放粗线", 17, 21, 4, 3105, pitch=(11, 12), line_width=3, margin=(5, 6, 17, 7),
           line_rgb=(245, 245, 245), noise=1.5, jpeg=83, scale=0.88),
    Sample("近邻色带偏色", 16, 12, 5, 917, noise=1.7, jpeg=74,
           swatches=("S03", "S05", "S06", "S07", "S16"), tint=(-13, -9, -6)),
    Sample("倾斜图纸", 22, 18, 9, 1064, pitch=(11, 11), noise=1.2, jpeg=86, rotation=5.0),
)


DIRTY_SAMPLES = (
    Sample("底部图例与水印", 24, 18, 8, 43821, pitch=(14, 14), legend="bottom", watermark=78),
    Sample("底部图例与强 JPEG", 37, 26, 12, 59237, pitch=(9, 9), legend="bottom", jpeg=42),
    Sample("右侧图例与轻透视", 23, 21, 7, 68737, pitch=(14, 14), legend="right", perspective=12),
    Sample("底部图例与旋转 −4°", 29, 19, 9, 72091, pitch=(12, 12), legend="bottom", rotation=-4, jpeg=82),
    Sample("底部图例与截图边框", 18, 16, 6, 83143, pitch=(15, 15), legend="bottom", screenshot=True),
    Sample("五种干扰叠加", 26, 20, 9, 91033, pitch=(13, 13), legend="bottom", watermark=64, jpeg=59,
           perspective=9, rotation=3, screenshot=True, noise=1.3),
    Sample("整色 33 格被擦成空白", 20, 20, 6, 96179, pitch=(15, 15), legend="bottom", jpeg=76,
           swatches=("S13", "S02", "S04", "S06", "S10", "S15"), erased=33),
)

BLIND_SAMPLES = (
    Sample("盲测 · 水印与 JPEG", 33, 25, 12, 167293, pitch=(10, 10), legend="bottom", watermark=86, jpeg=51),
    Sample("盲测 · 右侧图例与透视", 27, 22, 9, 293617, pitch=(12, 13), legend="right", perspective=13, jpeg=74),
    Sample("盲测 · 旋转与截图边框", 19, 23, 7, 376543, pitch=(15, 12), legend="bottom", rotation=-5.5,
           screenshot=True, jpeg=67),
    Sample("盲测 · 五种干扰叠加", 30, 21, 11, 499021, pitch=(11, 12), legend="bottom", watermark=76,
           perspective=10, rotation=4.2, screenshot=True, jpeg=54, noise=1.8),
    Sample("盲测 · 整色 21 格被擦成空白", 19, 18, 6, 518773, pitch=(15, 14), legend="bottom", erased=21,
           jpeg=68, watermark=45, swatches=("S14", "S02", "S03", "S05", "S09", "S11")),
)

SECOND_BLIND_SAMPLES = (
    Sample("复盲 · 右侧图例、透视与压缩", 24, 25, 10, 640871, pitch=(12, 11), legend="right",
           perspective=11, jpeg=70),
    Sample("复盲 · 截图压缩与水印", 34, 22, 12, 754813, pitch=(10, 10), legend="bottom", screenshot=True,
           watermark=81, jpeg=50),
    Sample("复盲 · 旋转与轻透视", 23, 21, 8, 867377, pitch=(14, 13), legend="bottom", perspective=11,
           rotation=-4.5, jpeg=71),
    Sample("复盲 · 五种干扰叠加", 25, 24, 9, 904033, pitch=(13, 11), legend="bottom", watermark=72,
           perspective=10, rotation=3.5, screenshot=True, jpeg=58, noise=1.5),
    Sample("复盲 · 整色 27 格被擦成空白", 21, 19, 6, 978631, pitch=(14, 14), legend="bottom", erased=27,
           jpeg=72, swatches=("S12", "S03", "S05", "S06", "S14", "S16")),
)

FINAL_BLIND_SAMPLES = (
    Sample("第三轮 · 右侧图例与透视", 26, 24, 9, 1047563, pitch=(12, 12), legend="right",
           perspective=12, jpeg=72),
    Sample("第三轮 · 旋转、透视与水印", 23, 26, 8, 1099817, pitch=(14, 11), legend="bottom",
           watermark=66, perspective=9, rotation=-4, jpeg=73),
    Sample("第三轮 · 截图边框与强 JPEG", 35, 23, 12, 1129609, pitch=(10, 10), legend="bottom",
           screenshot=True, jpeg=48),
    Sample("第三轮 · 五种干扰叠加", 27, 23, 10, 1237543, pitch=(11, 12), legend="bottom", watermark=75,
           perspective=10, rotation=4.5, screenshot=True, jpeg=61, noise=1.4),
    Sample("第三轮 · 整色 24 格被擦成空白", 22, 19, 6, 1387711, pitch=(13, 15), legend="bottom", erased=24,
           watermark=45, jpeg=74, swatches=("S13", "S02", "S04", "S08", "S09", "S11")),
)


def _render_legend(image: Image.Image, truth: np.ndarray, swatches: dict, placement: str) -> Image.Image:
    counts = sorted(Counter(truth.ravel()).items())
    width, height = image.size
    across = max(1, width // 92) if placement == "bottom" else 1
    block_height = 12 + 26 * ((len(counts) + across - 1) // across)
    if placement == "bottom":
        canvas_size, origin = (width, height + block_height), (0, height)
    else:
        canvas_size, origin = (width + 104, max(height, block_height)), (width, 0)
    canvas = Image.new("RGB", canvas_size, image.getpixel((0, 0)))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for index, (code, count) in enumerate(counts):
        row, column = divmod(index, across)
        x, y = origin[0] + 8 + column * 92, origin[1] + 6 + row * 26
        draw.rectangle((x, y + 3, x + 13, y + 16), fill=swatches[code], outline=(130, 130, 130))
        draw.text((x + 19, y), f"{code}: {count}", fill=(22, 22, 22), font=font)
    return canvas


def _render_watermark(image: Image.Image, alpha: int) -> Image.Image:
    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    font = ImageFont.load_default(size=34)
    for y in range(18, image.height, 75):
        for x in range(-16, image.width, 143):
            draw.text((x, y), "ASTRA", font=font, fill=(40, 62, 90, alpha))
    layer = layer.rotate(19, resample=Image.Resampling.BICUBIC)
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def _perspective_coefficients(width: int, height: int, skew: int) -> np.ndarray:
    source = [(0, 0), (width, 0), (width, height), (0, height)]
    shifted = [(skew, 0), (width - skew, skew // 2), (width, height - skew), (0, height)]
    system = []
    for (x, y), (u, v) in zip(shifted, source):
        system.extend([[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]])
    return np.linalg.solve(system, np.ravel(source))


def _project(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = points @ transform[:, :2].T + transform[:, 2]
    return homogeneous[..., :2] / homogeneous[..., 2:]


def _render_screenshot(image: Image.Image) -> Image.Image:
    framed = ImageOps.expand(image, border=(23, 41, 27, 35), fill=(226, 230, 235))
    draw = ImageDraw.Draw(framed)
    draw.rectangle((0, 0, framed.width, 28), fill=(49, 58, 72))
    draw.text((36, 7), "PATTERN PREVIEW", font=ImageFont.load_default(size=13), fill=(232, 236, 240))
    draw.line((1, framed.height - 18, framed.width - 2, framed.height - 18), fill=(94, 101, 110), width=2)
    draw.rectangle((21, 39, framed.width - 26, framed.height - 34), outline=(125, 133, 141), width=2)
    return framed


def render(sample: Sample) -> tuple[Image.Image, np.ndarray]:
    image, truth, _ = _render_with_geometry(sample)
    return image, truth


def _render_with_geometry(sample: Sample) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(sample.seed)
    swatches = {swatch.code: swatch.rgb for swatch in EXAMPLE_PALETTE.colors}
    codes = np.array(sample.swatches or rng.choice(list(swatches), sample.colors, replace=False))
    rows, columns = np.indices((sample.rows, sample.columns))
    blocks = ((rows // 3) + (columns // 4) * 2) % sample.colors
    random_cells = rng.integers(0, sample.colors, size=rows.shape)
    indices = np.where(rng.random(rows.shape) < 0.36, random_cells, blocks)
    # 保证指定的每种颜色至少出现一次。
    indices.flat[rng.choice(indices.size, sample.colors, replace=False)] = np.arange(sample.colors)
    if sample.erased:
        count = np.count_nonzero(indices == 0)
        if count < sample.erased:
            positions = rng.choice(np.flatnonzero(indices), sample.erased - count, replace=False)
            indices.flat[positions] = 0
        elif count > sample.erased:
            positions = rng.choice(np.flatnonzero(indices == 0), count - sample.erased, replace=False)
            indices.flat[positions] = rng.integers(1, sample.colors, size=len(positions))
    truth = codes[indices]

    step_x, step_y = sample.pitch
    left, top, right, bottom = sample.margin
    end_x, end_y = left + sample.columns * step_x, top + sample.rows * step_y
    x_grid, y_grid = np.meshgrid(np.arange(left, end_x + 1, step_x), np.arange(top, end_y + 1, step_y))
    # Pillow 变换使用以像素左上角为原点的连续坐标。像素中心加半个像素。
    intersections = np.stack((x_grid, y_grid), axis=-1) + 0.5
    image = Image.new("RGB", (end_x + right + 1, end_y + bottom + 1), sample.background)
    draw = ImageDraw.Draw(image)
    for row, column in np.ndindex(truth.shape):
        x, y = left + column * step_x, top + row * step_y
        code = truth[row, column]
        fill = (255, 255, 255) if sample.erased and code == codes[0] else swatches[code]
        draw.rectangle((x, y, x + step_x - 1, y + step_y - 1), fill=fill)
    for x in range(left, end_x + 1, step_x):
        draw.line((x, top, x, end_y), fill=sample.line_rgb, width=sample.line_width)
    for y in range(top, end_y + 1, step_y):
        draw.line((left, y, end_x, y), fill=sample.line_rgb, width=sample.line_width)

    if sample.legend:
        image = _render_legend(image, truth, swatches, sample.legend)
    if sample.watermark:
        image = _render_watermark(image, sample.watermark)
    if sample.perspective:
        coefficients = _perspective_coefficients(*image.size, sample.perspective)
        image = image.transform(image.size, Image.Transform.PERSPECTIVE, coefficients,
                                resample=Image.Resampling.BICUBIC, fillcolor=sample.background)
        transform = np.r_[coefficients, 1].reshape(3, 3)
        intersections = _project(intersections, np.linalg.inv(transform))
    if sample.rotation:
        center = np.asarray(image.size) / 2
        image = image.rotate(sample.rotation, resample=Image.Resampling.BICUBIC, expand=True,
                             fillcolor=sample.background)
        angle = np.deg2rad(sample.rotation)
        cos, sin = np.cos(angle), np.sin(angle)
        intersections = (intersections - center) @ [[cos, -sin], [sin, cos]] + np.asarray(image.size) / 2
    if sample.screenshot:
        image = _render_screenshot(image)
        intersections += (23, 41)
    if sample.noise or sample.tint is not None:
        pixels = np.asarray(image, dtype=float)
        pixels += rng.normal(0, sample.noise, pixels.shape)
        if sample.tint is not None:
            pixels += sample.tint
        image = Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))
    if sample.jpeg is not None:
        with BytesIO() as file:
            image.save(file, format="JPEG", quality=sample.jpeg, subsampling=2)
            file.seek(0)
            with Image.open(file) as decoded:
                image = decoded.convert("RGB")
    if sample.scale != 1:
        before = np.asarray(image.size)
        image = image.resize(tuple(round(size * sample.scale) for size in image.size), Image.Resampling.LANCZOS)
        intersections *= np.asarray(image.size) / before
    return image, truth, intersections - 0.5


@dataclass
class Score:
    sample: Sample
    truth: np.ndarray
    result: Recognition | None
    grid_error: str | None
    expected_counts: dict[str, int]
    geometry: np.ndarray

    @property
    def same_size(self) -> bool:
        return self.result is not None and (self.result.rows, self.result.columns) == self.truth.shape

    @property
    def geometry_errors(self) -> tuple[float, float] | None:
        if not self.same_size:
            return None
        x, y = np.meshgrid(self.result.x_lines, self.result.y_lines)
        detected = np.stack((x, y), axis=-1)
        pitch = (np.median(np.diff(self.result.x_lines)), np.median(np.diff(self.result.y_lines)))
        expected = _project(self.geometry, np.asarray(self.result.image_to_grid))
        # 比较格线的法向误差，以及四角交点的欧氏误差，均按格距归一化。
        errors = np.abs(detected - expected) / pitch
        corners = errors[np.ix_([0, -1], [0, -1])]
        return float(np.max(np.linalg.norm(corners, axis=-1))), float(np.mean(errors))

    @property
    def grid_ok(self) -> bool:
        errors = self.geometry_errors
        return errors is not None and errors[0] <= 0.5 and errors[1] <= 0.25

    @property
    def correct(self) -> int:
        return int(np.count_nonzero(np.asarray(self.result.codes) == self.truth)) if self.grid_ok else 0

    @property
    def wrong(self) -> int:
        return self.truth.size - self.correct

    @property
    def flagged(self) -> int:
        return self.result.suspicious_total if self.result else 0

    @property
    def flagged_errors(self) -> int:
        if not self.grid_ok:
            return 0
        flagged = np.asarray(self.result.confidence) < self.result.confidence_threshold
        return int(np.count_nonzero(flagged & (np.asarray(self.result.codes) != self.truth)))

    @property
    def listed(self) -> int:
        return len(self.result.suspicious_cells) if self.result else 0

    @property
    def listed_errors(self) -> int:
        if not self.grid_ok:
            return 0
        return sum(cell.code != self.truth[cell.row - 1, cell.column - 1] for cell in self.result.suspicious_cells)

    @property
    def expected_mismatches(self) -> set[str]:
        detected = self.result.counts if self.result else {}
        return {code for code in self.expected_counts.keys() | detected.keys()
                if detected.get(code, 0) != self.expected_counts.get(code, 0)}

    @property
    def reported_mismatches(self) -> set[str]:
        return set(self.result.legend.inconsistent_codes) if self.result else set()

    @property
    def legend_match(self) -> tuple[int, int]:
        actual = self.result.legend.counts if self.result else {}
        codes = actual.keys() | self.expected_counts.keys()
        return sum(actual.get(code) == self.expected_counts.get(code) for code in codes), len(codes)


def evaluate(sample: Sample, image: Image.Image, truth: np.ndarray, geometry: np.ndarray, palette: Palette) -> Score:
    result = grid_error = None
    try:
        result = recognize_pattern(image, palette, blank_code=sample.blank_code)
    except GridDetectionError as exc:
        grid_error = str(exc)
    return Score(sample, truth, result, grid_error, dict(Counter(truth.ravel().tolist())), geometry)


def evaluate_reference() -> Score:
    """用已知原图网格和底色独立建立逐格真值，并与随图真值总数核对。"""
    docs = Path(__file__).resolve().parents[1] / "docs"
    sample = Sample("团队 20×20 对照图", 20, 20, 6, 0, pitch=(36, 36), legend="bottom")
    swatches = {
        "A1": (255, 255, 255), "B5": (100, 150, 230), "C3": (120, 200, 160),
        "F13": (232, 85, 80), "G6": (240, 180, 60), "H6": (40, 40, 40),
    }
    by_rgb = {rgb: code for code, rgb in swatches.items()}
    with Image.open(docs / "识别实测图纸_真值.png") as file:
        image = file.convert("RGB")
    truth = np.array([[by_rgb[image.getpixel((36 * column + 3, 36 * row + 3))]
                       for column in range(20)] for row in range(20)])
    expected = json.loads((docs / "识别实测真值.json").read_text(encoding="utf-8"))
    if Counter(truth.ravel().tolist()) != expected:
        raise ValueError("对照图逐格真值与团队颗数真值不一致")
    palette = Palette("对照图色卡", tuple(Swatch(code, rgb) for code, rgb in swatches.items()))
    x, y = np.meshgrid(np.arange(21) * 36, np.arange(21) * 36)
    return evaluate(sample, image, truth, np.stack((x, y), axis=-1), palette)


def _metric(hits: int, total: int) -> str:
    return f"{hits}/{total}（{hits / total:.2%}）" if total else "—"


def _summary(label: str, scores: list[Score]) -> str:
    cells = sum(score.truth.size for score in scores)
    correct = sum(score.correct for score in scores)
    flagged = sum(score.flagged for score in scores)
    flagged_errors = sum(score.flagged_errors for score in scores)
    listed = sum(score.listed for score in scores)
    listed_errors = sum(score.listed_errors for score in scores)
    silent = sum(score.result is not None and not score.grid_ok for score in scores)
    return (f"- **{label}** 几何通过 {sum(score.grid_ok for score in scores)}/{len(scores)} 张，"
            f"静默错网格 {silent} 张，逐格准确率 {_metric(correct, cells)}。"
            f"全量标红精确率 {_metric(flagged_errors, flagged)}、召回 {_metric(flagged_errors, cells - correct)}。"
            f"默认清单精确率 {_metric(listed_errors, listed)}、召回 {_metric(listed_errors, cells - correct)}。")


def _legend_summary(label: str, scores: list[Score]) -> str:
    pairs = [score.legend_match for score in scores]
    correct = sum(hit for hit, _ in pairs)
    total = sum(count for _, count in pairs)
    hits = sum(len(score.expected_mismatches & score.reported_mismatches) for score in scores)
    union = sum(len(score.expected_mismatches | score.reported_mismatches) for score in scores)
    exact = sum(score.expected_mismatches == score.reported_mismatches for score in scores)
    return (f"- **{label}** 色号与颗数同时正确 {_metric(correct, total)}，"
            f"不一致色定位准确率 {_metric(hits, union)}，逐图不一致色集合完全一致 {exact}/{len(scores)} 张。")


def _missing_detail(score: Score) -> str:
    erased_code = score.sample.swatches[0]
    truth_cells = {(int(row) + 1, int(col) + 1) for row, col in np.argwhere(score.truth == erased_code)}
    hints = score.result.missing_color_hints if score.result else []
    hint = next((item for item in hints if item.code == erased_code), None)
    if hint is None:
        return f"- **{score.sample.name}** {erased_code} 真值 {len(truth_cells)} 颗，未生成补格提示。"
    suggested = {(cell.row, cell.column) for cell in hint.candidate_cells}
    hits = len(suggested & truth_cells) if score.grid_ok else 0
    return (f"- **{score.sample.name}** {erased_code} 真值 {len(truth_cells)} 颗，输出补格 {hint.missing_count} 颗。"
            f"候选坐标准确率 {_metric(hits, len(suggested))}，召回率 {_metric(hits, len(truth_cells))}。")


def _conditions(sample: Sample) -> str:
    settings = []
    if sample.jpeg is not None:
        settings.append(f"JPEG Q{sample.jpeg}")
    if sample.noise:
        settings.append(f"噪声 σ={sample.noise:g}")
    if sample.scale != 1:
        settings.append(f"缩放 {sample.scale:.0%}")
    if sample.tint:
        settings.append(f"RGB 偏移 {sample.tint}")
    if sample.watermark:
        settings.append(f"水印 α={sample.watermark}/255")
    if sample.perspective:
        settings.append(f"透视角点坐标偏移最多 {sample.perspective} px")
    if sample.rotation:
        settings.append(f"旋转 {sample.rotation:g}°")
    if sample.screenshot:
        settings.append("截图边框")
    if sample.legend:
        settings.append("右侧图例" if sample.legend == "right" else "底部图例")
    return "、".join(settings) or "—"


def _versions() -> str:
    try:
        import cv2
        opencv = cv2.__version__
    except ImportError:
        opencv = "未安装"
    try:
        import tesserocr
        tesseract = tesserocr.tesseract_version().splitlines()[0].removeprefix("tesseract ")
    except ImportError:
        tesseract = "未安装"
    return (f"Python {python_version()}、Pillow {pillow_version}、NumPy {np.__version__}、"
            f"OpenCV {opencv}、Tesseract {tesseract}。")


def make_report(original: list[Score], dirty: list[Score], first: list[Score], second: list[Score], final: list[Score],
                reference: Score | None) -> str:
    lines = [
        "# 豆小满 MVP · 历史盲测样本复测", "", "署名 Astra", "",
        "## BASE", "",
        "联调改动前跑同一批三轮 15 张历史盲测样本。逐格正确 8569/8724（98.22%），"
        "标红精确率 155/1858（8.34%），召回率 155/155（100.00%）。"
        "另 7 张开发脏图精确率 52/640（8.12%），召回率 52/52（100.00%）。", "",
        "## DELTA", "",
        "置信评分使用候选色差、亮度和格内亮部证据，并在图例存在可解释的盈亏时加权。"
        f"默认清单只返回最可疑的 {DEFAULT_REVIEW_LIMIT} 格及全量总数。"
        "网格新增分带对齐、跨区格线、外侧裁切和候选冲突检查，证据不足时明确失败。", "",
        "## TESTS", "",
        _versions(), "",
        "```bash",
        "python3 -B -m unittest discover -s core -v",
        "python3 -B -m core.blind_test --include-reference --report core/盲测报告.md",
        "```", "",
        "环境安装见 `core/API.md`。每张合成图按固定种子生成。公开识别入口接收图片、色卡及可选空白色号，"
        "评分脚本单独持有真值矩阵、格线坐标和颗数。JPEG 使用 4:2:0 色度抽样。"
        "表中 32 张合成样本和团队对照图均为已见样本，包含历史三轮盲测的 15 张样本。", "",
        "## EVIDENCE", "",
        "网格验收同时检查尺寸、四角最大误差（≤0.5 格）和格线平均法向误差（≤0.25 格）。"
        "返回成功但超出任一限制记为静默错网格。网格失败或几何超限，真值格全计错。"
        f"全量标红按置信矩阵严格低于 {DEFAULT_CONFIDENCE_THRESHOLD:.2f} 计数。"
        "默认清单按实际返回坐标计数。两种口径均以全部错格为召回分母，各自的标红数为精确率分母。", "",
        "有图例样本的 OCR 正确率要求色号和颗数同时正确，分母包含漏读和误读。"
        "不一致色定位准确率以预测和真值不一致色集合的交集数除以并集数，按图累加。"
        "真值不一致色由识别计数与独立颗数真值比较得出。分母为零以 `—` 表示。", "",
        "| 样本 | 种子 | 干扰 | 真值 → 检测（列×行） | 四角最大 / 格线平均误差（格） | 逐格准确率 | 标红总数 / 清单条数 | 全量 / 清单命中数 | 图例 OCR | 不一致色定位 |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    all_scores = original + dirty + first + second + final + ([reference] if reference else [])
    for score in all_scores:
        sample, result = score.sample, score.result
        size = f"{result.columns}×{result.rows}" if result else "检测失败"
        legend = _metric(*score.legend_match) if sample.legend else "—"
        hits = len(score.expected_mismatches & score.reported_mismatches)
        union = len(score.expected_mismatches | score.reported_mismatches)
        geometry = score.geometry_errors
        alignment = f"{geometry[0]:.3f} / {geometry[1]:.3f}" if geometry else "—"
        lines.append(f"| {sample.name} | {sample.seed or '—'} | {_conditions(sample)} | "
                     f"{sample.columns}×{sample.rows} → {size} | {alignment} | {_metric(score.correct, score.truth.size)} | "
                     f"{score.flagged} / {score.listed} | {score.flagged_errors} / {score.listed_errors} | {legend} | "
                     f"{_metric(hits, union) if sample.legend else '—'} |")
    lines.extend([
        "", _summary("旧常规组", [score for score in original if not score.sample.stress]),
        _summary("旧压力组", [score for score in original if score.sample.stress]),
        _summary("脏图开发回归", dirty), _legend_summary("脏图开发回归图例", dirty),
        "- **首轮冻结盲测记录** 尺寸一致 4/5 张，逐格正确 2183/2828（77.19%），标红召回 51/645（7.91%），"
        "图例正确 44/45（97.78%），不一致色定位 18/21（85.71%）。右侧图例透视样本由 27×22 误检为 16×13。"
        "补充长线检测后，该图恢复为 594/594。",
        "- **第二轮冻结盲测记录** 尺寸一致 3/5 张，逐格正确 1692/2830（59.79%），标红召回 55/1138（4.83%），"
        "图例正确 41/45（91.11%），不一致色定位 23/29（79.31%）。两张透视图尺寸识别错误。"
        "随后改为优先用连续长线段定向，并用第三批新种子验证。",
        "- **第三轮冻结盲测记录** 尺寸一致 3/5 张，逐格正确 1609/3066（52.48%），标红召回 31/1457（2.13%），"
        "图例正确 30/45（66.67%），不一致色定位 5/23（21.74%）。强 JPEG 截图未检出，叠加图误识别出 3 行。"
        "周期拟合增加离群峰处理，矫正后优先使用连续格线信号，复测恢复这两张的尺寸。",
        _summary("首轮 5 张复测", first), _legend_summary("首轮 5 张复测图例", first),
        _summary("第二轮 5 张复测", second), _legend_summary("第二轮 5 张复测图例", second),
        _summary("第三轮 5 张复测", final), _legend_summary("第三轮 5 张复测图例", final),
        _summary("三轮 15 张复测合计", first + second + final),
        _legend_summary("三轮 15 张复测图例", first + second + final),
        *(_missing_detail(score) for score in dirty + first + second + final if score.sample.erased),
    ])
    if reference:
        lines.append("- 对照图读取 `docs/识别实测图纸_真值.png` 和随图颗数文件。"
                     "用已知的 36 px 格距和每格偏角的纯色像素建立真值，先核对其计数，再跑独立识别。"
                     "色卡取自该图的 6 个原始 RGB，验证范围是一张团队生成的带格内文字图纸。")
    lines.extend(["", "### 残余误差", ""])
    for score in all_scores:
        if score.wrong:
            description = score.grid_error
            if description is None and score.grid_ok:
                wrong = np.argwhere(np.asarray(score.result.codes) != score.truth)
                row, col = wrong[0]
                description = (f"首个错格为第 {row + 1} 行第 {col + 1} 列 "
                               f"`{score.truth[row, col]}` → `{score.result.codes[row][col]}`")
            lines.append(f"- **{score.sample.name}** {score.wrong} 格错误。{description or '检测几何超限'}。")
        if score.sample.legend and score.legend_match[0] < score.legend_match[1]:
            actual = score.result.legend.counts if score.result else {}
            affected = sorted(code for code in actual.keys() | score.expected_counts.keys()
                              if actual.get(code) != score.expected_counts.get(code))
            lines.append(f"- **{score.sample.name}** 图例未正确读取的色号为 {', '.join(affected)}。")
    lines.extend([
        "", "## STATUS", "",
        "这些数字来自已见合成样本和一张团队对照图。真实用户截图、拍摄光照、官方实物色卡和更强透视的表现仍待独立验收。"
        "整色补格坐标来自空格与颜色相似证据，由用户确认。", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行合成拼豆图纸盲测")
    parser.add_argument("--report", type=Path, help="中文 Markdown 报告路径，默认写入标准输出")
    parser.add_argument("--include-reference", action="store_true", help="附加团队 20×20 对照图实测")
    args = parser.parse_args()
    original = [evaluate(sample, *_render_with_geometry(sample), EXAMPLE_PALETTE) for sample in SAMPLES]
    blank_palette = Palette(EXAMPLE_PALETTE.name, (*EXAMPLE_PALETTE.colors, Swatch("BLANK", (255, 255, 255))))
    groups = (DIRTY_SAMPLES, BLIND_SAMPLES, SECOND_BLIND_SAMPLES, FINAL_BLIND_SAMPLES)
    dirty, first, second, final = (
        [evaluate(sample, *_render_with_geometry(sample), blank_palette if sample.blank_code else EXAMPLE_PALETTE)
         for sample in group]
        for group in groups
    )
    if any(score.result and score.result.legend.status == "unavailable" for score in dirty + first + second + final):
        parser.exit(2, "图例评测需要 tesserocr 和英文模型，安装方式见 core/API.md\n")
    reference = evaluate_reference() if args.include_reference else None
    report = make_report(original, dirty, first, second, final, reference)
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()


