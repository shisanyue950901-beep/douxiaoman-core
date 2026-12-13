"""将没有网格的形象图转换为 MARD 拼豆图纸。"""

from __future__ import annotations

import re
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from .cell_ocr import CellOCR
from .legend import Legend
from .palette import Palette, _rgb_to_lab, load_palette
from .recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT, ColorStat, Recognition


BLANK = "BLANK"
OUTLINE = "H7"


class SubjectNotFound(ValueError):
    """指定去底但没有分离出主体，或没有足够的不透明像素。"""


def _integer(value, name: str, low: int, high: int) -> int:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,3}", value):
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} 须为 {low} 到 {high} 的整数")
    return value


def _boolean(value, name: str) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
        return value.lower() in ("true", "1")
    raise ValueError(f"{name} 须为 true 或 false")


def parse_options(params: dict) -> dict:
    """校验查询串、JSON 或表单的同一套转换参数。"""
    if params.keys() - {"size", "max_colors", "background", "outline", "denoise"}:
        raise ValueError("未知转换参数，可用 size、max_colors、background、outline、denoise")
    size = params.get("size", 78)
    dimensions = size.lower().split("x") if isinstance(size, str) else [size]
    if len(dimensions) not in (1, 2):
        raise ValueError("size 须为边长或宽x高")
    columns = _integer(dimensions[0], "size", 8, 208)
    rows = _integer(dimensions[-1], "size", 8, 208)
    short = min(columns, rows)
    default_colors = 16 if short < 40 else 24 if short <= 64 else 32
    background = params.get("background", "auto")
    if background not in ("auto", "keep", "remove"):
        raise ValueError("background 须为 auto、keep 或 remove")
    return dict(columns=columns, rows=rows, background=background,
                max_colors=_integer(params.get("max_colors", default_colors), "max_colors", 1, 221),
                outline=_boolean(params.get("outline", False), "outline"),
                denoise=_boolean(params.get("denoise", True), "denoise"))


def _border(field):
    return np.concatenate((field[0], field[-1], field[:, 0], field[:, -1]))


def _outside(candidate: np.ndarray) -> np.ndarray:
    """仅从四边连通的部分取背景，保留封闭轮廓里的同色填充。"""
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    exterior = np.zeros(count, dtype=bool)
    exterior[_border(labels)] = True
    exterior[0] = False
    return exterior[labels]


def _cutout(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    # OpenCV 的 8 位 Lab 将亮度拉伸到了 0..255。
    base = np.median(_border(lab), axis=0).astype(np.float32)
    delta = lab - base
    delta[:, :, 0] *= 100 / 255
    distance = np.linalg.norm(delta, axis=2)
    spread = np.percentile(_border(distance), 95)
    if spread <= 2:
        return ~_outside(distance <= 4), "border"

    # 渐变棚拍底色会随位置变化。平滑且连到边界的区域作为背景种子。
    kernel = np.ones((3, 3), np.uint8)
    gradient = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, kernel).max(axis=2)
    smooth = _outside((gradient <= 7) & (distance < max(22, spread + 10)))
    seeds = np.where(smooth, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    seeds[cv2.erode(smooth.astype(np.uint8), kernel, iterations=2) != 0] = cv2.GC_BGD
    if smooth.mean() < 0.05:
        # 纹理复杂的照片没有足够的平滑背景，改用外圈估计背景分布。
        h, w = smooth.shape
        y, x = max(1, h // 20), max(1, w // 20)
        seeds.fill(cv2.GC_PR_BGD)
        seeds[y:-y, x:-x] = cv2.GC_PR_FGD
        seeds[[0, -1], :] = seeds[:, [0, -1]] = cv2.GC_BGD

    foreground = np.count_nonzero(seeds == cv2.GC_PR_FGD)
    if min(foreground, seeds.size - foreground) < 5:
        return ~smooth, "border"
    # GrabCut 用 k-means 初始化。固定当前请求线程的种子以便重复转换。
    cv2.setRNGSeed(42)
    cv2.grabCut(rgb, seeds, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
    mask = (seeds & 1) != 0
    # 明亮平滑的底面上，接触阴影会被图割粘到主体上。只清理与底面
    # 色度接近、沿亮度缓变且通向背景的窄带，避免吞掉整块灰色主体。
    if base[0] > 160 and smooth.mean() > 0.2:
        neutral = np.linalg.norm(delta[:, :, 1:], axis=2) < 5.5
        shadow = (gradient < 70) & (lab[:, :, 0] > base[0] * 0.4)
        # 脚间狭缝沿竖向仍是缓变的底面，横向却可能紧靠深色鞋边。
        _, top, _, height = cv2.boundingRect(mask.astype(np.uint8))
        foot = top + round(height * 0.9)
        vertical = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_GRADIENT, kernel[:, :1])
        # 仅放宽夹在两道暗边之间的窄缝，避免削掉鞋面等反光。
        dark = (lab[:, :, 0] < base[0] * 0.33).astype(np.uint8)
        narrow = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8)) != 0
        shadow[foot:] |= narrow[foot:] & (vertical[foot:] < 82) & (lab[foot:, :, 0] > base[0] * 0.36)
        shadow &= neutral & (delta[:, :, 0] < 2)
        trimmed = mask & ~_outside(~mask | shadow)
        if trimmed.sum() > 0.9 * mask.sum():
            mask = trimmed
    return mask, "grabcut"


def _despeckle(mask: np.ndarray) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    areas[0] = 0
    return (areas > areas.max() * 0.002)[labels]


def _refine_edge(rgba: Image.Image, mask: np.ndarray) -> Image.Image:
    """在原采样分辨率上沿窄边比较局部前后景色，恢复抗锯齿并减轻底色晕边。"""
    alpha = cv2.resize(mask.astype(np.float32), rgba.size, interpolation=cv2.INTER_LINEAR)
    core = alpha >= 0.5
    kernel = np.ones((3, 3), np.uint8)
    band = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_GRADIENT, kernel, iterations=2) != 0
    rgb = np.asarray(rgba)[:, :, :3]

    def local_color(region):
        sure = cv2.erode(region.astype(np.uint8), kernel)
        count = cv2.boxFilter(sure, cv2.CV_32F, (9, 9), normalize=False)[band]
        total = cv2.boxFilter(rgb * sure[:, :, None], cv2.CV_32F, (9, 9), normalize=False)[band]
        return total / np.maximum(count[:, None], 1), count

    fg, n_fg = local_color(core)
    bg, n_bg = local_color(~core)
    # 颜色不像两侧混合时（发丝、描线、纹理），沿用原图割。
    diff = fg - bg
    strength = (diff * diff).sum(axis=1)
    point = rgb[band] - bg
    fraction = np.clip((point * diff).sum(axis=1) / np.maximum(strength, 1), 0, 1)
    residual = np.linalg.norm(point - fraction[:, None] * diff, axis=1)
    valid = (n_fg >= 4) & (n_bg >= 4) & (strength > 24**2) & (residual < 24)
    alpha[band] = np.where(valid, fraction, alpha[band])
    # 极淡的混色不应扩大包围盒。
    alpha[alpha < 0.2] = 0
    clean = np.array(rgba)
    blend = (valid * (1 - fraction))[:, None]
    clean[band, :3] = np.rint(rgb[band] + (fg - rgb[band]) * blend)
    clean[:, :, 3] = np.rint(alpha * 255)
    return Image.fromarray(clean)


def _subject(image: Image.Image, background: str, denoise: bool):
    oriented = ImageOps.exif_transpose(image)
    original_size = oriented.size
    rgba = oriented.convert("RGBA")
    rgba.thumbnail((1024, 1024), Image.Resampling.BOX)
    alpha = rgba.getchannel("A")
    if background == "keep":
        return rgba, original_size, "keep"
    if alpha.getextrema()[0] < 128:
        method = "alpha"
        mask = np.asarray(alpha) >= 128
    else:
        # 限制图割内存和运行时间，不对原图大小的像素图运行 GrabCut。
        small = rgba.convert("RGB")
        small.thumbnail((512, 512))
        mask, method = _cutout(np.asarray(small))
        if not mask.any() or mask.all():
            if background == "remove":
                raise SubjectNotFound("无法区分主体和背景，请换图、上传透明底图或使用 keep")
            return rgba, original_size, "fallback_keep"
    if denoise:
        mask = _despeckle(mask)
        if method == "grabcut":
            # 只填图割产生的封闭针孔，保留透明底原图的全部镂空。
            _, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8))
            tiny = stats[:, cv2.CC_STAT_AREA] < max(3, mask.sum() * 0.0003)
            tiny[_border(labels)] = False
            mask |= tiny[labels]
    if not mask.any():
        raise SubjectNotFound("没有可用的不透明主体")
    if method == "alpha":
        # 仅以实心部分取框，保留紧贴边缘的半透明覆盖率。
        fringe = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
        rgba.putalpha(Image.fromarray(np.where(fringe, np.asarray(alpha), 0).astype(np.uint8)))
    else:
        rgba = _refine_edge(rgba, mask)
    return rgba, original_size, method


def _pixelate(image: Image.Image, options: dict):
    canvas, (source_w, source_h), method = _subject(image, options["background"], options["denoise"])
    columns, rows = options["columns"], options["rows"]
    if method.endswith("keep"):
        x, y, right, bottom = 0, 0, *canvas.size
    else:
        bounds = canvas.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
        if bounds is None:
            raise SubjectNotFound("没有可用的不透明主体")
        x, y, right, bottom = bounds
    margin = int(options["outline"])
    scale = min((columns - 2 * margin) / (right - x), (rows - 2 * margin) / (bottom - y))
    w = max(1, round((right - x) * scale))
    h = max(1, round((bottom - y) * scale))
    left, top = (columns - w) // 2, (rows - h) // 2
    lab, coverage = _sample(canvas.crop((x, y, right, bottom)), w, h)
    pixels = np.zeros((rows, columns, 3), np.float32)
    pixels[top:top + h, left:left + w] = lab
    visible = np.zeros((rows, columns), bool)
    # 图割的软边对绒毛略放宽。其余输入仍按半格覆盖率处理。
    solid = coverage >= (0.42 if method == "grabcut" else 0.5)
    if method in ("alpha", "border") and (right - x) >= 4 * w and (bottom - y) >= 4 * h:
        # 只接回两侧透空、沿轴向连续且连到实心部分的细笔画。
        adjacent = _neighbors(coverage).reshape(h, w, 2, 2)
        ridge = adjacent.max(axis=3).min(axis=2) < 0.1
        stroke = (coverage >= 0.25) & ridge
        _, labels = cv2.connectedComponents((solid | stroke).astype(np.uint8), connectivity=4)
        solid |= stroke & np.isin(labels, labels[solid])
    visible[top:top + h, left:left + w] = solid
    if not visible.any():
        raise SubjectNotFound("当前尺寸下没有可拼的主体，请增大尺寸或检查透明度")

    # 让校对页仍可回到 EXIF 校正后的原图取色。留白格的边界可以在原图外。
    x_lines = (x + (np.arange(columns + 1) - left) * (right - x) / w) * source_w / canvas.width
    y_lines = (y + (np.arange(rows + 1) - top) * (bottom - y) / h) * source_h / canvas.height
    return pixels, visible, x_lines.tolist(), y_lines.tolist(), method


def _sample(image: Image.Image, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """每格按 4×4 子格采样。先预乘透明度，再在 Lab 中求面积均值。"""
    data = np.array(image, np.float32) / 255
    data[:, :, :3] *= data[:, :, 3:]
    n = 4 if min(image.width / w, image.height / h) >= 4 else 1
    tile = cv2.resize(data, (w * n, h * n), interpolation=cv2.INTER_AREA)
    alpha = tile[:, :, 3:]
    rgb = tile[:, :, :3] / np.maximum(alpha, 1e-6)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    if n == 1:
        return lab, alpha[:, :, 0]
    weight = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    mean = cv2.resize(lab * alpha, (w, h), interpolation=cv2.INTER_AREA)
    mean /= np.maximum(weight[:, :, None], 1e-6)

    _emphasize(mean, weight, lab, alpha)
    return mean, weight


def _emphasize(mean, weight, lab, alpha):
    """局部极值和细暗线向格内最有代表性的四个子格偏移，平滑区域保留均值。"""
    h, w = weight.shape
    center = cv2.medianBlur(mean, 3)
    delta = mean - center
    delta[weight < 0.5] = 0
    strength = np.linalg.norm(delta, axis=2)
    chroma = np.linalg.norm(delta[:, :, 1:], axis=2)
    kernel = np.ones((3, 3), np.uint8)
    peak = (strength == cv2.dilate(strength, kernel)) & (strength > 12)
    # 狭窄色点以局部色度极值定位，不让相邻的强明暗边吞掉它。
    color_score = chroma + 0.4 * strength + 0.25 * np.linalg.norm(mean[:, :, 1:], axis=2)
    color_score[weight < 0.5] = 0
    colored = (color_score == cv2.dilate(color_score, kernel)) & (chroma > 7)
    # 比左右或上下两侧都暗的窄线，包括紧靠透明区的外轮廓。
    light = mean[:, :, 0]
    edges = _neighbors(np.where(weight >= 0.5, light, 100))
    thin = (edges.reshape(h, w, 2, 2).min(axis=3).max(axis=2) - light) > 10
    strong = (peak | colored | thin) & (weight >= 0.5)
    parts = lab.reshape(h, 4, w, 4, 3).swapaxes(1, 2)[strong].reshape(-1, 16, 3)
    opaque = alpha.reshape(h, 4, w, 4).swapaxes(1, 2)[strong].reshape(-1, 16)
    projection = (parts - mean[strong, None]) * delta[strong, None]
    # 色度突出的点优先保留颜色，避免在金属反光处只选到白色高光。
    chromatic = colored[strong]
    projection[chromatic, :, 0] *= 0.22
    score = projection.sum(axis=2)
    lines = thin[strong] & ~chromatic
    score[lines] = -parts[lines, :, 0]
    score[opaque < 0.25] = -np.inf
    best = np.argsort(score, axis=1)[:, -4:]
    accent = np.take_along_axis(parts, best[:, :, None], axis=1).mean(axis=1)
    shift = accent - mean[strong]
    vivid = chromatic & (np.linalg.norm(accent[:, 1:], axis=1) >= 32)
    vivid &= (center[strong, 0] < 50) & (np.linalg.norm(mean[strong, 1:], axis=1) < 48)
    # 暗底明亮色点用本格高光提亮，同时保留彩色子格的色度。
    shine = vivid & (delta[strong, 0] > 5)
    bright = np.where(opaque > 0.5, parts[:, :, 0], 0)
    shift[shine, 0] += 0.85 * (bright[shine].max(axis=1) - accent[shine, 0])
    boost = np.where(vivid, 0.95, np.where(lines, 0.32, 0.1))
    # 避免大面积的亮色边缘也被当作小色点。
    boost[(mean[strong, 0] > 58) & vivid] = 0.25
    mean[strong] += shift * np.minimum(boost, 60 / np.maximum(np.linalg.norm(shift, axis=1), 1))[:, None]


def _select(lab, card, nearest, limit, outline, weights):
    """按加权 ΔE 的 1.5 次方贪心选色，再逐色尝试替换。描边不可替换。"""
    used, inverse = np.unique(nearest, return_inverse=True)
    candidates = np.union1d(used, [outline]) if outline is not None else used
    if len(candidates) <= limit:
        return candidates

    counts = np.bincount(inverse, weights)
    centers = np.column_stack([np.bincount(inverse, c * weights) / counts for c in lab.T])
    costs = np.linalg.norm(centers[:, None] - card[candidates], axis=2) ** 1.5 * counts[:, None]
    first = np.searchsorted(candidates, outline) if outline is not None else costs.sum(axis=0).argmin()
    chosen = [first]
    best = costs[:, first]
    while len(chosen) < limit:
        gains = np.maximum(best[:, None] - costs, 0).sum(axis=0)
        if gains.max() <= 0:
            break
        index = gains.argmax()
        chosen.append(index)
        best = np.minimum(best, costs[:, index])
    for i in range(int(outline is not None), len(chosen)):
        others = chosen[:i] + chosen[i + 1:]
        fallback = costs[:, others].min(axis=1, initial=np.inf)
        chosen[i] = np.minimum(fallback[:, None], costs).sum(axis=0).argmin()
    return np.sort(candidates[chosen])


def _neighbors(grid: np.ndarray) -> np.ndarray:
    padded = np.pad(grid, 1, constant_values=-1)
    return np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]], axis=2)


def _smooth(indices, costs, visible, penalty):
    """仅合并低损失的孤立格，以源图色差的增量决定是否保留。"""
    ids = np.full(indices.shape, -1, np.int32)
    ids[visible] = np.arange(len(costs))
    costs -= costs.min(axis=1, keepdims=True)
    costs *= penalty[:, None]
    for _ in range(2):
        single = visible & (_neighbors(indices) != indices[:, :, None]).all(axis=2)
        adjacent = _neighbors(np.where(single, -1, indices))[single]
        rows = ids[single]
        loss = costs[rows[:, None], adjacent]
        loss[adjacent < 0] = np.inf
        best = adjacent[np.arange(len(rows)), loss.argmin(axis=1)]
        indices[single] = np.where(loss.min(axis=1) <= 7, best, indices[single])

        # 两颗相邻的零散格可以选共同的第三色，避免互换或把细线并入底色。
        single = visible & (_neighbors(indices) != indices[:, :, None]).all(axis=2)
        pairs = []
        for dy, dx in ((1, 0), (0, 1)):
            y, x = np.nonzero(single[:-1] & single[1:] if dy else single[:, :-1] & single[:, 1:])
            for start in range(0, len(y), 2048):
                a, b = y[start:start + 2048], x[start:start + 2048]
                combined = costs[ids[a, b]] + costs[ids[a + dy, b + dx]]
                loss = combined.min(axis=1)
                keep = loss <= 12
                pairs.extend(zip(loss[keep], a[keep], b[keep], a[keep] + dy, b[keep] + dx,
                                 combined[keep].argmin(axis=1)))
        for loss, y1, x1, y2, x2, color in sorted(pairs):
            if single[y1, x1] and single[y2, x2]:
                indices[y1, x1] = indices[y2, x2] = color
                single[y1, x1] = single[y2, x2] = False


def _quantize(lab: np.ndarray, visible: np.ndarray, palette: Palette, limit: int,
              outline: int | None, denoise: bool) -> np.ndarray:
    card = _rgb_to_lab([c.rgb for c in palette.colors]).astype(np.float32)
    pixels = lab[visible]
    # 分块算全卡色差，最大板也无需一次构造 208² × 220 × 3 的差值数组。
    costs = np.empty((len(pixels), len(card)), np.float32)
    for start in range(0, len(pixels), 2048):
        batch = slice(start, start + 2048)
        costs[batch] = np.linalg.norm(pixels[batch, None] - card, axis=2)
    # 浅暖色渐变与高对比细节提高选色权重，并收紧后续去噪的改色预算。
    light, a, b = pixels.T
    warm = (light > 55) & (a > 3) & (a < 28) & (b > 3) & (b < 30)
    contrast = np.linalg.norm((lab - cv2.medianBlur(lab, 3))[visible], axis=1)
    weights = 1 + 2.5 * warm + np.clip((contrast - 12) / 16, 0, 2)
    selected = _select(pixels, card, costs.argmin(axis=1), limit, outline, weights)
    if len(selected) < len(card):
        costs = costs[:, selected]
    indices = np.full(visible.shape, -1, dtype=np.int32)
    indices[visible] = costs.argmin(axis=1)
    if denoise:
        _smooth(indices, costs, visible, np.where(contrast > 23, 2.5, np.where(warm, 1.9, 1.0)))
    indices[visible] = selected[indices[visible]]
    return indices


def convert_image(image: Image.Image, /, **params) -> dict:
    """返回校对页可用的 JSON 对象。转换固定用内置 MARD 色卡。"""
    options = parse_options(params)
    lab, visible, x_lines, y_lines, method = _pixelate(image, options)
    palette = load_palette("mard-221")
    names = [color.code for color in palette.colors]
    outline = names.index(OUTLINE) if options["outline"] else None
    indices = _quantize(lab, visible, palette, options["max_colors"], outline, options["denoise"])
    if outline is not None:
        expanded = cv2.dilate(visible.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        indices[(expanded != 0) & ~visible] = outline

    codes = np.asarray(names + [BLANK])[indices].tolist()
    counts = dict(sorted(Counter(c for row in codes for c in row if c != BLANK).items()))
    result = Recognition(
        codes=codes, counts=counts, blank_code=BLANK, x_lines=x_lines, y_lines=y_lines,
        image_to_grid=np.eye(3).tolist(), model_version="core-convert-v1",
        legend=Legend("available", counts, []),
        color_stats=[ColorStat(code, n, n, 0) for code, n in counts.items()],
        confidence=np.ones(visible.shape).tolist(), confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        review_limit=DEFAULT_REVIEW_LIMIT, low_confidence=[], suspicious_cells=[], suspicious_total=0,
        missing_color_hints=[], cell_ocr=CellOCR("not_run"),
    ).to_payload(palette)
    result["legend"]["source"] = "generated"
    hex_map = {color.code: "#%02X%02X%02X" % color.rgb for color in palette.colors if color.code in counts}
    result.update(hex_map={**hex_map, BLANK: "#FFFFFF"}, total_beads=sum(counts.values()),
                  color_count=len(counts), conversion={**options, "background_method": method})
    return result
