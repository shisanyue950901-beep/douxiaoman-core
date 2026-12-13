"""识别手机查看器截图中的图纸、黑边和底部图例。"""

from dataclasses import dataclass

import numpy as np

from .framed_grid import framed_grid
from .grid import GridDetectionError, _grid_candidates
from .numbered_grid import gray_scales
from .photo import _axis_extent, _axis_periods, _phase_contrast


@dataclass(frozen=True)
class Screenshot:
    pixels: np.ndarray
    x_lines: np.ndarray
    y_lines: np.ndarray
    transform: np.ndarray
    legend: np.ndarray
    framed: bool = False
    indexed: bool = False


def _page_rows(rgb: np.ndarray) -> tuple[int, int] | None:
    """从两端的深色带找内容页。查看器文字只占各行的一小部分。"""
    height, width = rgb.shape[:2]
    sample = rgb[:, ::max(1, width // 256)]
    has_content = np.mean(sample.max(axis=2) >= 34, axis=1) >= 0.25
    stable = np.flatnonzero(np.convolve(has_content, np.ones(5, dtype=int), "valid") == 5)
    if not len(stable):
        return None
    top, bottom = int(stable[0]), int(stable[-1] + 5)
    margin = max(8, round(0.04 * height))
    if min(top, height - bottom) < margin or bottom - top < 0.30 * height:
        return None
    return top, bottom


def _extend(contrast: np.ndarray, lines: np.ndarray) -> np.ndarray:
    # 取沿垂直格线的跨格证据。涂满深色的行列可能消掉弱格线，允许主网格内有短缺口。
    pitch = lines[1] - lines[0]
    profile = np.maximum(contrast, 0).mean(axis=0)
    extra = max(2, round(0.16 * (len(lines) - 1)))
    starts = lines[0] + pitch * np.arange(-extra, len(lines) - 1 + extra)
    offsets = pitch * np.linspace(0.25, 0.75, 7)
    evidence = np.median(np.interp(starts[:, None] + offsets, np.arange(len(profile)), profile,
                                  left=0, right=0), axis=1)
    first, last = extra, len(starts) - extra - 1
    left, right = first, last
    minimum = max(3, 0.8 * np.percentile(evidence[first:last + 1], 75))
    # 强证据行和主网格之间的大部分行仍须有较弱的同相证据。跨过空白会把图例或水印接进网格。
    for index in range(extra):
        near, far = first - index - 1, last + index + 1
        if evidence[near] >= minimum and np.mean(evidence[near:first] >= 1.15) >= 0.8:
            left = near
        if evidence[far] >= minimum and np.mean(evidence[last + 1:far + 1] >= 1.15) >= 0.8:
            right = far
    return np.r_[starts[left:right + 1], starts[right] + pitch]


def _verified(indices: np.ndarray, contrast: np.ndarray, along: np.ndarray, across: np.ndarray) -> bool:
    lines = contrast[(indices > across[0]) & (indices < across[-1])]
    start, end = np.rint(along[[0, -1]]).astype(int)
    if not len(lines) or start < 0 or end >= contrast.shape[1]:
        return False
    bands = np.array_split(lines[:, start:end], 3, axis=1)
    # 每根线至少在某一带有支撑。中间一带可能被色块覆盖，不能单独决定网格尺寸。
    support = np.array([(band >= 2).mean(axis=1) for band in bands])
    return bool(np.all(np.mean(support >= 0.23, axis=1) >= 0.55)
                and np.mean(np.max(support, axis=0) >= 0.30) >= 0.85)


def _screenshot_grid(cv, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    smooth = cv.GaussianBlur(gray, (0, 0), 1.05)
    local = cv.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(smooth)
    enhanced = cv.addWeighted(smooth, 0.65, local, 0.35, 0)
    found = cv.createLineSegmentDetector().detect(enhanced)[0]
    if found is None:
        return None
    segments = found.reshape(-1, 2, 2)
    horizontal = _axis_periods(enhanced, segments)
    vertical = _axis_periods(enhanced.T, segments[..., ::-1])
    pairs = sorted(((x[2] * y[2] * min(x[0], y[0]), x, y) for x in horizontal for y in vertical
                    if 0.80 <= x[0] / y[0] <= 1.25), reverse=True)
    for _, (xp, xo, _), (yp, yo, _) in pairs[:6]:
        yi, yc = _phase_contrast(cv, enhanced, yp, yo)
        xi, xc = _phase_contrast(cv, enhanced.T, xp, xo)
        x = _axis_extent(yc, xp, xo)
        y = _axis_extent(xc, yp, yo)
        if x is None or y is None:
            continue
        # 用内框限定交叉证据，去掉虽与单轴同相、却处于标题或水印区的响应。
        x = _extend(yc[(yi > y[0]) & (yi < y[-1])], x)
        y = _extend(xc[(xi > x[0]) & (xi < x[-1])], y)
        if _verified(yi, yc, x, y) and _verified(xi, xc, y, x):
            return x, y
    return None


def prepare_screenshot(rgb: np.ndarray) -> Screenshot | None:
    try:
        import cv2 as cv
    except ImportError:
        return None

    # A tilted display can have bright slivers and moiré in both black bars.
    # Try the page's own frame before imposing horizontal screenshot bounds.
    h, w = rgb.shape[:2]
    if (min(h, w) >= 160 and
            all(np.median(rgb[row, ::4]) < 60 for row in (h//24, h-1-h//24))):
        scales = gray_scales(cv, rgb)
        if scales is not None:
            return Screenshot(*scales, indexed=True)
        framed = framed_grid(cv, rgb)
        if framed is not None:
            return Screenshot(*framed, framed=True)
    bounds = _page_rows(rgb)
    if bounds is None:
        return None
    page_top, page_bottom = bounds
    page = rgb[page_top:page_bottom]
    height, width = page.shape[:2]
    scale = min(1, 1920 / max(height, width))
    if min(height, width) * scale < 64:
        return None
    gray = cv.cvtColor(page, cv.COLOR_RGB2GRAY)
    if scale < 1:
        gray = cv.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv.INTER_AREA)
    grid = _screenshot_grid(cv, gray)
    if grid is None:
        # 网线清晰的短表格可能只有倍频候选；裁掉黑边后仍可用原来的直线拟合。
        try:
            x, y = _grid_candidates(page, prefer_coherent=True)
        except GridDetectionError:
            return None
    else:
        x, y = grid
        # 回到原分辨率取色，保留 EXIF 定向后原图与取色图之间的映射。
        x = (x + 0.5) * width / gray.shape[1] - 0.5
        y = (y + 0.5) * height / gray.shape[0] - 0.5
    left, top = np.maximum(0, np.floor([x[0], y[0]]).astype(int))
    right, bottom = np.ceil([x[-1], y[-1]]).astype(int)
    transform = np.array([[1, 0, -left], [0, 1, -top - page_top], [0, 0, 1]], dtype=float)
    return Screenshot(page[top:bottom + 1, left:right + 1], x - left, y - top, transform, page[bottom + 1:])
