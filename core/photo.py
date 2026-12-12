"""从拍屏照片中分离周期网格和屏幕边框。"""

import numpy as np


_MAX_ANALYSIS_EDGE = 1920
_MIN_PITCH = 8
_MIN_CELLS = 8


class PhotoClippedError(ValueError):
    """存在可定位的网格，但边缘的格子没有完整入镜。"""


def _axis_periods(gray: np.ndarray, segments: np.ndarray) -> list[tuple[float, float, float]]:
    """用投影频谱找格距，用沿格线方向的线段确定相位。"""
    height, width = gray.shape
    delta = np.diff(segments, axis=1)[:, 0]
    lengths = np.abs(delta[:, 1])
    keep = (lengths >= _MIN_PITCH) & (np.abs(delta[:, 0]) <= lengths * 0.05)
    centers = segments[keep].mean(axis=1)[:, 0]
    lengths = lengths[keep]
    signal = np.minimum(np.abs(np.diff(gray.astype(np.float32), axis=1)), 40).mean(axis=0)
    fft_size = 8 * width
    spectrum = np.abs(np.fft.rfft((signal - np.median(signal)) * np.hanning(width - 1), n=fft_size))
    peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] >= spectrum[2:])) + 1
    peaks = peaks[(peaks >= fft_size * _MIN_CELLS / width) & (peaks <= fft_size / _MIN_PITCH)]
    periods = []
    for peak in peaks[np.argsort(spectrum[peaks])[-14:]]:
        pitch = fft_size / peak
        long_enough = lengths >= 1.45 * pitch
        if np.count_nonzero(long_enough) < _MIN_CELLS:
            continue
        positions = centers[long_enough]
        weights = np.minimum(lengths[long_enough], height * 0.14)
        # 频谱峰受画幅和透视残差影响，在邻域内用线段重新估计周期。
        trials = pitch * np.linspace(0.986, 1.014, 29)
        waves = np.exp(2j * np.pi * positions[None, :] / trials[:, None])
        phase = np.einsum("ij,j->i", waves, weights)
        index = np.argmax(np.abs(phase))
        coherence = np.abs(phase[index]) / weights.sum()
        if coherence < 0.48:
            continue
        pitch = trials[index]
        origin = np.angle(phase[index]) * pitch / (2 * np.pi) % pitch
        occupied = np.unique(np.rint((positions - origin) / pitch)).size
        if occupied >= _MIN_CELLS:
            periods.append((pitch, origin, float(coherence * spectrum[peak])))
    return periods


def _phase_contrast(cv, gray: np.ndarray, pitch: float, origin: float) -> tuple[np.ndarray, np.ndarray]:
    """同一邻域内比较格线和格心附近的边缘，抑制摩尔纹和背景纹理。"""
    h = len(gray)
    radius = max(1, round(pitch * 0.08))
    offset = round(pitch * 0.33)
    lines = np.rint(np.arange(origin, h, pitch)).astype(int)
    lines = lines[(lines >= offset + radius) & (lines < h - offset - radius)]
    values = gray.astype(np.float32)
    gradients = np.abs(values[2 * radius:] - values[:-2 * radius])
    gradients = np.pad(gradients, ((radius, radius), (0, 0)))
    nearby = cv.dilate(gradients, np.ones((2 * radius + 1, 1), np.uint8))
    on = np.minimum(nearby[lines], 30)
    off = (np.minimum(nearby[lines - offset], 30) + np.minimum(nearby[lines + offset], 30)) / 2
    return lines, on - off


def _axis_extent(contrast: np.ndarray, pitch: float, origin: float) -> np.ndarray | None:
    if len(contrast) < _MIN_CELLS:
        return None
    # 格子中心沿垂直方向应有多处交叉证据。整张图的平均亮度不能区分边框和图纸。
    profile = np.maximum(contrast, 0).mean(axis=0)
    starts = origin + pitch * np.arange(np.floor(-origin / pitch), np.ceil((len(profile) - origin) / pitch))
    offsets = np.linspace(0.33, 0.67, 7) * pitch
    positions = starts[:, None] + offsets
    values = np.median(np.interp(positions, np.arange(len(profile)), profile, left=0, right=0), axis=1)
    inside = values >= max(1.2, 0.45 * np.percentile(values, 75))
    # 边界至少连续支撑三格，孤立图标或单条边框无法拉长图纸。
    runs = np.flatnonzero(np.convolve(inside, np.ones(3, int), "valid") == 3)
    if not len(runs) or runs[-1] - runs[0] + 3 < _MIN_CELLS:
        return None
    left, right = runs[0], runs[-1] + 3
    return np.r_[starts[left:right], starts[right - 1] + pitch]


def _verify_axis(indices: np.ndarray, contrast: np.ndarray, along: np.ndarray, across: np.ndarray) -> bool:
    pitch = across[1] - across[0]
    contrast = contrast[(indices > across[0] + pitch / 2) & (indices < across[-1] - pitch / 2)]
    if len(contrast) < _MIN_CELLS - 1:
        return False
    start, end = np.clip(np.rint(along[[0, -1]]).astype(int), 0, contrast.shape[1])
    if end - start < _MIN_CELLS * _MIN_PITCH:
        return False
    # 三条区域带均须验证到同相位的格线，排除仅有局部表格、条纹或文字的图像。
    for band in np.array_split(contrast[:, start:end], 3, axis=1):
        support = (band >= 2).mean(axis=1)
        if np.mean(support >= 0.27) < 0.65 or band.mean() < 0.75:
            return False
    return True


def _grid_continues(indices: np.ndarray, contrast: np.ndarray, along: np.ndarray, across: np.ndarray) -> bool:
    in_grid = (indices > across[0]) & (indices < across[-1])
    profile = np.maximum(contrast[in_grid], 0).mean(axis=0)
    pitch = along[1] - along[0]
    offsets = pitch * np.linspace(0.35, 0.75, 9)
    # 被切掉大半的边缘格可能没有足够证据进入主范围。检查边界外是否还有垂直格线。
    bounds = along[[0, -1], None]
    offsets = offsets * np.array([[1], [-1]])
    samples = np.arange(len(profile))
    inside = np.interp(bounds + offsets, samples, profile, left=0, right=0).mean(axis=1)
    outside = np.interp(bounds - offsets, samples, profile, left=0, right=0).mean(axis=1)
    return bool(np.any(outside >= np.maximum(1.8, 0.30 * inside)))


def _covered(cv, source_shape: tuple[int, ...], transform: np.ndarray, x: np.ndarray, y: np.ndarray) -> bool:
    """四个角的格内区域都必须来自原图，防止把被拍掉的行列悄悄丢弃。"""
    margin_x, margin_y = (x[1] - x[0]) * 0.18, (y[1] - y[0]) * 0.18
    left, right = x[0] + margin_x, x[-1] - margin_x
    top, bottom = y[0] + margin_y, y[-1] - margin_y
    corners = np.array([[[left, top], [right, top], [right, bottom], [left, bottom]]])
    source = cv.perspectiveTransform(corners, np.linalg.inv(transform))[0]
    return bool(np.all(source >= 0) and np.all(source < np.asarray(source_shape[:2][::-1]) - 1))


def prepare_photo(
    cv, rgb: np.ndarray, rectification: tuple[np.ndarray, tuple[int, int]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """返回裁切后的 RGB、两轴网格线和原图映射，证据不足时返回 None。"""
    transform, size = rectification if rectification is not None else (np.eye(3), rgb.shape[:2][::-1])
    scale = min(1, _MAX_ANALYSIS_EDGE / max(size))
    if min(size) * scale < _MIN_CELLS * _MIN_PITCH:
        return None
    # 先做抗锯齿缩小，再拉正分析用灰度图。取色时单独处理彩色图，不改变色卡的色差尺度。
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    preview_size = None
    if scale < 1:
        height, width = rgb.shape[:2]
        preview_size = round(width * scale), round(height * scale)
        if min(preview_size) < 2:
            return None
        gray = cv.resize(gray, preview_size, interpolation=cv.INTER_AREA)
        resize = np.diag([preview_size[0] / width, preview_size[1] / height, 1])
        transform = np.diag([scale, scale, 1]) @ transform
        warp = transform @ np.linalg.inv(resize)
        size = tuple(round(side * scale) for side in size)
    else:
        warp = transform
    gray = cv.warpPerspective(gray, warp, size, flags=cv.INTER_LINEAR, borderValue=248)
    gray = cv.GaussianBlur(gray, (0, 0), 1.05)
    contrast = cv.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
    enhanced = cv.addWeighted(gray, 0.65, contrast, 0.35, 0)
    detected = cv.createLineSegmentDetector().detect(enhanced)[0]
    if detected is None:
        return None
    segments = detected.reshape(-1, 2, 2)
    horizontal = _axis_periods(enhanced, segments)
    vertical = _axis_periods(enhanced.T, segments[..., ::-1])
    # 两轴可能随相机透视和画布比例略有差异。配对时优先真实格距，降低半格谐波的得分。
    pairs = ((x[2] * y[2] * min(x[0], y[0]), x, y) for x in horizontal for y in vertical
             if 0.75 <= x[0] / y[0] <= 1.33)
    candidate = max(pairs, default=None)
    if candidate is None:
        return None
    _, (xp, xo, _), (yp, yo, _) = candidate
    y_indices, y_contrast = _phase_contrast(cv, enhanced, yp, yo)
    x_indices, x_contrast = _phase_contrast(cv, enhanced.T, xp, xo)
    x = _axis_extent(y_contrast, xp, xo)
    y = _axis_extent(x_contrast, yp, yo)
    if x is None or y is None:
        return None
    if not _covered(cv, rgb.shape, transform, x, y):
        raise PhotoClippedError("候选网格延伸出照片画幅，请重新拍摄并完整拍入图纸四边")
    if not (_verify_axis(y_indices, y_contrast, x, y) and _verify_axis(x_indices, x_contrast, y, x)):
        return None
    if (_grid_continues(y_indices, y_contrast, x, y) or _grid_continues(x_indices, x_contrast, y, x)):
        raise PhotoClippedError("候选网格外仍有格线，请重新拍摄并完整拍入图纸四边")

    left, top = np.floor([x[0], y[0]]).astype(int)
    right, bottom = np.ceil([x[-1], y[-1]]).astype(int)
    crop = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
    source = cv.resize(rgb, preview_size, interpolation=cv.INTER_AREA) if preview_size else rgb
    pixels = cv.warpPerspective(source, crop @ warp, (int(right - left + 1), int(bottom - top + 1)),
                                flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    # 拍屏的彩色条纹多出现在高频色度。亮度轻度平滑，保留小字和格边。
    ycbcr = cv.cvtColor(pixels, cv.COLOR_RGB2YCrCb)
    luminance = cv.GaussianBlur(ycbcr[..., 0], (0, 0), 0.55)
    chroma = cv.GaussianBlur(ycbcr[..., 1:], (0, 0), 1.25)
    pixels = cv.cvtColor(np.dstack((luminance, chroma)), cv.COLOR_YCrCb2RGB)
    return pixels, x - left, y - top, crop @ transform
