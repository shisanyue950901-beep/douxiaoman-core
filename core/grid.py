"""恢复图纸网格，必要时校正小角度旋转和透视。"""

import numpy as np

from .photo import PhotoClippedError, prepare_photo


class GridDetectionError(ValueError):
    """图片中没有足够的证据确认网格的尺寸、边界或对齐。"""


_MIN_PITCH = 6


def _line_signals(pixels: np.ndarray, coherent: bool = False) -> tuple[np.ndarray, np.ndarray]:
    height = len(pixels)
    scanlines = np.linspace(0, height - 1, min(height, 384), dtype=int)
    pixels = pixels[scanlines].astype(np.int16)
    edges = np.abs(np.diff(pixels, axis=1)).mean(axis=(0, 2))
    length = pixels.shape[1]
    lines = np.zeros(length)
    for radius in range(1, 4):
        middle = pixels[:, radius:-radius]
        before = np.abs(middle - pixels[:, :-2 * radius]).mean(axis=2)
        after = np.abs(middle - pixels[:, 2 * radius:]).mean(axis=2)
        # 网格线中心通常与两侧都不同，单边颜色跳变只用于外框确认。
        strength = np.minimum(before, after)
        if coherent and len(scanlines) >= 16:
            # 字符笔画和孤立的页边装饰通常无法沿同一根线连续保持双侧对比。
            stride = max(1, round(6 * len(scanlines) / height))
            strength = np.minimum(np.minimum(strength[:-2 * stride], strength[stride:-stride]),
                                  strength[2 * stride:])
        lines[radius:-radius] = np.maximum(lines[radius:-radius], strength.mean(axis=0) / radius**0.5)
    return lines, edges


def _peaks(signal: np.ndarray) -> np.ndarray:
    median = np.median(signal)
    threshold = max(3.5, signal.max() * 0.18, median + 2 * np.median(np.abs(signal - median)))
    middle = signal[1:-1]
    candidates = np.flatnonzero((middle >= threshold) & (middle >= signal[:-2]) & (middle >= signal[2:])) + 1
    groups = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
    return np.array([group.mean() for group in groups if len(group)])


def _fit_lines(peaks: np.ndarray, signal: np.ndarray, reject_outliers: bool = False) -> np.ndarray:
    if len(peaks) < 2:
        return np.array([])
    gaps = np.diff(peaks)
    weights = signal[np.rint(peaks).astype(int)] / signal.max()
    minimum_support = 0.58 * weights.sum()
    possible_pitches = np.unique(np.round((gaps[:, None] / [1, 2, 3]).ravel(), 1))
    best_lines = np.array([])
    best_score = 0.0
    for pitch in possible_pitches[possible_pitches >= _MIN_PITCH]:
        steps = np.maximum(1, np.rint(gaps / pitch)).astype(int)
        tolerance = max(1.5, pitch * 0.08)
        # 相邻峰的定位误差可能方向相反，组内的单峰拟合仍使用更严格的容差。
        gap_tolerance = max(2.0, 1.5 * tolerance)
        splits = np.flatnonzero((steps > 3) | (np.abs(gaps - steps * pitch) > gap_tolerance)) + 1
        for group in np.split(np.arange(len(peaks)), splits):
            if len(group) < 2:
                continue
            support = weights[group].sum()
            if support < minimum_support:
                continue
            positions = peaks[group]
            slots = np.r_[0, np.cumsum(steps[group[:-1]])]
            if reject_outliers:
                # 截图外框可能恰好离真格线约一个格距。先用稳健截距排除偏离该周期的峰。
                offsets = positions - pitch * slots
                keep = np.abs(offsets - np.median(offsets)) <= tolerance
                slots, positions, group = slots[keep], positions[keep], group[keep]
                if len(group) < 2 or weights[group].sum() < minimum_support:
                    continue
                slots = slots - slots[0]
            if not np.any(np.diff(slots) == 1) or len(group) / (slots[-1] + 1) < 0.72:
                continue
            centered = slots - slots.mean()
            fitted_pitch = np.dot(centered, positions - positions.mean()) / np.dot(centered, centered)
            origin = positions.mean() - fitted_pitch * slots.mean()
            residuals = positions - (origin + fitted_pitch * slots)
            if fitted_pitch < _MIN_PITCH or np.max(np.abs(residuals)) > tolerance:
                continue
            missing = slots[-1] + 1 - len(group)
            score = support - 0.65 * missing - np.mean(np.abs(residuals)) / tolerance
            if score > best_score:
                best_score = score
                best_lines = origin + fitted_pitch * np.arange(slots[-1] + 1)
    return best_lines


def _detect_axis(pixels: np.ndarray, axis: str, coherent: bool = False) -> np.ndarray:
    length = pixels.shape[1]
    if length < 2 * _MIN_PITCH:
        raise GridDetectionError(f"{axis}像素不足，无法检测网格")
    signal, edges = _line_signals(pixels, coherent)
    peaks = _peaks(signal)
    lines = _fit_lines(peaks, signal)
    if len(lines) < 3:
        lines = _fit_lines(peaks, signal, reject_outliers=True)
    if len(lines) >= 2:
        pitch = lines[1] - lines[0]
        edge_threshold = max(3.5, edges.max() * 0.18)
        # 外边框与留白同色，或恰好碰到图像边缘时，可能只留下单侧边缘。
        start, end = lines[0] - pitch, lines[-1] + pitch
        for position, at_start in ((start, True), (end, False)):
            if not -3 <= position <= length + 2:
                continue
            # 只检查朝图纸内部的一侧，避免把外部留白的边缘当作边框。
            center = round(position)
            lo, hi = (center, center + 4) if at_start else (center - 4, center)
            nearby = edges[max(0, lo):min(len(edges), hi)]
            if nearby.size and nearby.max() >= edge_threshold:
                lines = np.r_[max(0, position), lines] if at_start else np.r_[lines, min(length - 1, position)]
    if len(lines) < 3:
        raise GridDetectionError(f"{axis}缺少足够的等距网格线")
    return lines


def detect_grid(rgb: np.ndarray, coherent: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """返回列边界与行边界的像素坐标（允许亚像素拟合）。"""
    return _detect_axis(rgb, "横向", coherent), _detect_axis(rgb.transpose(1, 0, 2), "纵向", coherent)


def _line_family(segments: np.ndarray, width: int, height: int, scale: int) -> tuple[float, float] | None:
    delta = segments[:, 1] - segments[:, 0]
    length = np.abs(delta[:, 0])
    keep = (length >= width * 0.26) & (np.abs(delta[:, 1]) < length * 0.24)
    if np.count_nonzero(keep) < 2:
        return None
    slopes = delta[keep, 1] / delta[keep, 0]
    weights = length[keep] ** 2
    centers = segments[keep].mean(axis=1)
    positions = (centers[:, 1] + slopes * (width / 2 - centers[:, 0]) - height / 2) / scale

    # 用分布在两侧的长线拟合方向随位置的变化，并排除边框等离群直线。
    best = None
    best_support = 0.0
    longest = np.argsort(weights)[-40:]
    for i in longest:
        for j in longest:
            separation = positions[j] - positions[i]
            if separation < 0.35 * height / scale:
                continue
            gradient = (slopes[j] - slopes[i]) / separation
            intercept = slopes[i] - gradient * positions[i]
            if abs(gradient) > 0.24:
                continue
            inliers = np.abs(slopes - intercept - gradient * positions) <= 0.012
            support = weights[inliers].sum()
            if support > best_support:
                best_support = support
                best = inliers
    if best is None or best_support < weights.sum() * 0.55:
        return None
    design = np.column_stack((np.ones(np.count_nonzero(best)), positions[best]))
    weight = np.sqrt(weights[best])
    intercept, gradient = np.linalg.lstsq(design * weight[:, None], slopes[best] * weight, rcond=None)[0]
    return float(intercept), float(gradient)


def _rectification(cv, rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]] | None:
    height, width = rgb.shape[:2]
    scale = max(width, height)
    preview = rgb
    if scale > 960:
        preview = cv.resize(rgb, (max(1, round(width * 960 / scale)), max(1, round(height * 960 / scale))),
                            interpolation=cv.INTER_AREA)
    ph, pw = preview.shape[:2]
    if min(ph, pw) < 30:
        return None
    gray = cv.cvtColor(preview, cv.COLOR_RGB2GRAY)
    edges = cv.Canny(gray, 20, 55)
    previous_horizontal = previous_vertical = None
    for fraction in (None, 0.10, 0):
        if fraction is None:
            # 连续轮廓可利用外框定向。轮廓不完整时再用内部边缘补估。
            segments = cv.createLineSegmentDetector().detect(gray)[0]
            if segments is None:
                continue
            segments = segments.reshape(-1, 2, 2)
        else:
            ix, iy = round(pw * fraction), round(ph * fraction)
            region = edges[iy:ph - iy, ix:pw - ix]
            segments = cv.HoughLinesP(region, 1, np.pi / 720, threshold=max(18, min(ph, pw) // 8),
                                      minLineLength=max(12, round(min(ph, pw) * 0.24)), maxLineGap=6)
            if segments is None:
                continue
            segments = segments.reshape(-1, 2, 2) + [ix, iy]
        horizontal = _line_family(segments, pw, ph, max(pw, ph))
        vertical = _line_family(segments[..., ::-1], ph, pw, max(pw, ph))
        horizontal = horizontal or previous_horizontal
        vertical = vertical or previous_vertical
        previous_horizontal, previous_vertical = horizontal, vertical
        if horizontal is None or vertical is None:
            continue
        a, b = horizontal
        c, d = vertical
        if abs(a + c) <= 0.12 and max(abs(a), abs(c), abs(b), abs(d)) >= 0.014:
            break
    else:
        return None
    # 整流后同一行的 y' 恒定，所以原图中该线斜率随纵向截距线性变化。
    p, q = np.linalg.solve([[1, a], [c, 1]], [b, d])
    centered = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]])
    transform = np.array([[1, -c, 0], [-a, 1, 0], [p / scale, q / scale, 1]]) @ centered
    corners = np.array([[[0., 0.], [width, 0.], [width, height], [0., height]]])
    mapped = cv.perspectiveTransform(corners, transform)[0]
    start = np.floor(mapped.min(axis=0)).astype(int)
    size = np.ceil(mapped.max(axis=0)).astype(int) - start
    if np.any(size <= 0) or np.prod(size) > 2 * width * height:
        return None
    translate = np.array([[1, 0, -start[0]], [0, 1, -start[1]], [0, 0, 1]])
    return translate @ transform, (int(size[0]), int(size[1]))


def _trim_border(rgb: np.ndarray, lines: np.ndarray, perpendicular: np.ndarray) -> np.ndarray:
    """舍弃落在栅格外、缺乏垂直格线支撑的截图边框条带。"""
    if min(len(lines), len(perpendicular)) < 5:
        return lines
    indices = np.rint(perpendicular[1:-1]).astype(int)
    indices = indices[(indices >= 3) & (indices < rgb.shape[0] - 3)]
    if len(indices) < 3:
        return lines
    support = []
    for start, end in zip(lines, lines[1:]):
        inset = (end - start) * 0.22
        strip = rgb[:, max(0, round(start + inset)):round(end - inset)]
        if strip.shape[1] == 0:
            support.append(0.0)
            continue
        support.append(float(np.median(_cross_line_strength(strip, indices).mean(axis=1))))
    internal = float(np.median(support[1:-1]))
    if internal < 12:
        return lines
    supported = np.flatnonzero(np.asarray(support) >= 0.13 * internal)
    if len(supported) < 2:
        return lines
    return lines[supported[0]:supported[-1] + 2]


def _cross_line_strength(strip: np.ndarray, indices: np.ndarray) -> np.ndarray:
    strength = np.zeros((len(indices), strip.shape[1], 3), dtype=np.int16)
    for offset in (-1, 0, 1):
        indices_at_offset = indices + offset
        center = strip[indices_at_offset].astype(np.int16)
        strength = np.maximum(strength, np.minimum(np.abs(center - strip[indices_at_offset - 2]),
                                                   np.abs(center - strip[indices_at_offset + 2])))
    return strength.mean(axis=2)


def _validate_axis(rgb: np.ndarray, lines: np.ndarray, perpendicular: np.ndarray, axis: str) -> None:
    pitch = float(np.median(np.diff(lines)))
    tolerance = max(1.4, 0.14 * pitch)
    if (not np.isfinite(lines).all() or lines[0] < -tolerance or lines[-1] > rgb.shape[1] - 1 + tolerance
            or np.any(np.abs(np.diff(lines) - pitch) > 0.25 * pitch)):
        raise GridDetectionError(f"{axis}网格边界或格距不一致，请重新拍摄或校正")
    start = max(0, round(perpendicular[0]))
    end = min(len(rgb), round(perpendicular[-1]) + 1)
    # 分带验证格线位置，避免整图投影只拟合出局部网格或把错相位求成平均。
    interior = lines[1:-1]
    bands = np.array_split(rgb[start:end], 3 if end - start >= 36 else 2)
    supported = np.zeros(len(interior), dtype=int)
    for band in bands:
        signal, _ = _line_signals(band, coherent=True)
        peaks = _peaks(signal)
        peaks = peaks[(peaks > lines[0] + tolerance) & (peaks < lines[-1] - tolerance)]
        distances = np.abs(peaks[:, None] - interior)
        matched = distances <= tolerance
        aligned = matched.any(axis=0)
        if np.count_nonzero(aligned) < 0.8 * len(interior):
            raise GridDetectionError(f"{axis}局部格线无法和整体网格对齐，请重新拍摄或校正")
        supported += aligned
        weights = signal[np.rint(peaks).astype(int)]
        if weights[~matched.any(axis=1)].sum() > 0.35 * weights.sum():
            raise GridDetectionError(f"{axis}存在冲突的格线，请重新拍摄或校正")
    if np.any(supported < 2):
        raise GridDetectionError(f"{axis}拟合的格线缺少跨区域证据，请重新拍摄或校正")

    # 外边界之外若仍有多条垂直方向的格线，当前候选可能丢了整行或半格。
    indices = np.rint(perpendicular[1:-1]).astype(int)
    indices = indices[(indices >= 3) & (indices < len(rgb) - 3)]
    if not len(indices):
        return
    indices = indices[np.linspace(0, len(indices) - 1, min(len(indices), 64), dtype=int)]
    inset = max(2, round(0.15 * pitch))
    center = round((lines[0] + lines[1]) / 2)
    ref = np.median(_cross_line_strength(rgb[:, center:center + 1], indices))
    threshold = max(7, 0.32 * ref)
    for start, end in ((lines[0] - pitch, lines[0] - inset), (lines[-1] + inset, lines[-1] + pitch)):
        strip = rgb[:, max(0, round(start)):min(rgb.shape[1], max(0, round(end)))]
        if strip.shape[1] >= 2:
            strength = np.median(_cross_line_strength(strip, indices), axis=0)
            if np.mean(strength >= threshold) >= 0.65:
                raise GridDetectionError(f"{axis}网格疑似裁切或边界漏检，请重新拍摄或校正")


def _grid_candidates(rgb: np.ndarray, prefer_coherent: bool) -> tuple[np.ndarray, np.ndarray]:
    transposed = rgb.transpose(1, 0, 2)
    failures = []
    verified = []
    for coherent in (prefer_coherent, not prefer_coherent):
        try:
            x_lines, y_lines = detect_grid(rgb, coherent=coherent)
            x_lines, y_lines = _trim_border(rgb, x_lines, y_lines), _trim_border(transposed, y_lines, x_lines)
            _validate_axis(rgb, x_lines, y_lines, "横向")
            _validate_axis(transposed, y_lines, x_lines, "纵向")
        except GridDetectionError as exc:
            failures.append(exc)
        else:
            verified.append((x_lines, y_lines))
    if not verified:
        raise failures[0]
    if len(verified) == 2:
        for first, second in zip(*verified):
            if len(first) != len(second) or np.max(np.abs(first - second)) > 0.25 * np.median(np.diff(first)):
                raise GridDetectionError("检测到互相冲突的网格，请重新拍摄或校正")
    return verified[0]


def locate_grid(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回取色图像、列线、行线、原图到取色图像的 3×3 矩阵。"""
    try:
        import cv2
    except ImportError:
        cv2 = None

    rectification = _rectification(cv2, rgb) if cv2 is not None else None
    try:
        if rectification is not None:
            transform, size = rectification
            warped = cv2.warpPerspective(rgb, transform, size, flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=(248, 248, 248))
            x_lines, y_lines = _grid_candidates(warped, prefer_coherent=True)
            return warped, x_lines, y_lines, transform
        x_lines, y_lines = _grid_candidates(rgb, prefer_coherent=False)
        return rgb, x_lines, y_lines, np.eye(3)
    except GridDetectionError:
        if cv2 is not None:
            try:
                prepared = prepare_photo(cv2, rgb, rectification)
            except PhotoClippedError as exc:
                raise GridDetectionError(str(exc)) from exc
            if prepared is not None:
                return prepared
        raise
