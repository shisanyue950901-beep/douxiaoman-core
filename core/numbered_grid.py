"""Distinguish printed coordinate scales from actual bead cells."""
import numpy as np

from .framed_grid import _rulings
from .grid import GridDetectionError
from .print_legend import _similarity, _trim, _vector


def _numbered(cv, gray, along, across, horizontal):
    def interior(lines, index):
        start, end = lines[index:index + 2]
        inset = (end - start) * .11
        return slice(max(0, round(start + inset)), round(end - inset) + 1)

    # A narrow row of similar fills is insufficient. Require consecutive
    # numbers beating other digits, in the same order on BOTH sides.
    limit = min(26, len(along) - 2)
    hits = []
    for edge in (0, len(across) - 2):
        side = interior(across, edge)
        count = 0
        for i in range(1, limit):
            region = interior(along, i)
            patch = gray[side, region] if horizontal else gray[region, side]
            if not patch.size:
                continue
            ink = (np.median(patch) - patch.astype(np.float32)).clip(0)
            if ink.max() < 35:
                continue
            ink = _trim(ink / ink.max())
            if min(ink.shape) < 2:
                continue
            vector, ratio = _vector(cv, ink)
            score = _similarity(str(i), vector, ratio)
            if score < .65:
                continue
            alternatives = [1 + (i+j-1) % 9 if i < 10 else i+j for j in range(1, 7)]
            if score > max(_similarity(str(k), vector, ratio) for k in alternatives):
                count += 1
        hits.append(count / (limit - 1))
    return min(hits) >= .24 and np.mean(hits) >= .40


def strip_scales(pixels, xs, ys):
    if min(len(xs), len(ys)) < 16 or min(np.diff(xs).mean(), np.diff(ys).mean()) < 12:
        return xs, ys
    try:
        import cv2 as cv
    except ImportError:
        return xs, ys
    gray = cv.cvtColor(pixels, cv.COLOR_RGB2GRAY)
    horizontal = _numbered(cv, gray, xs, ys, True)
    vertical = _numbered(cv, gray, ys, xs, False)
    if horizontal != vertical:
        raise GridDetectionError("两轴刻度带证据冲突，请校正图纸四边")
    return (xs[1:-1], ys[1:-1]) if horizontal else (xs, ys)


def _bands(mask):
    indexes = np.flatnonzero(mask.mean(axis=1) > .67)
    return [(group[0], group[-1]) for group in np.split(indexes, np.flatnonzero(np.diff(indexes) > 3)+1)
            if len(group) >= 8]


def _inside_lines(cv, plane, expected_pitch):
    # Check the period inside the strips independently of the strip width.
    signal = _rulings(cv, plane).mean(axis=0)
    length = len(signal) - 1
    floor = max(4, np.median(signal) * 2)
    fits = []
    for n in range(max(12, round(length / (1.25*expected_pitch))), round(length / (.8*expected_pitch))+1):
        pos = np.linspace(0, length, n+1)
        near = np.rint(pos[1:-1]).astype(int)[:, None] + np.arange(-2, 3)
        peaks = signal[near].max(axis=1)
        if np.mean(peaks > floor) >= .90 and np.median(peaks) > 2*floor:
            fits.append(pos)
    return fits[0] if len(fits) == 1 else None


def gray_scales(cv, rgb):
    """Recover borderless charts enclosed by four matching gray index bands."""
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    pale = (gray > 185) & (gray < 236)
    rows = _bands(pale)
    if len(rows) != 2:
        return None
    (upper, top), (bottom, lower) = rows
    if bottom - top < .30*len(gray):
        return None
    cols = _bands(pale[top+1:bottom].T)
    if len(cols) != 2:
        return None
    (outer, left), (right, end) = cols
    widths = [top+1-upper, lower+1-bottom, left+1-outer, end+1-right]
    if min(widths) < 10 or max(widths) > 1.35*min(widths) or right-left < .6*gray.shape[1]:
        return None
    grid = gray[top+1:bottom, left+1:right]
    pitch = np.mean(widths)
    if min(grid.shape) < 12 * pitch:
        return None
    x, y = (_inside_lines(cv, plane, pitch) for plane in (grid, grid.T))
    if x is None or y is None or abs(np.diff(x).mean()/np.diff(y).mean()-1) > .05:
        raise GridDetectionError("灰色刻度带内格距不一致，请校正图纸四边")
    transform = np.array([[1., 0, -left-1], [0, 1, -top-1], [0, 0, 1]])
    return rgb[top+1:bottom, left+1:right], x, y, transform, rgb[lower+1:]
