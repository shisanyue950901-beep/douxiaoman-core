"""Find a printed grid with its own dark frame inside a light page.

Measure the two lattice periods independently of the page and check that
interior rulings agree with all four sides before accepting a dimension.
"""
import numpy as np

from .grid import GridDetectionError


def _frames(cv, gray):
    h, w = gray.shape
    # Close sampling gaps in the contour only. Score the original rulings.
    mask = cv.morphologyEx((gray < 199).astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    for contour in contours:
        if len(contour) < .9 * (h + w) or cv.contourArea(contour) < .22 * h * w:
            continue
        quad = cv.approxPolyDP(contour, .009 * cv.arcLength(contour, True), True)
        if len(quad) != 4 or not cv.isContourConvex(quad):
            continue
        points = quad[:, 0]
        if np.any(points < 9) or np.any(points > [w-10, h-10]):
            continue
        top = points[np.argsort(points[:, 1])[:2]]
        bottom = points[np.argsort(points[:, 1])[2:]]
        corners = np.vstack((top[top[:, 0].argsort()], bottom[bottom[:, 0].argsort()[::-1]])).astype(float)
        lines = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            length = np.linalg.norm(b-a)
            tangent = (b-a) / length
            normal = np.array([-tangent[1], tangent[0]])
            t = (contour[:, 0] - a) @ tangent
            near = (t > .02*length) & (t < .98*length) & (np.abs((contour[:, 0] - a) @ normal) < 7)
            if near.sum() < .8 * length:
                break
            dx, dy, x, y = cv.fitLine(contour[near], cv.DIST_HUBER, 0, .01, .001).ravel()
            n = np.array([-dy, dx]) * np.sign(tangent @ [dx, dy])
            # The outside must be paper, not another row of cells or the dark screen.
            probe = (a+b)/2 + np.linspace(-.46, .46, 256)[:, None] * length * [dx, dy]
            probe += (([x, y] - probe) @ n)[:, None] * n
            coords = np.rint(probe[:, None] + np.arange(-5, 4)[:, None] * n).astype(int)
            if np.any(coords < 0) or np.any(coords >= [w, h]):
                break
            values = gray[coords[..., 1], coords[..., 0]]
            if np.mean((values[:, :2].mean(axis=1) > 224) & (values[:, 4:].min(axis=1) < 167)) < .79:
                break
            lines.append([*n, -n @ [x, y]])
        if len(lines) == 4:
            vertices = np.cross(np.roll(lines, 1, axis=0), lines)
            if np.min(np.abs(vertices[:, 2])) > .8:
                yield vertices[:, :2] / vertices[:, 2:]


def _rulings(cv, plane):
    # Suppress one-sided color steps and short strokes that stop within a cell.
    p = plane.astype(np.float32)
    ridge = np.zeros_like(p)
    for r in (2, 3):
        d = np.minimum(abs(p[:, r:-r]-p[:, :-2*r]), abs(p[:, r:-r]-p[:, 2*r:]))
        ridge[:, r:-r] = np.maximum(ridge[:, r:-r], d)
    ridge = cv.erode(ridge, np.ones((7, 1), np.uint8))
    bands = np.array([part.mean(axis=0) for part in np.array_split(ridge, 3)])
    return bands


def _period(bands):
    signal = bands.mean(axis=0)
    span = len(signal) - 1
    candidates = []
    # Cap heavy decade lines so a subharmonic cannot win on their contrast alone.
    cap = np.percentile(signal, 97)
    baseline = np.percentile(signal, 65)
    for count in range(8, span // 7 + 1):
        pos = span * np.arange(1, count) / count
        neighborhood = np.rint(pos).astype(int)[:, None] + np.arange(-2, 3)
        peaks = signal[neighborhood].max(axis=1)
        score = (np.minimum(peaks, cap).mean() - baseline) * count**.5
        candidates.append((score, count))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    score, count = candidates[0]
    pitch = span / count
    pos = np.arange(1, count)*pitch
    neighborhood = np.rint(pos).astype(int)[:, None] + np.arange(-2, 3)
    strength = signal[neighborhood]
    offsets = neighborhood[np.arange(count-1), strength.argmax(axis=1)] - pos
    support = bands[:, neighborhood].max(axis=2)
    floor = np.maximum(3, np.median(bands, axis=1)[:, None]*1.8)
    aligned = np.mean(support > floor, axis=1)
    unique = len(candidates) == 1 or score > candidates[1][0] * 1.06
    verified = (unique and score > 4*count**.5 and min(aligned) >= .66
                and np.mean((support > floor).sum(axis=0) >= 2) >= .8
                and np.std(offsets) < .95)
    # Refine the spacing against the interior peaks, avoiding thick major lines.
    centers = (strength * neighborhood).sum(axis=1) / np.maximum(1, strength.sum(axis=1))
    good = (strength.max(axis=1) > 4) & (abs(centers-pos) < 1.8)
    lines = np.linspace(0, span, count+1)
    verified = verified and good.sum() >= .6 * (count - 1)
    if verified:
        slope, intercept = np.polyfit(np.flatnonzero(good)+1, centers[good], 1)
        lines = intercept + slope*np.arange(count+1)
    return lines, verified


def framed_grid(cv, rgb):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    for corners in _frames(cv, gray):
        sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
        h, w = np.rint(sides.reshape(2, 2).mean(axis=0)).astype(int)
        if min(w, h) < 96 or w*h > 1.25*gray.size:
            continue
        target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        transform = cv.getPerspectiveTransform(corners.astype(np.float32), target)
        grid = cv.warpPerspective(gray, transform, (w+1, h+1), flags=cv.INTER_CUBIC)
        axes = [_period(_rulings(cv, plane)) for plane in (grid, grid.T)]
        if not all(axes):
            continue
        (xs, xok), (ys, yok) = axes
        if not xok or not yok or not .82 <= np.diff(xs).mean()/np.diff(ys).mean() <= 1.22:
            raise GridDetectionError("外框与内部格距或分带格线证据冲突，请重新拍摄或校正")
        # Retain the complete footer through the same perspective correction.
        source = np.float32([[[0, 0], [rgb.shape[1]-1, 0], [rgb.shape[1]-1, len(rgb)-1], [0, len(rgb)-1]]])
        bottom = cv.perspectiveTransform(source, transform)[0, :, 1].max()
        extra = min(int(max(0, bottom-h)), h, rgb.shape[0]//2)
        pixels = cv.warpPerspective(rgb, transform, (w+1, h+1+extra), flags=cv.INTER_CUBIC)
        return pixels[:h+1], xs, ys, transform, pixels[h+1:]
    return None
