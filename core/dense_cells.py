"""Aligned print and background evidence for small, regularly labelled cells."""

from dataclasses import dataclass

import numpy as np

from . import legend
from .cell_ocr import CellOCR
from .print_legend import Footer, _trim, read_footer


@dataclass
class PrintSamples:
    fill: np.ndarray
    strokes: np.ndarray
    contrast: np.ndarray
    blank: np.ndarray


def _normalize(vectors):
    return vectors / np.maximum(1e-6, np.linalg.norm(vectors, axis=-1, keepdims=True))


def sample_print(cv, pixels, xs, ys):
    def axis(lines):
        steps = np.linspace(.1, .90, 16)
        return (lines[:-1, None] + np.diff(lines)[:, None]*steps).astype(np.float32)

    x, y = axis(xs), axis(ys)
    h, w = len(y), len(x)
    fill = np.empty((h, w, 3), np.float32)
    contrast = np.empty((h, w), np.float32)
    strokes = np.empty((h, w, 160), np.float32)
    for first in range(0, h, 16):
        rows = slice(first, first+16)
        mx, my = np.meshgrid(x.ravel(), y[rows].ravel())
        rgb = cv.remap(pixels, mx, my, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        cells = rgb.reshape(-1, 16, w, 16, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
        # Avoid both the ruling and the center text in the upper/lower bands.
        edge = cells[:, :, [1, 2, 3, 12, 13, 14], 2:-2]
        bg = np.median(edge, axis=(2, 3))
        fill[rows] = bg
        luma = np.array([.299, .587, .114], np.float32)
        delta = (cells[:, :, 3:13] @ luma) - (bg @ luma)[..., None, None]
        ink = delta.reshape(*delta.shape[:2], -1)
        low, high = np.percentile(delta[..., 2:-2].reshape(*delta.shape[:2], -1), [5, 95], axis=2)
        polarity = np.where(high > -low, 1, -1)
        contrast[rows] = np.maximum(high, -low)
        strokes[rows] = _normalize(np.maximum(0, ink * polarity[..., None] - 5)) * polarity[..., None]
    blank = (fill.min(axis=2) > 220) & (contrast < .225 * fill.mean(axis=2))
    return PrintSamples(fill, strokes, contrast, blank)


def _template(cv, text, pitch):
    # Use the actual legend typeface. Preserve the ink aspect and approximate
    # relative cap height, then low-pass to the sampling resolution of the grid.
    h, w = text.shape
    scale = min(16/w, 6.2/h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    stamp = np.zeros((10, 16), np.float32)
    left, top = (16-sw)//2, (10-sh)//2
    stamp[top:top+sh, left:left+sw] = cv.resize(text, (sw, sh), interpolation=cv.INTER_AREA)
    return _normalize(cv.GaussianBlur(stamp, (5, 5), max(.6, 14/pitch)).ravel())


def _costs(cv, samples, fields, refs, pitch):
    fills = samples.fill.reshape(-1, 3)
    features = samples.strokes.reshape(len(fills), -1)
    ink = abs(features)
    templates = np.stack([_template(cv, _trim(field.label), pitch) for field in fields])
    polarity = np.array([f.polarity for f in fields])
    opposite = np.sign(features.sum(axis=1))[:, None] != polarity
    distances = np.linalg.norm(fills[:, None] - refs, axis=-1)
    score = distances + 24*(1 - ink @ templates.T) + 18*opposite
    nearest = np.argmin(score, axis=1)
    # A repeated group provides the page's blur, subpixel alignment and ink
    # polarity. Seed it once. Avoid propagating any second-pass decisions.
    centers = refs.copy()
    learned = templates.copy()
    learned_mask = np.zeros(len(templates), dtype=bool)
    for i, prototype in enumerate(templates):
        group = np.flatnonzero((nearest == i) & (distances[:, i] < 36) & ~samples.blank.ravel())
        if len(group) < 4:
            continue
        best = group[np.argsort(score[group, i])[:64]]
        mean = _normalize(np.mean(features[best], axis=0))
        if abs(mean) @ prototype > .53:
            learned_mask[i] = True
            learned[i] = mean
            centers[i] = np.median(fills[best], axis=0)
    match = features @ learned.T
    fallback = ~learned_mask
    match[:, fallback] = ink @ templates[fallback].T
    color = np.linalg.norm(fills[:, None] - centers, axis=-1)
    cost = .3*distances + .7*color + 110*(1-match) + 8*opposite
    return cost, match


@dataclass
class Reading:
    samples: PrintSamples
    footer: Footer
    closed: bool
    printed: dict[tuple[int, int], str]
    info: CellOCR
    uncertain: np.ndarray


def read_printed(pixels, xs, ys, strip, palette, require_ocr, indexed=False):
    """Use a repeated printed codebook only on predominantly labelled charts."""
    import cv2 as cv

    pitch = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
    if (len(xs)-1)*(len(ys)-1) > 60000 or len(xs)*16 >= 32767 or pitch < 8:
        return None
    samples = sample_print(cv, pixels, xs, ys)
    if not indexed and np.mean(samples.contrast > 30) < .60:
        return None
    try:
        with legend.open_english_ocr() as ocr:
            footer = read_footer(cv, ocr, strip, palette, compact=indexed)
    except (ImportError, OSError, RuntimeError) as exc:
        if require_ocr:
            raise legend.OCRUnavailableError("图例 OCR 不可用，请检查 tesserocr 和英文模型 eng.traineddata") from exc
        return None
    if not footer or len(footer.labels)*samples.blank.size > 2_000_000:
        return None
    codes = list(footer.labels)
    fields = list(footer.labels.values())
    known = {s.code: s.rgb for s in palette.colors}
    refs = .8*np.array([known[c] for c in codes]) + .2*np.array([f.rgb for f in fields])
    printed = ~samples.blank
    closed = footer.complete(int(printed.sum()))
    cost, match = _costs(cv, samples, fields, refs, pitch)
    first = cost.argmin(axis=1)
    indices = np.arange(first.size)
    fit = cost[indices, first]
    similarity = match[indices, first]
    gap = np.partition(cost, 1, axis=1)[:, 1] - fit
    confident = (similarity > .64) & (fit < 40) & (gap > 5)
    # If the legend is incomplete, avoid snapping a missing color to a
    # known one. Leave ambiguous positions to full-palette background matching.
    accepted = printed.ravel() & (closed | (confident & (fit < 22)))
    if not closed:
        # Do not erase an independently strong match to a color that the
        # partial legend may have omitted, even for similar printed glyphs.
        nearest, distance, _ = palette.match(samples.fill)
        outside = ~np.isin(np.array(list(known))[nearest], codes)
        accepted &= ~(outside & (distance < 4)).ravel()
        confident &= accepted
    readings = {divmod(i, printed.shape[1]): codes[first[i]] for i in np.flatnonzero(accepted).tolist()}
    info = CellOCR("available" if readings else "not_found", int(printed.sum()), len(fields), 0, len(readings))
    uncertain = printed & ~confident.reshape(printed.shape)
    return Reading(samples, footer, closed, readings, info, uncertain)
