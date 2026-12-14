"""Aligned print and background evidence for small, regularly labelled cells."""

from dataclasses import dataclass

import numpy as np

from . import legend
from .cell_ocr import CellOCR, _legend_matches
from .print_legend import Footer, _trim, read_footer


@dataclass
class PrintSamples:
    fill: np.ndarray
    strokes: np.ndarray
    contrast: np.ndarray
    blank: np.ndarray
    alignment: np.ndarray


def _normalize(vectors):
    return vectors / np.maximum(1e-6, np.linalg.norm(vectors, axis=-1, keepdims=True))


def _can_sample(xs, ys):
    pitch = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
    return (len(xs)-1)*(len(ys)-1) <= 60000 and len(xs)*16 < 32767 and pitch >= 8


def sample_print(cv, pixels, xs, ys, transform=None):
    def axis(lines):
        steps = np.linspace(.1, .90, 16)
        return (lines[:-1, None] + np.diff(lines)[:, None]*steps).astype(np.float32)

    x, y = axis(xs), axis(ys)
    h, w = len(y), len(x)
    fill = np.empty((h, w, 3), np.float32)
    contrast = np.empty((h, w), np.float32)
    paper = np.empty_like(contrast)
    variation = np.empty_like(contrast)
    strokes = np.empty((h, w, 160), np.float32)
    inverse = np.linalg.inv(transform) if transform is not None else None
    for first in range(0, h, 16):
        rows = slice(first, first+16)
        mx, my = np.meshgrid(x.ravel(), y[rows].ravel())
        if inverse is not None:
            xy = cv.perspectiveTransform(np.stack((mx, my), axis=-1), inverse)
            mx, my = xy[..., 0], xy[..., 1]
        rgb = cv.remap(pixels, mx, my, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        cells = rgb.reshape(-1, 16, w, 16, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
        # Avoid both the ruling and the center text in the upper/lower bands.
        edge = cells[:, :, [1, 2, 3, 12, 13, 14], 2:-2]
        bg = np.median(edge, axis=(2, 3))
        fill[rows] = bg
        dark, paper[rows] = np.percentile(edge.min(axis=-1), (15, 85), axis=(2, 3))
        variation[rows] = paper[rows] - dark
        luma = np.array([.299, .587, .114], np.float32)
        delta = (cells[:, :, 3:13] @ luma) - (bg @ luma)[..., None, None]
        ink = delta.reshape(*delta.shape[:2], -1)
        low, high = np.percentile(delta[..., 2:-2].reshape(*delta.shape[:2], -1), [5, 95], axis=2)
        polarity = np.where(high > -low, 1, -1)
        contrast[rows] = np.maximum(high, -low)
        strokes[rows] = _normalize(np.maximum(0, ink * polarity[..., None] - 5)) * polarity[..., None]
    # A watermark can have stronger contrast than a printed code. Compare its
    # position with this sheet's typical ink, independently of ink polarity.
    ink = abs(strokes)
    ink = _normalize(ink - ink.mean(axis=2, keepdims=True))
    strong = contrast >= 35
    alignment = ink @ _normalize(ink[strong].mean(axis=0)) if strong.any() else np.zeros_like(contrast)
    pale = (paper > 225) | ((fill.min(axis=2) > 135) & (np.ptp(fill, axis=2) < 72))
    blank = pale & ((contrast < 24) | (alignment < .25))
    # Broad strokes crossing the upper and lower margins are common in
    # overprinted captions. Do not discard a flat, saturated bead on this test.
    blank |= (paper > 190) & (variation > 45) & (alignment < .48)
    blank |= (paper > 220) & (contrast < 45) & (alignment < .45)
    return PrintSamples(fill, strokes, contrast, blank, alignment)


def regular_samples(rgb, xs, ys, transform, printed):
    """Only infer empty paper on grids with repeated, aligned OCR evidence."""
    size = (len(xs)-1)*(len(ys)-1)
    if len(printed) < max(6, .08*size) or not _can_sample(xs, ys):
        return None
    import cv2 as cv

    # Sample ink before rectification blur, including on a photographed screen.
    samples = sample_print(cv, rgb, xs, ys, transform)
    read = np.zeros_like(samples.blank)
    read[tuple(zip(*printed))] = True
    aligned = (samples.alignment >= .35) & (samples.contrast >= 24)
    if np.mean(aligned[read]) < .60:
        return None
    # A real label can overlap a watermark. A color vote on its own is not
    # enough to keep an unprinted white cell (including spurious white OCR).
    samples.blank[read & aligned] = False
    flat = samples.contrast < 20
    neutral = (np.ptp(samples.fill, axis=2) < 45) & (samples.fill.min(axis=2) > 100)
    samples.blank |= flat & neutral & ~read
    # Learn tinted paper only from a substantial, unlettered outer margin.
    border = np.zeros_like(read)
    border[[0, -1], :] = border[:, [0, -1]] = True
    margin = border & flat & ~read
    if margin.sum() >= .25*border.sum():
        paper = np.median(samples.fill[margin], axis=0)
        same = np.linalg.norm(samples.fill - paper, axis=2) < 24
        if paper.mean() > 155 and (same & margin).sum() >= .20*border.sum():
            samples.blank |= same & flat & ~read
    return samples


def page_matches(samples, printed, swatches, palette, visual):
    """Keep OCR and visual fallback separate. Never use quantities as quotas."""
    import cv2 as cv

    groups = {}
    for cell, code in printed.items():
        if not samples.blank[cell] and samples.alignment[cell] > .35:
            groups.setdefault(code, []).append(cell)
    # Learn only from the initial direct reads, never from inferred neighbors.
    centers, templates = {}, {}
    for code, cells in groups.items():
        if len(cells) < 4:
            continue
        coords = tuple(zip(*cells))
        mean = samples.strokes[coords].mean(axis=0)
        if np.linalg.norm(mean) >= .65:
            templates[code] = _normalize(mean)
            centers[code] = np.median(samples.fill[coords], axis=0)

    known = {s.code: s.rgb for s in palette.colors}
    listed = {s.code for s in swatches if s.code is not None}
    fills = samples.fill.reshape(-1, 3)
    ink = samples.strokes.reshape(len(fills), -1)
    width = samples.blank.shape[1]
    by_swatch = _legend_matches(fills, swatches, listed, limit=16)
    # A cluster with a large color discrepancy can be a misread digit.
    # Exclude it as a prototype only with a nearby independently read rival.
    for code in list(templates):
        if code not in listed and np.linalg.norm(centers[code] - known[code]) > 65:
            if any(np.linalg.norm(centers[code] - s.rgb) < 20 for s in swatches if s.code):
                del templates[code]
    neighbors = cv.filter2D((~samples.blank).astype(np.uint8), -1, np.ones((3, 3), np.uint8),
                            borderType=cv.BORDER_CONSTANT)
    direct, fallback = {}, {}
    keys = list(templates)
    if keys:
        rgb = np.stack([centers[c] for c in keys])
        glyphs = np.stack(list(templates.values()))
    for start in range(0, len(fills), 512):
        batch = slice(start, start+512)
        if keys:
            similarity = ink[batch] @ glyphs.T
            distance = np.linalg.norm(fills[batch, None] - rgb, axis=2)
            cost = distance + 55 * (1 - similarity)
            best = cost.argmin(axis=1)
            second = np.partition(cost, 1, axis=1)[:, 1] if len(keys) > 1 else np.full(len(cost), np.inf)
        for j, fill in enumerate(fills[batch]):
            index = start + j
            cell = divmod(index, width)
            if samples.blank[cell]:
                continue
            code = printed.get(cell)
            swatch = by_swatch.get(index)
            if keys:
                # An isolated pale caption fragment must also resemble a label.
                # A detached white bead with matching ink remains in the bill.
                near = distance[j] < 20
                weak = neighbors[cell] == 1 and similarity[j].max() < .76
                if neighbors[cell] <= 3 and visual[cell] in listed and near.any() and similarity[j, near].max() < .70:
                    weak = True
                if (weak and min(fill) > 225 and (not code or samples.alignment[cell] < .40)):
                    samples.blank[cell] = True
                    continue
                i = best[j]
                margin = second[j] - cost[j, i]
                close = distance[j, i] <= 35 and similarity[j, i] >= .64 and margin >= 4
                # Large illumination changes on photographed sheets. Require
                # clear separation from other known fills for weaker glyphs.
                distinct = not swatches and margin > 12 and distance[j, i] < 45 and similarity[j, i] > .45
                if not code and (close or distinct) and visual[cell] not in listed:
                    fallback[cell] = keys[i]
            if code:
                # Keep a conflicting word unless the same sheet provides
                # independent evidence against a grossly inconsistent color.
                rival = visual[cell] if visual[cell] in listed else swatch
                if (code not in listed and rival and np.linalg.norm(fill-known[code]) > 65
                        and (rival == swatch or (rival in templates and ink[index] @ templates[rival] > .75))):
                    fallback[cell] = rival
                else:
                    direct[cell] = code
            elif swatch and samples.alignment[cell] > .35 and samples.contrast[cell] > 24:
                if visual[cell] not in listed:
                    fallback[cell] = swatch
    return direct, fallback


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


def _costs(cv, samples, fields, refs, pitch, codes=None):
    fills = samples.fill.reshape(-1, 3)
    features = samples.strokes.reshape(len(fills), -1)
    ink = abs(features)
    templates = np.stack([_template(cv, _trim(field.label), pitch) for field in fields])
    polarity = np.array([f.polarity for f in fields])
    opposite = np.sign(features.sum(axis=1))[:, None] != polarity
    if codes:
        # Compact legends are often rendered with a different revision of
        # the palette. Pick a blend for the whole page, before reading cells.
        measured = np.array([f.rgb for f in fields])
        active = ~samples.blank.ravel()
        alternatives = [measured + weight * (refs - measured) for weight in (.05, .55)]
        def error(rgb):
            return np.linalg.norm(fills[active, None] - rgb, axis=-1).min(axis=1).mean()
        refs = min(alternatives, key=error)
    distances = np.linalg.norm(fills[:, None] - refs, axis=-1)
    score = distances + 24*(1 - ink @ templates.T) + 18*opposite
    nearest = np.argmin(score, axis=1)
    if codes:
        # The width of the ink separates two- and three-character labels
        # even when the printed backgrounds differ by only a few levels.
        columns = ink.reshape(-1, 10, 16).sum(axis=1)
        width = (columns @ (np.arange(16)-7.5)**2) / np.maximum(.01, columns.sum(axis=1))
        lengths = np.array(list(map(len, codes)))
        for length in np.unique(lengths):
            group = active & (lengths[nearest] == length)
            if group.sum() >= 4:
                penalty = np.minimum(25, 3*abs(width - np.median(width[group])))
                score[:, lengths == length] += penalty[:, None]
        nearest = score.argmin(axis=1)
    # A repeated group provides the page's blur, subpixel alignment and ink
    # polarity. Seed it once. Avoid propagating any second-pass decisions.
    centers = refs.copy()
    learned = templates.copy()
    learned_mask = np.zeros(len(templates), dtype=bool)
    for i, prototype in enumerate(templates):
        group = np.flatnonzero((nearest == i) & (distances[:, i] < (49 if codes else 36)) & ~samples.blank.ravel())
        if len(group) < (3 if codes else 4):
            continue
        best = group[np.argsort(score[group, i])[:64]]
        mean = _normalize(np.mean(features[best], axis=0))
        if abs(mean) @ prototype > (.36 if codes else .53):
            learned_mask[i] = True
            learned[i] = mean
            centers[i] = np.median(fills[best], axis=0)
    match = features @ learned.T
    fallback = ~learned_mask
    match[:, fallback] = ink @ templates[fallback].T
    color = np.linalg.norm(fills[:, None] - centers, axis=-1)
    cost = .3*distances + .7*color + 110*(1-match) + 8*opposite
    if codes:
        cost = .22*distances + .78*color + 63*(1-match) + 12*opposite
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

    if not _can_sample(xs, ys):
        return None
    pitch = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
    samples = sample_print(cv, pixels, xs, ys)
    if indexed and np.mean((samples.contrast > 24) & (samples.alignment >= .30)) < .08:
        return None
    if not indexed and np.mean(samples.contrast > 30) < .60:
        return None
    try:
        with legend.open_english_ocr() as ocr:
            footer = read_footer(cv, ocr, strip, palette, compact=indexed)
    except (ImportError, OSError, RuntimeError) as exc:
        if require_ocr:
            raise legend.OCRUnavailableError("图例 OCR 不可用，请检查 tesserocr 和英文模型 eng.traineddata") from exc
        return None
    if not footer or samples.blank.all() or len(footer.labels)*samples.blank.size > 2_000_000:
        return None
    codes = list(footer.labels)
    fields = list(footer.labels.values())
    known = {s.code: s.rgb for s in palette.colors}
    refs = np.array([known[c] for c in codes], dtype=float)
    if not indexed:
        refs = .8*refs + .2*np.array([f.rgb for f in fields])
    cost, match = _costs(cv, samples, fields, refs, pitch, codes if indexed else None)
    first = cost.argmin(axis=1)
    indices = np.arange(first.size)
    fit = cost[indices, first]
    similarity = match[indices, first]
    gap = np.partition(cost, 1, axis=1)[:, 1] - fit
    confident = (similarity > .64) & (fit < 40) & (gap > 5)
    if indexed:
        # Keep isolated lettering in the margins out of the bill. A clearly
        # aligned group might be an unread color, even far from known fills.
        supported = (fit.reshape(samples.blank.shape) < 45) & ~samples.blank
        near = cv.dilate(supported.astype(np.uint8), np.ones((3, 3), np.uint8))
        samples.blank |= (near == 0) & (samples.alignment < .48) & (fit.reshape(near.shape) > 65)
    printed = ~samples.blank
    closed = footer.complete(int(printed.sum()))
    # If the legend is incomplete, avoid snapping a missing color to a
    # known one. Leave ambiguous positions to full-palette background matching.
    accepted = printed.ravel() & (closed | (confident & (fit < (36 if indexed else 22))))
    if not closed:
        # Do not erase an independently strong match to a color that the
        # partial legend may have omitted, even for similar printed glyphs.
        nearest, distance, _ = palette.match(samples.fill)
        outside = ~np.isin(np.array(list(known))[nearest], codes)
        accepted &= ~(outside & (distance < 4)).ravel()
        if indexed:
            # A missing number does not invalidate the printed label. Require
            # tighter evidence if there is also a slot with an unknown code.
            unknown = any(slot.code is None for slot in footer.unread)
            strong = (similarity > .55) & (fit < 38) & (gap > 3)
            if unknown:
                strong &= (fit < 17) & (gap > 12)
            accepted |= printed.ravel() & strong
        confident &= accepted
    readings = {divmod(i, printed.shape[1]): codes[first[i]] for i in np.flatnonzero(accepted).tolist()}
    info = CellOCR("available" if readings else "not_found", int(printed.sum()), len(fields), 0, len(readings))
    uncertain = printed & ~confident.reshape(printed.shape)
    return Reading(samples, footer, closed, readings, info, uncertain)
