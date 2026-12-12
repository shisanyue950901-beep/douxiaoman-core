"""Read printed palette codes from individual cells on a verified grid."""

from collections import defaultdict
from dataclasses import dataclass
import re

import numpy as np
from PIL import Image

from . import legend


@dataclass(frozen=True)
class CellOCR:
    status: str
    candidates: int = 0
    groups: int = 0
    batches: int = 0
    accepted: int = 0
    conflicts: int = 0


_CODE = re.compile(r"[A-Z][0-9]{1,3}")
_PREFIX_ALIASES = str.maketrans("0685", "OGBS")
_DIGIT_ALIASES = str.maketrans("ILOSZBG", "1105286")
_TILE_WIDTH, _TILE_HEIGHT = 113, 58
_BATCH_COLUMNS, _BATCH_ROWS = 8, 12
_BATCH_SIZE = _BATCH_COLUMNS * _BATCH_ROWS
_GLYPH_HEIGHT = 30
_FEATURE_SIZE = (24, 16)


def _normalized_ink(cv, image):
    """Return dark-on-light OCR input as an ink intensity mask, for either ink polarity."""
    if min(image.shape) < 3:
        return None
    histogram = np.bincount(image.ravel(), minlength=256).cumsum()
    low, middle, high = histogram.searchsorted(np.array([0.11, 0.50, 0.89]) * image.size)
    contrast = max(middle - low, high - middle)
    if contrast < 9:
        return None
    sign = 1 if high - middle > middle - low else -1
    delta = np.clip((image.astype(np.int16) - middle) * (sign * 3), 0, 255).astype(np.uint8)
    ink = cv.resize(delta, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
    mask = (ink > max(9, 0.9 * contrast)).astype(np.uint8)
    _, _, stats, _ = cv.connectedComponentsWithStats(mask)
    h, w = ink.shape
    glyphs = [(x, y, x + dx, y + dy) for x, y, dx, dy, area in stats[1:]
              if 0.23 * h <= dy < 0.98 * h and dx >= 2 and area >= 7 and 0.2 * h < y + 0.5 * dy < 0.8 * h]
    if not glyphs:
        return None
    left, top, right, bottom = (min(g[0] for g in glyphs), min(g[1] for g in glyphs),
                                max(g[2] for g in glyphs), max(g[3] for g in glyphs))
    if not 0.55 <= (right - left) / (bottom - top) <= 3.1 or right - left < 0.20 * w:
        return None
    crop = ink[top:bottom, left:right]
    depth = max(4.8 * contrast, 0.7 * crop.max())
    return np.minimum(crop * (255 / depth), 255).astype(np.uint8)


def _ocr_plane(cv, rgb, pixels, x_lines, y_lines, transform):
    """Reproject camera originals for small text before the color-plane blur."""
    if np.shares_memory(rgb, pixels):
        return cv.cvtColor(pixels, cv.COLOR_RGB2GRAY), x_lines, y_lines
    left, top = np.floor([x_lines[0], y_lines[0]])
    width, height = np.ceil([x_lines[-1] - left, y_lines[-1] - top]).astype(int) + 1
    scale = min(2, max(1, (16_000_000 / (width * height)) ** 0.5))
    crop = np.array([[scale, 0, -scale * left], [0, scale, -scale * top], [0, 0, 1]])
    original = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    gray = cv.warpPerspective(original, crop @ transform, (round(scale * width), round(scale * height)),
                              flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return gray, scale * (x_lines - left), scale * (y_lines - top)


def _crop_bounds(lines, inset):
    start, end = lines[:-1], lines[1:]
    pad = inset * (end - start)
    return np.rint(np.column_stack((start + pad, end - pad))).astype(int)


def _background_colors(pixels, x_lines, y_lines):
    # The visual match can sample text in a small cell. Group labels using
    # the background near the four corners instead.
    def corners(lines, length):
        fractions = np.array([0.18, 0.28, 0.72, 0.82])
        return np.rint(lines[:-1, None] + np.diff(lines)[:, None] * fractions).astype(int).clip(0, length - 1)

    ys = corners(y_lines, pixels.shape[0])
    xs = corners(x_lines, pixels.shape[1])
    return np.median(pixels[ys[:, None, :, None], xs[None, :, None, :]], axis=(2, 3))


def _group_cells(cv, gray, x_lines, y_lines, backgrounds, eligible):
    """Group repeated labels only when the shapes, aspect ratios and RGB all agree."""
    xs, ys = _crop_bounds(x_lines, 0.055), _crop_bounds(y_lines, 0.18)
    groups, exemplars = [], []
    limit = int(np.count_nonzero(eligible))
    features = np.empty((limit, np.prod(_FEATURE_SIZE)), dtype=np.float32)
    aspects = np.empty(limit, dtype=np.float32)
    colors = np.empty((limit, 3), dtype=np.float32)
    for row, column in np.argwhere(eligible):
        y0, y1 = ys[row]
        x0, x1 = xs[column]
        ink = _normalized_ink(cv, gray[max(y0, 0):y1, max(x0, 0):x1])
        if ink is None:
            continue
        feature = cv.resize(ink, _FEATURE_SIZE, interpolation=cv.INTER_AREA).ravel().astype(np.float32)
        feature -= feature.mean()
        norm = np.linalg.norm(feature)
        if norm == 0:
            continue
        feature /= norm
        aspect = ink.shape[1] / ink.shape[0]
        color = backgrounds[row, column]
        size = len(groups)
        near = np.flatnonzero((np.abs(aspects[:size] - aspect) < 0.30)
                              & np.all(np.abs(colors[:size] - color) < 23, axis=1))
        if near.size:
            likeness = np.einsum("ij,j->i", features[near], feature)
            best = int(np.argmax(likeness))
            if likeness[best] >= 0.84:
                group = near[best]
                groups[group].append((row, column))
                if len(exemplars[group]) < 12:
                    exemplars[group].append(ink)
                continue
        features[size], aspects[size], colors[size] = feature, aspect, color
        groups.append([(row, column)])
        exemplars.append([ink])

    representatives = []
    for inks in exemplars:
        width = round(_GLYPH_HEIGHT * np.median([ink.shape[1] / ink.shape[0] for ink in inks]))
        aligned = [cv.resize(ink, (width, _GLYPH_HEIGHT), interpolation=cv.INTER_CUBIC) for ink in inks]
        representatives.append(np.median(aligned, axis=0).astype(np.uint8))
    return groups, representatives


def _make_tiles(cv, representatives, *, binary):
    for ink in representatives:
        if binary:
            _, ink = cv.threshold(ink, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
            width = min(_TILE_WIDTH - 20, round(1.10 * ink.shape[1]))
            ink = cv.resize(ink, (width, _GLYPH_HEIGHT), interpolation=cv.INTER_LINEAR)
        yield 255 - ink


def _separate_glyphs(cv, ink):
    """Split a code only where the original strokes show a full-height gap."""
    _, mask = cv.threshold(ink, 0, 1, cv.THRESH_OTSU)
    cuts = np.flatnonzero(np.diff(np.r_[False, mask.sum(axis=0) > 1, False]))
    height, width = ink.shape
    spans = [(left, right) for left, right in zip(cuts[::2], cuts[1::2], strict=True)
             if right - left >= 3 and np.count_nonzero(mask[:, left:right].any(axis=1)) >= 0.55 * height]
    if not 2 <= len(spans) <= 4 or spans[0][0] > 4 or spans[-1][1] < width - 4:
        return []
    if any(not 0.10 <= (right - left) / height <= 1 for left, right in spans):
        return []
    return [255 - ink[:, left:right] for left, right in spans]


def _read_batch(ocr, tiles):
    from tesserocr import RIL, iterate_level

    cols = min(_BATCH_COLUMNS, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    board = np.full((rows * _TILE_HEIGHT, cols * _TILE_WIDTH), 255, np.uint8)
    spans = []
    for slot, tile in enumerate(tiles):
        y, x = divmod(slot, cols)
        height, width = tile.shape
        left = x * _TILE_WIDTH + (_TILE_WIDTH - width) // 2
        top = y * _TILE_HEIGHT + (_TILE_HEIGHT - height) // 2
        board[top:top + height, left:left + width] = tile
        spans.append((left, left + width))
    ocr.SetImage(Image.fromarray(board))
    if not ocr.Recognize():
        raise RuntimeError("Tesseract could not recognize the cell montage")
    iterator = ocr.GetIterator()
    words = defaultdict(list)
    if iterator is None:
        return words
    for word in iterate_level(iterator, RIL.WORD):
        bounds = word.BoundingBox(RIL.WORD)
        if bounds is None:
            continue
        x0, y0, x1, y1 = bounds
        row, column = y0 // _TILE_HEIGHT, x0 // _TILE_WIDTH
        slot = row * cols + column
        if slot >= len(tiles) or x1 > (column + 1) * _TILE_WIDTH or y1 > (row + 1) * _TILE_HEIGHT:
            continue
        value = word.GetUTF8Text(RIL.WORD)
        if value:
            words[slot].append((x0, x1, value.strip(), word.Confidence(RIL.WORD)))
    readings = {}
    for slot, group in words.items():
        group.sort()
        left, right = spans[slot]
        width = right - left
        # Reject clipped words, including a missed first or last digit.
        if group[0][0] > left + 0.14 * width or group[-1][1] < right - 0.14 * width:
            continue
        readings[slot] = ("".join(item[2] for item in group), min(item[3] for item in group))
    return readings


def _read_tiles(ocr, tiles):
    for start in range(0, len(tiles), _BATCH_SIZE):
        for index, word in _read_batch(ocr, tiles[start:start + _BATCH_SIZE]).items():
            yield start + index, word


def _batch_count(tiles):
    return (len(tiles) + _BATCH_SIZE - 1) // _BATCH_SIZE


def _normalize_reading(text, score, codes):
    if text in codes:
        return text, score, True
    if not 2 <= len(text) <= 4:
        return None
    normalized = text[0].translate(_PREFIX_ALIASES) + text[1:].translate(_DIGIT_ALIASES)
    if normalized in codes:
        edits = sum(one != other for one, other in zip(text, normalized))
        return normalized, score - 10 * edits, False
    return None


def _trusted_reading(readings, codes):
    votes = defaultdict(list)
    for text, score in readings:
        match = _normalize_reading(text, score, codes)
        if match:
            code, score, exact = match
            votes[code].append((score, exact))
    exact_codes = [code for code, evidence in votes.items() if any(exact for _, exact in evidence)]
    if not exact_codes:
        return None
    code = max(exact_codes, key=lambda value: max(votes[value]))
    evidence = votes[code]
    score, _ = max(evidence)
    for other, scores in votes.items():
        if other != code and any(value >= 48 and (exact or score - value < 16) for value, exact in scores):
            return None
    corroborated = score >= 58 and sum(value >= 25 for value, _ in evidence) >= 2
    if corroborated or any(value >= 86 and exact for value, exact in evidence):
        return codes[code]
    return None


def _read_separate_glyphs(cv, ocr, groups, representatives, votes, codes):
    from tesserocr import PSM

    letters, digits, splits = [], [], []
    for index, (group, ink) in enumerate(zip(groups, representatives, strict=True)):
        if len(group) < 3 or _trusted_reading(votes[index], codes) is not None:
            continue
        glyphs = _separate_glyphs(cv, ink)
        if glyphs:
            splits.append((index, len(digits), len(glyphs) - 1))
            letters.append(glyphs[0])
            digits.extend(glyphs[1:])
    if not splits:
        return 0
    ocr.SetPageSegMode(PSM.SINGLE_BLOCK)
    ocr.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ ")
    prefixes = dict(_read_tiles(ocr, letters))
    ocr.SetVariable("tessedit_char_whitelist", "0123456789 ")
    numerals = dict(_read_tiles(ocr, digits))
    for slot, (index, start, count) in enumerate(splits):
        if slot not in prefixes or any(digit not in numerals for digit in range(start, start + count)):
            continue
        glyphs = [prefixes[slot], *(numerals[digit] for digit in range(start, start + count))]
        if any(len(character) != 1 for character, _ in glyphs):
            continue
        code = "".join(character for character, _ in glyphs)
        if code in codes:
            votes[index].append((code, min(score for _, score in glyphs)))
    return _batch_count(letters) + _batch_count(digits)


def read_cell_codes(rgb, pixels, x_lines, y_lines, transform, eligible, palette_codes, *, require_ocr=False):
    """Return trusted grid readings keyed by zero-based (row, column), plus OCR status."""
    codes = defaultdict(list)
    for code in palette_codes:
        key = code.upper()
        if _CODE.fullmatch(key):
            codes[key].append(code)
    lookup = {key: values[0] for key, values in codes.items() if len(values) == 1}
    if not lookup or not eligible.any():
        return {}, CellOCR("not_found")

    candidates = groups = batches = 0
    try:
        import cv2 as cv

        backgrounds = _background_colors(pixels, x_lines, y_lines)
        try:
            gray, x_lines, y_lines = _ocr_plane(cv, rgb, pixels, x_lines, y_lines, transform)
            grouped_cells, representatives = _group_cells(cv, gray, x_lines, y_lines, backgrounds, eligible)
        except cv.error as exc:
            raise RuntimeError("格内色号 OCR 图像预处理失败") from exc
        groups = len(grouped_cells)
        candidates = sum(map(len, grouped_cells))
        if not groups:
            return {}, CellOCR("not_found")
        from tesserocr import PSM

        votes = defaultdict(list)
        with legend.open_english_ocr() as ocr:
            ocr.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")
            for binary, mode in ((False, PSM.SPARSE_TEXT), (True, PSM.SINGLE_BLOCK)):
                ocr.SetPageSegMode(mode)
                # A singleton gets a second pass when the first spelling is plausible.
                # Repeated shapes also get a second pass to recover small, blurred text.
                indices = [index for index, group in enumerate(grouped_cells)
                           if not binary or len(group) > 1
                           or any(score >= 40 and _normalize_reading(text, score, lookup)
                                  for text, score in votes[index])]
                tiles = list(_make_tiles(cv, [representatives[index] for index in indices], binary=binary))
                for index, reading in _read_tiles(ocr, tiles):
                    votes[indices[index]].append(reading)
                batches += _batch_count(tiles)
            batches += _read_separate_glyphs(cv, ocr, grouped_cells, representatives, votes, lookup)
    except (ImportError, OSError, RuntimeError) as exc:
        if require_ocr:
            raise legend.OCRUnavailableError(
                "格内色号 OCR 不可用，请检查 tesserocr 和英文模型 eng.traineddata"
            ) from exc
        return {}, CellOCR("unavailable", candidates, groups, batches)

    trusted = {}
    for index, readings in votes.items():
        code = _trusted_reading(readings, lookup)
        if code is not None:
            trusted.update(dict.fromkeys(grouped_cells[index], code))
    return trusted, CellOCR("available" if trusted else "not_found", candidates, groups, batches, len(trusted))
