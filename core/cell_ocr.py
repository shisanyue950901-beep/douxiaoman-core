"""Read printed palette codes from individual cells on a verified grid."""

from collections import Counter, defaultdict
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


@dataclass
class _Label:
    cells: list[int]
    patch: np.ndarray
    ink: np.ndarray
    swatch: str | None
    visual: str | None = None


_CODE = re.compile(r"[A-Z][0-9]{1,3}")
_PREFIX_ALIASES = str.maketrans("0685", "OGBS")
_DIGIT_ALIASES = str.maketrans("ILOSZBG", "1105286")
_TILE_WIDTH, _TILE_HEIGHT = 103, 50
_BATCH_COLUMNS, _BATCH_ROWS = 12, 12
_BATCH_SIZE = _BATCH_COLUMNS * _BATCH_ROWS
_PATCH_WIDTH, _PATCH_HEIGHT = 40, 32
_PATCH_BATCH = 512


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


def _background_colors(pixels, x_lines, y_lines):
    # The visual match can sample text in a small cell. Group labels using
    # the background near the four corners instead.
    def corners(lines, length):
        fractions = np.array([0.18, 0.28, 0.72, 0.82])
        return np.rint(lines[:-1, None] + np.diff(lines)[:, None] * fractions).astype(int).clip(0, length - 1)

    ys = corners(y_lines, pixels.shape[0])
    xs = corners(x_lines, pixels.shape[1])
    return np.median(pixels[ys[:, None, :, None], xs[None, :, None, :]], axis=(2, 3))


def _cell_patches(cv, gray, x_lines, y_lines, positions):
    """Sample the same subpixel coordinates inside each cell before aligning its text."""
    def axis(lines, count, margin):
        steps = np.linspace(margin, 1 - margin, count, dtype=np.float32)
        return (lines[:-1, None] + steps * np.diff(lines)[:, None]).astype(np.float32)

    x = axis(x_lines, _PATCH_WIDTH, 0.04)
    y = axis(y_lines, _PATCH_HEIGHT, 0.12)
    rows, columns = np.divmod(positions, len(x))
    shape = (len(positions), _PATCH_HEIGHT, _PATCH_WIDTH)
    x_map = np.broadcast_to(x[columns, None, :], shape).reshape(-1, _PATCH_WIDTH)
    y_map = np.broadcast_to(y[rows, :, None], shape).reshape(-1, _PATCH_WIDTH)
    return cv.remap(gray, x_map, y_map, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE).reshape(shape)


def _cell_features(cv, gray, x_lines, y_lines, eligible):
    features = np.zeros((eligible.size, 128), np.float32)
    contrast = np.zeros(eligible.size, np.float32)
    positions = np.flatnonzero(eligible)
    for start in range(0, len(positions), _PATCH_BATCH):
        batch = positions[start:start + _PATCH_BATCH]
        patches = _cell_patches(cv, gray, x_lines, y_lines, batch)
        border = np.concatenate((patches[:, 3:9, 5:35], patches[:, 23:29, 5:35]), axis=1)
        background = np.median(border, axis=(1, 2)).astype(np.float32)
        delta = patches[:, 8:24, 4:36] - background[:, None, None]
        low, high = np.percentile(delta, (8, 92), axis=(1, 2))
        contrast[batch] = np.maximum(-low, high)
        polarity = np.where(high > -low, np.float32(1), np.float32(-1))
        ink = np.maximum(0, delta * polarity[:, None, None])
        small = ink.reshape(-1, 8, 2, 16, 2).mean(axis=(2, 4)).reshape(-1, 128)
        small -= small.mean(axis=1, keepdims=True)
        features[batch] = small / np.maximum(1, np.linalg.norm(small, axis=1, keepdims=True))
    return features, contrast


def _same_color_components(colors, features, eligible, color_limit, shape_limit):
    """Join four-neighbors only with evidence for both the same fill and the same label."""
    grid = np.arange(eligible.size).reshape(eligible.shape)
    parent = list(range(eligible.size))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        near = np.max(np.abs(colors[first] - colors[second]), axis=-1) <= color_limit
        alike = np.einsum("ijk,ijk->ij", features[first], features[second]) >= shape_limit
        linked = eligible[first] & eligible[second] & near & alike
        for left, right in zip(grid[first][linked].tolist(), grid[second][linked].tolist()):
            parent[root(left)] = root(right)
    groups = defaultdict(list)
    for index in grid[eligible].tolist():
        groups[root(index)].append(index)
    return groups.values()


def _group_cells(cv, gray, x_lines, y_lines, backgrounds, eligible, screenshot):
    features, contrast = _cell_features(cv, gray, x_lines, y_lines, eligible)
    active = (contrast >= 4).reshape(eligible.shape) & eligible
    components = _same_color_components(backgrounds, features.reshape(*eligible.shape, -1), active,
                                        4.5 if screenshot else 9, 0.55 if screenshot else 0.65)
    colors = backgrounds.reshape(-1, 3)
    ordered = sorted(components, key=len, reverse=True)
    prototypes = np.empty((len(ordered), features.shape[1]), dtype=np.float32)
    fills = np.empty((len(ordered), 3), dtype=np.float32)
    color_limit, shape_limit = (8, 0.77) if screenshot else (14, 0.81)
    groups = []
    for component in ordered:
        if len(component) == 1:
            feature, color = features[component[0]], colors[component[0]]
        else:
            feature = features[component].mean(axis=0)
            feature /= max(np.linalg.norm(feature), 0.001)
            color = np.median(colors[component], axis=0)
        size = len(groups)
        near = np.flatnonzero(np.max(np.abs(fills[:size] - color), axis=1) < color_limit)
        if near.size:
            resemblance = prototypes[near] @ feature
            best = np.argmax(resemblance)
            if resemblance[best] >= shape_limit:
                groups[near[best]].extend(component)
                continue
        groups.append(component)
        prototypes[size], fills[size] = feature, color
    return groups, features, contrast


def _representative(cv, gray, x_lines, y_lines, cells, features):
    glyphs = features[cells]
    center = glyphs.mean(axis=0)
    chosen = np.argsort(-(glyphs @ center), kind="stable")[:17]
    patches = _cell_patches(cv, gray, x_lines, y_lines, np.asarray(cells)[chosen])
    # Repeated labels at different pixel phases give a cleaner high-resolution estimate.
    return np.median(patches, axis=0).astype(np.float32)


def _enhanced_ink(cv, patch, *, height=28, binary=False):
    patch = patch[6:26, 2:38]
    background = np.median(np.concatenate((patch[:3].ravel(), patch[-3:].ravel())))
    delta = patch - background
    low, high = np.percentile(delta, (8, 92))
    contrast = max(-low, high)
    if contrast < 4:
        return None
    ink = np.maximum(0, delta if high > -low else -delta)
    ink = np.minimum(255, ink * min(7, 170 / contrast)).astype(np.uint8)
    _, mask = cv.threshold(ink, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    _, _, stats, _ = cv.connectedComponentsWithStats(mask)
    crop_height = ink.shape[0]
    glyphs = [(x, y, x + w, y + h) for x, y, w, h, area in stats[1:]
              if 0.30 * crop_height <= h <= 0.95 * crop_height and area >= 7
              and 0.20 * crop_height < y + 0.5 * h < 0.80 * crop_height]
    if not glyphs:
        return None
    left, top = np.min(glyphs, axis=0)[:2]
    right, bottom = np.max(glyphs, axis=0)[2:]
    if right - left < max(6, 0.50 * (bottom - top)):
        return None
    ink = ink[top:bottom, left:right]
    width = min(_TILE_WIDTH - 20, round(height * ink.shape[1] / ink.shape[0] * (1.13 if binary else 1)))
    ink = cv.resize(ink, (width, height), interpolation=cv.INTER_CUBIC)
    if binary:
        return cv.threshold(ink, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)[1]
    return cv.addWeighted(ink, 1.65, cv.GaussianBlur(ink, (0, 0), 1.0), -0.65, 0)


def _legend_matches(backgrounds, swatches, known_codes, *, limit=12, margin=6):
    """Match to a unique nearby printed fill, including unknown swatches as competitors."""
    if len(swatches) < 2:
        return {}
    frequency = Counter(swatch.code for swatch in swatches)
    fills = np.asarray([swatch.rgb for swatch in swatches])
    matches = {}
    for start in range(0, len(backgrounds), 512):
        batch = backgrounds[start:start + 512]
        distances = np.linalg.norm(batch[:, None, :] - fills, axis=2)
        closest = np.argsort(distances, axis=1, kind="stable")[:, :2]
        first, second = np.take_along_axis(distances, closest, axis=1).T
        for index in np.flatnonzero((first <= limit) & (second >= first + margin) & (first <= 0.60 * second)):
            code = swatches[closest[index, 0]].code
            if code in known_codes and frequency[code] == 1:
                matches[start + index] = code
    return matches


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


def _read_batch(ocr, tiles, *, glyphs=False):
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
            value = value.strip()
            level = RIL.SYMBOL if glyphs and len(value) == 1 else RIL.WORD
            words[slot].append((x0, x1, value, word.Confidence(level)))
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


def _read_tiles(ocr, tiles, *, glyphs=False):
    for start in range(0, len(tiles), _BATCH_SIZE):
        for index, word in _read_batch(ocr, tiles[start:start + _BATCH_SIZE], glyphs=glyphs).items():
            yield start + index, word


def _batch_count(tiles):
    return (len(tiles) + _BATCH_SIZE - 1) // _BATCH_SIZE


def _normalize_reading(text, score, codes, context=frozenset()):
    if text in codes:
        return text, score, True
    if not 2 <= len(text) <= 4:
        return None
    digits = text[1:].translate(_DIGIT_ALIASES)
    prefixes = {"6": "GB", "0": "OG", "O": "OG", "4": "A"}.get(text[0], "")
    contextual = [prefix + digits for prefix in prefixes if prefix + digits in context]
    normalized = contextual[0] if len(contextual) == 1 else text[0].translate(_PREFIX_ALIASES) + digits
    if normalized in codes:
        edits = sum(one != other for one, other in zip(text, normalized))
        return normalized, score - 10 * edits, False
    return None


def _trusted_reading(readings, codes, context=frozenset()):
    votes = defaultdict(list)
    for text, score in readings:
        match = _normalize_reading(text, score, codes, context)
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


def _reading_context(readings, codes, label):
    context = {code.upper() for code in (label.swatch, label.visual) if code is not None}
    context.update(text for text, _ in readings if text in codes)
    return context


def _component_reading(readings, codes, label, legend_counts, *, allow_swatch=False):
    context = _reading_context(readings, codes, label)
    trusted = _trusted_reading(readings, codes, context)
    size = len(label.cells)
    if trusted is not None or size < 3:
        return trusted
    evidence = defaultdict(list)
    for text, score in readings:
        match = _normalize_reading(text, score, codes, context)
        if match is not None:
            code, confidence, exact = match
            evidence[code].append((confidence, exact))
    preferred_key = label.swatch.upper() if label.swatch is not None else None
    count = legend_counts.get(label.swatch, 0)
    if preferred_key in evidence or (allow_swatch and 6 <= size <= count):
        # A separately read, well-separated swatch can corroborate a weak label.
        if all(max(scores)[0] < 58 for code, scores in evidence.items() if code != preferred_key):
            return label.swatch
    visual_key = label.visual.upper() if label.visual is not None else None
    visual_scores = evidence.get(visual_key, ())
    if visual_scores and (max(visual_scores)[0] >= 64
                          or sum(exact for _, exact in visual_scores) >= 2):
        if all(max(scores)[0] < 58 for code, scores in evidence.items() if code != visual_key):
            return label.visual
    if not evidence:
        return None
    ranked = sorted(evidence, key=lambda code: (max(evidence[code]), codes[code] in legend_counts), reverse=True)
    first = ranked[0]
    scores = evidence[first]
    confidence, _ = max(scores)
    runner_up = max((max(evidence[code])[0] for code in ranked[1:]), default=-1)
    repeated = len(scores) >= 2 and (any(exact for _, exact in scores) or min(scores)[0] >= 62)
    if (repeated and confidence >= 62 and confidence - runner_up >= 16
            and (runner_up < 48 or codes[first] in legend_counts)):
        return codes[first]
    return None


def _read_separate_glyphs(cv, ocr, labels, codes, resolved):
    from tesserocr import PSM

    letters, digits, splits = [], [], []
    for index, label in enumerate(labels):
        if len(label.cells) < 3 or index in resolved:
            continue
        glyphs = _separate_glyphs(cv, label.ink)
        if glyphs:
            splits.append((index, len(digits), len(glyphs) - 1))
            letters.append(glyphs[0])
            digits.extend(glyphs[1:])
    if not splits:
        return {}, 0
    ocr.SetPageSegMode(PSM.SINGLE_BLOCK)
    ocr.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ ")
    prefixes = dict(_read_tiles(ocr, letters, glyphs=True))
    ocr.SetVariable("tessedit_char_whitelist", "0123456789 ")
    numerals = dict(_read_tiles(ocr, digits, glyphs=True))
    results = {}
    for slot, (index, start, count) in enumerate(splits):
        if slot not in prefixes or any(digit not in numerals for digit in range(start, start + count)):
            continue
        glyphs = [prefixes[slot], *(numerals[digit] for digit in range(start, start + count))]
        if any(len(character) != 1 for character, _ in glyphs):
            continue
        code = "".join(character for character, _ in glyphs)
        if code in codes:
            results[index] = (code, min(score for _, score in glyphs))
    return results, _batch_count(letters) + _batch_count(digits)


def _retry_small_labels(cv, ocr, labels, votes, resolved):
    from tesserocr import PSM

    # Give common weak labels one larger pass. Keep retries bounded when the grid is poor.
    pending = sorted((index for index, label in enumerate(labels) if index not in resolved and len(label.cells) >= 6),
                     key=lambda index: -len(labels[index].cells))[:32]
    tiles, indices = [], []
    for index in pending:
        ink = _enhanced_ink(cv, labels[index].patch, height=36)
        if ink is not None:
            tiles.append(255 - ink)
            indices.append(index)
    ocr.SetPageSegMode(PSM.SPARSE_TEXT)
    for index, reading in _read_tiles(ocr, tiles):
        votes[indices[index]].append(reading)
    return _batch_count(tiles)


def _read_labels(cv, gray, x_lines, y_lines, backgrounds, eligible, screenshot, lookup, swatches, palette,
                 verified_counts=None, extra=None):
    components, features, contrast = _group_cells(cv, gray, x_lines, y_lines, backgrounds, eligible, screenshot)
    flat_backgrounds = backgrounds.reshape(-1, 3)
    fills = _legend_matches(flat_backgrounds, swatches, set(lookup.values()))
    # Large charts contain many isolated JPEG and watermark fragments. Keep
    # repeated labels and reserve a few slots for small swatch-backed groups.
    minimum = 1 if eligible.size <= 400 else 3
    selected = [cells for cells in components if len(cells) >= minimum]
    if minimum > 1:
        small = [cells for cells in components if len(cells) < minimum and any(cell in fills for cell in cells)]
        selected.extend(sorted(small, key=lambda cells: -max(contrast[cells]))[:12])

        # A rare printed color may have no repeated component. Keep new tiles
        # off the initial montage, where neighbors affect word segmentation.
        if extra is not None and verified_counts and palette is not None and len(palette.colors) > 1:
            nearby = _legend_matches(flat_backgrounds, swatches, verified_counts, limit=20, margin=10)
            used = {i for cells in selected for i in cells}
            rare = [cells for cells in components if cells[0] not in used and all(i in nearby for i in cells)
                    and len({nearby[i] for i in cells}) == 1]
            frequency = Counter(nearby.values())
            rare.sort(key=lambda cells: (frequency[nearby[cells[0]]], -max(contrast[cells])))
            if rare:
                colors = np.array([np.median(flat_backgrounds[cells], axis=0) for cells in rare])
                nearest, distances = palette.nearest(colors, 2)
                for cells, pair, (best, second) in zip(rare, nearest, distances):
                    code = nearby[cells[0]]
                    if best > 10 or second - best < 3 or palette.colors[pair[0]].code != code:
                        continue
                    patch = _representative(cv, gray, x_lines, y_lines, cells, features)
                    ink = _enhanced_ink(cv, patch)
                    if ink is not None:
                        extra.append(_Label(cells, patch, ink, code, code))
                        if len(extra) >= 24:
                            break

    labels, component_fills = [], []
    for cells in selected:
        patch = _representative(cv, gray, x_lines, y_lines, cells, features)
        ink = _enhanced_ink(cv, patch)
        if ink is None:
            continue
        hints = Counter(fills[cell] for cell in cells if cell in fills)
        closest = hints.most_common(1)
        swatch = closest[0][0] if closest and closest[0][1] >= 2 * len(cells) / 3 else None
        labels.append(_Label(cells, patch, ink, swatch))
        component_fills.append(np.median(flat_backgrounds[cells], axis=0))

    if labels and palette is not None and len(palette.colors) >= 2:
        nearest, distances = palette.nearest(np.asarray(component_fills), 2)
        clear = (distances[:, 0] <= 10) & (distances[:, 1] - distances[:, 0] >= 1.5)
        for index in np.flatnonzero(clear):
            code = palette.colors[nearest[index, 0]].code
            if lookup.get(code.upper()) == code:
                labels[index].visual = code
    return labels


def _resolve_split(readings, split, codes, label, legend_counts):
    code, score = split
    context = _reading_context(readings, codes, label)
    matches = {match[0] for text, confidence in readings
               if (match := _normalize_reading(text, confidence, codes, context)) is not None}
    if code in matches:
        # A full-word read corroborates the split. Symbol confidence alone must
        # not turn a lost thin digit into a high-confidence word.
        return _component_reading([*readings, (code, min(score, 80))], codes, label, legend_counts)
    if not matches and score >= 60 and len(label.cells) >= 8 and any(text.startswith(code[0]) for text, _ in readings):
        return codes[code]
    return None


def _peer_readings(cv, labels, backgrounds, votes, splits, lookup, resolved, accepted):
    """Use independent reads of similar print on this sheet, without propagating guesses."""
    seeds = dict(resolved)
    for i, (word, score) in splits.items():
        if i in accepted and accepted[i] == lookup[word] and score >= 90:
            seeds[i] = accepted[i]
    sources = [i for i in seeds if len(labels[i].cells) >= 3]
    if not sources:
        return {}

    # Different subpixel phases can separate identical print into several components.
    # Compare normalized strokes only after checking the fill and the original width.
    flat = backgrounds.reshape(-1, 3)
    fills = np.array([np.median(flat[label.cells], axis=0) for label in labels])
    widths = np.array([label.ink.shape[1] for label in labels])
    vectors = np.array([cv.resize(label.ink, (40, 20), interpolation=cv.INTER_AREA).ravel()
                        for label in labels], dtype=np.float32)
    vectors -= vectors.mean(axis=1, keepdims=True)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)
    source_fills, source_widths = fills[sources], widths[sources]
    recovered = {}
    for i, label in enumerate(labels):
        if i in seeds or len(label.cells) < 3 or (i in accepted and i not in splits):
            continue
        near = np.linalg.norm(source_fills - fills[i], axis=1) <= 25
        near &= np.abs(source_widths - widths[i]) <= widths[i] * 0.18
        peers = [sources[j] for j in np.flatnonzero(near)]
        similar = {seeds[j] for j in peers if vectors[j] @ vectors[i] >= 0.85}
        if len(similar) != 1:
            continue
        code, = similar
        key = code.upper()
        readings = [_normalize_reading(text, score, lookup, {key}) for text, score in votes[i]]
        # A peer may corroborate a local reading, never supply a missing word.
        split_agrees = i in splits and splits[i][0] == key and splits[i][1] >= 85
        if any(match and match[0] != key and match[1] >= 75 and (match[2] or not split_agrees)
               for match in readings):
            continue
        if any(match and match[0] == key for match in readings) or split_agrees:
            recovered[i] = code
    return recovered


def _recover_small_print(cv, labels, backgrounds, votes, splits, lookup, palette, listed, accepted):
    """Validate weak screenshot text against stroke count and corner colors."""
    pending = [i for i, label in enumerate(labels) if i not in accepted or (
        label.visual in listed and len(accepted[i]) < len(label.visual) and label.visual.startswith(accepted[i])
    )]
    if not pending or palette is None or len(palette.colors) < 2:
        return
    flat = backgrounds.reshape(-1, 3)
    fills = np.array([np.median(flat[labels[i].cells], axis=0) for i in pending])
    nearest, distances = palette.nearest(fills, 2)
    for i, pair, errors in zip(pending, nearest, distances):
        label = labels[i]
        code = palette.colors[pair[0]].code
        if lookup.get(code.upper()) != code:
            continue
        matches = [match for text, score in votes[i]
                   if (match := _normalize_reading(text, score, lookup)) is not None]
        prefix = any(text.startswith(code[0].upper()) for text, _ in votes[i])
        if len(label.cells) < 3:
            if (code == label.swatch == label.visual and code in listed and prefix
                    and all(key == code.upper() or score < 60 for key, score, _ in matches)):
                accepted[i] = code
            continue
        glyphs = _separate_glyphs(cv, label.ink)
        # A pass with a missing letter can still confirm the *entire* suffix.
        # Require independent support for the letter or a repeated suffix, and
        # never use fragments to displace an accepted or clear literal word.
        suffixes = sum(text == code[1:] for text, _ in votes[i])
        if (i not in accepted and code == label.visual and len(label.cells) <= listed.get(code, 0)
                and (not glyphs or len(glyphs) == len(code)) and suffixes and (prefix or suffixes >= 2)
                and not any(key != code.upper() and (exact or score >= 75) for key, score, exact in matches)):
            accepted[i] = code
            continue
        if not glyphs:
            continue
        # A truncated word is contradicted by the visible character gaps.
        if any(key != code.upper() and score >= 60 and not (
                code == label.visual and len(key) < len(glyphs) == len(code) and code.upper().startswith(key)
        ) for key, score, _ in matches):
            continue
        if len(glyphs) == len(code) and errors[0] <= 8:
            split, confidence = splits.get(i, (None, 0))
            word = any(key == code.upper() and score >= 45 for key, score, _ in matches)
            if ((code == label.visual and (word or (split == code.upper() and confidence >= 85)))
                    or (code in listed and prefix and len(label.cells) <= listed[code])):
                accepted[i] = code
                continue
        # Several OCR modes can mistake the same narrow digits for letters.
        # Require both complete readings, all intervening gaps and a nearby fill.
        if len(label.cells) >= 6 and len(matches) >= 2 and len({key for key, _, _ in matches}) == 1:
            key = matches[0][0]
            if len(key) == len(glyphs) and all(text[0] == key[0] for text, _ in votes[i] if text):
                if any(palette.colors[j].code == lookup[key] and error <= 18 for j, error in zip(pair, errors)):
                    accepted[i] = lookup[key]


def read_cell_codes(rgb, pixels, x_lines, y_lines, transform, eligible, palette_codes, *, require_ocr=False,
                    palette=None, legend_counts=None, legend_swatches=(), verified_counts=None):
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
    legend_counts = legend_counts or {}

    def unavailable(exc):
        if require_ocr:
            raise legend.OCRUnavailableError(
                "格内色号 OCR 不可用，请检查 tesserocr 和英文模型 eng.traineddata"
            ) from exc
        return {}, CellOCR("unavailable", candidates, groups, batches)

    try:
        import cv2 as cv
        from tesserocr import PSM
    except (ImportError, OSError) as exc:
        return unavailable(exc)

    try:
        backgrounds = _background_colors(pixels, x_lines, y_lines)
        screenshot = np.shares_memory(rgb, pixels)
        small_text = screenshot and min(np.median(np.diff(x_lines)), np.median(np.diff(y_lines))) < 22
        gray, x_lines, y_lines = _ocr_plane(cv, rgb, pixels, x_lines, y_lines, transform)
        extra = []
        labels = _read_labels(cv, gray, x_lines, y_lines, backgrounds, eligible, screenshot, lookup,
                              legend_swatches, palette, verified_counts if small_text else None, extra)
        groups = len(labels) + len(extra)
        candidates = sum(len(label.cells) for label in labels + extra)
        if not groups:
            return {}, CellOCR("not_found")

        votes = defaultdict(list)
        resolved = {}
        with legend.open_english_ocr() as ocr:
            ocr.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")
            ocr.SetPageSegMode(PSM.SINGLE_BLOCK)
            for binary in (False, True):
                indices, tiles = [], []
                for index, label in enumerate(labels):
                    if index in resolved:
                        continue
                    ink = _enhanced_ink(cv, label.patch, height=24, binary=True) if binary else label.ink
                    if ink is not None:
                        indices.append(index)
                        tiles.append(255 - ink)
                for tile_index, reading in _read_tiles(ocr, tiles):
                    votes[indices[tile_index]].append(reading)
                batches += _batch_count(tiles)
                for index in indices:
                    code = _component_reading(votes[index], lookup, labels[index], legend_counts)
                    if code is not None:
                        resolved[index] = code
            if small_text:
                batches += _retry_small_labels(cv, ocr, labels, votes, resolved)
            splits, split_batches = _read_separate_glyphs(cv, ocr, labels, lookup, resolved)
            batches += split_batches
            if extra:
                ocr.SetPageSegMode(PSM.SINGLE_BLOCK)
                ocr.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")
                tiles = [255 - label.ink for label in extra]
                for offset, reading in _read_tiles(ocr, tiles):
                    votes[len(labels) + offset].append(reading)
                batches += _batch_count(tiles)
                labels.extend(extra)
    except (ImportError, OSError, RuntimeError, cv.error) as exc:
        return unavailable(exc)

    accepted = {}
    for index, label in enumerate(labels):
        code = resolved.get(index) or _component_reading(votes[index], lookup, label, legend_counts, allow_swatch=True)
        if code is None and index in splits:
            code = _resolve_split(votes[index], splits[index], lookup, label, legend_counts)
        if code is not None:
            accepted[index] = code
    try:
        accepted.update(_peer_readings(cv, labels, backgrounds, votes, splits, lookup, resolved, accepted))
        if small_text:
            _recover_small_print(cv, labels, backgrounds, votes, splits, lookup, palette,
                                 verified_counts or {}, accepted)
    except cv.error as exc:
        return unavailable(exc)
    trusted = {divmod(cell, eligible.shape[1]): code for index, code in accepted.items() for cell in labels[index].cells}
    return trusted, CellOCR("available" if trusted else "not_found", candidates, groups, batches, len(trusted))
