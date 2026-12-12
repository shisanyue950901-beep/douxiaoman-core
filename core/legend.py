"""从网格外的图例读取色号与颗数，仅接受色卡中的色号。"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class LegendSwatch:
    code: str | None
    rgb: tuple[int, int, int]


@dataclass
class LegendGridEvidence:
    """The initial legend readings used as corroboration by grid OCR."""

    counts: dict[str, int] = field(default_factory=dict)
    swatches: list[LegendSwatch] = field(default_factory=list)


@dataclass(frozen=True)
class UnreadLegendSlot:
    row: int
    column: int
    code: str | None
    status: str = "not_found"


@dataclass(frozen=True)
class Legend:
    status: str
    counts: dict[str, int]
    inconsistent_codes: list[str]
    unread_slots: list[UnreadLegendSlot] = field(default_factory=list)


class OCRUnavailableError(RuntimeError):
    """无法使用 Tesseract 或英文模型。"""


def open_english_ocr():
    from tesserocr import PyTessBaseAPI

    return PyTessBaseAPI(lang="eng")


_ENTRY = re.compile(
    r"(?<![A-Z0-9_$-])([A-Z0-9$][A-Z0-9_$-]{0,15})(?:[ \t]*[:：=×(x][ \t]*|[ \t]+)"
    r"([0-9]{1,6})(?![A-Z0-9_.&/%,+-])", re.IGNORECASE,
)
_CONFUSABLE = {frozenset(pair) for pair in ("I1", "L1", "O0", "S5", "B8", "Z2", "G6", "$S")}
_DIGIT_ALIASES = str.maketrans("IOSBZ", "10582")


def _legend_entries(text: str, codes: set[str]) -> list[tuple[str, int]]:
    lookup = defaultdict(list)
    for code in codes:
        lookup[code.upper()].append(code)

    entries = []
    for match in _ENTRY.finditer(text):
        printed, count = match.group(1), int(match.group(2))
        normalized = printed.upper()
        alternatives = lookup.get(normalized, [])
        if not alternatives:
            for key, originals in lookup.items():
                if len(key) == len(normalized):
                    differences = [frozenset((a, b)) for a, b in zip(key, normalized) if a != b]
                    if len(differences) == 1 and differences[0] in _CONFUSABLE:
                        alternatives.extend(originals)
        if len(alternatives) == 1:
            entries.append((alternatives[0], count))
    return entries


def _ocr_crop(region: np.ndarray) -> list[Image.Image]:
    h, w = region.shape[:2]
    if min(h, w) < 16 or max(h, w) < 34:
        return []
    gray = Image.fromarray(region).convert("L")
    values = np.asarray(gray)
    if np.count_nonzero(np.abs(values.astype(np.int16) - int(np.median(values))) > 32) < 22:
        return []
    factor = min(2, 2400 / max(h, w))
    scaled = gray.resize((round(w * factor), round(h * factor)), Image.Resampling.LANCZOS)
    return [ImageOps.expand(scaled, border=12, fill=255)]


def _legend_crops(rgb: np.ndarray, x_lines: np.ndarray, y_lines: np.ndarray) -> list[Image.Image]:
    x0, x1 = round(x_lines[0]), round(x_lines[-1])
    y0, y1 = round(y_lines[0]), round(y_lines[-1])
    regions = (rgb[y1 + 2:], rgb[:max(0, y0 - 1)], rgb[max(0, y0):y1 + 1, x1 + 2:],
               rgb[max(0, y0):y1 + 1, :max(0, x0 - 1)])
    return [crop for region in regions for crop in _ocr_crop(region)]


def _tile_rows(gray: np.ndarray, pitch: float) -> tuple[bool, list[list[tuple[int, int, int, int]]]]:
    import cv2 as cv

    # 圆角矩形的底色在同一行内反复出现。方向开运算去掉字号相近的刻度和水印笔画。
    # 从格距推算笔画核的尺度，并用同排色块的间距补齐浅色或近黑色的空位。
    height, width = gray.shape
    kernel = np.ones((max(3, round(pitch * 0.33)), max(5, round(pitch * 0.50))), np.uint8)
    close = np.ones((max(3, round(pitch * 0.23)), 1), np.uint8)
    candidates = []
    for dark, mask in ((False, gray < 229), (True, (gray > 55) & (gray < 250))):
        mask[:round(pitch * 0.9)] = False
        mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, close)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        _, _, stats, _ = cv.connectedComponentsWithStats(mask)
        boxes = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:]
                 if pitch * 0.48 <= h <= pitch * 3.3 and w >= max(0.65 * h, pitch * 0.55)
                 and w <= 0.23 * width and area >= 0.73 * w * h]
        rows = []
        for box in sorted(boxes, key=lambda item: (item[1], item[0])):
            x, y, w, h = box
            group = next((row for row in rows if abs(row[0][1] - y) <= 0.16 * h
                          and abs(row[0][2] - w) <= 0.13 * w and abs(row[0][3] - h) <= 0.22 * h), None)
            if group is None:
                rows.append([box])
            else:
                group.append(box)
        fitted = []
        for row in rows:
            if len(row) < 3:
                continue
            lefts = np.sort([box[0] for box in row])
            _, y, w, h = np.rint(np.median(row, axis=0)).astype(int)
            gaps = np.diff(lefts)
            adjacent = gaps[(gaps >= 0.95 * w) & (gaps <= 1.5 * w)]
            if not len(adjacent):
                continue
            slots = np.rint((lefts - lefts[0]) / np.median(adjacent)).astype(int)
            step, start = np.polyfit(slots, lefts, 1)
            if np.any(np.abs(lefts - start - step * slots) > 0.18 * w) or len(row) < 0.55 * (slots[-1] + 1):
                continue
            positions = np.rint(start + step * np.arange(slots[-1] + 1)).astype(int)
            if positions[0] < 0 or positions[-1] + w > width or np.min(np.diff(positions)) < 0.95 * w:
                continue
            fitted.append([(x, y, w, min(h, height - y)) for x in positions])
        candidates.append((sum(map(len, fitted)), dark, fitted))
    _, dark, rows = max(candidates, key=lambda item: item[0])
    return dark, sorted(rows, key=lambda row: row[0][1])


def _tile_ink(gray: np.ndarray) -> np.ndarray:
    import cv2 as cv

    if not gray.size:
        return gray
    background = np.median(gray)
    detail = np.abs(gray.astype(np.float32) - background).astype(np.uint8)
    return cv.resize(detail, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)


def _glyphs(ink: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    import cv2 as cv

    if not ink.size:
        return ink, []
    _, binary = cv.threshold(ink, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    _, _, stats, _ = cv.connectedComponentsWithStats(binary)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if h >= 10 and w >= 4 and area >= 22 and y + h >= ink.shape[0] * 0.25 and y <= ink.shape[0] * 0.75:
            boxes.append((int(x), int(y), int(w), int(h)))
    if boxes:
        height = np.median([box[3] for box in boxes])
        boxes = [box for box in boxes if 0.58 * height <= box[3] <= 1.7 * height]
    return binary, sorted(boxes)


def _tile_text(ocr, ink: np.ndarray, characters: str, normalize, *, digits: bool = False,
               units: bool = False, observed_lengths: set[int] | None = None) -> str | None:
    from tesserocr import PSM

    binary, boxes = _glyphs(ink)
    if not boxes:
        return None
    if units and len(boxes) > 1:
        # 颗数旁可能有单位字。末尾近方形、且比同排数字高的字形不能当作数字提交。
        _, _, width, height = boxes[-1]
        other = np.asarray(boxes[:-1])
        if width >= 0.85 * height and width >= 1.32 * np.median(other[:, 2]) and height >= 1.09 * np.median(other[:, 3]):
            boxes.pop()
            ink = ink.copy()
            binary = binary.copy()
            ink[:, boxes[-1][0] + boxes[-1][2]:] = 0
            binary[:, boxes[-1][0] + boxes[-1][2]:] = 0
    x0 = max(0, boxes[0][0] - 2)
    x1 = min(ink.shape[1], max(x + w for x, y, w, h in boxes) + 2)
    y0 = max(0, min(y for x, y, w, h in boxes) - 2)
    y1 = min(ink.shape[0], max(y + h for x, y, w, h in boxes) + 2)
    # 极细的 1 可能被识成空白。检查原始字带的字宽，拒绝明显少位的数字。
    digit_count = None
    if digits:
        columns = np.flatnonzero(np.count_nonzero(binary[y0:y1], axis=0) >= 2)
        columns = columns[(columns > 1) & (columns < ink.shape[1] - 2)]
        runs = [run for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1) if len(run) >= 3]
        digit_count = sum(max(1, round(len(run) / (0.74 * (y1 - y0)))) for run in runs)
        if runs:
            x0 = max(0, min(x0, runs[0][0] - 2))
            x1 = min(ink.shape[1], max(x1, runs[-1][-1] + 3))
    ink = ink[y0:y1, x0:x1]
    binary = binary[y0:y1, x0:x1]
    scale = 44 / ink.shape[0]
    size = (round(ink.shape[1] * scale), 44)
    gray = Image.fromarray(255 - ink).resize(size, Image.Resampling.LANCZOS)
    black_white = Image.fromarray(255 - binary).resize(size, Image.Resampling.BILINEAR)
    narrow = black_white.resize((max(1, round(size[0] * 0.82)), size[1]), Image.Resampling.BILINEAR)
    ocr.SetVariable("tessedit_char_whitelist", characters)
    votes = defaultdict(list)
    for mode, sample in ((PSM.SINGLE_WORD, gray), (PSM.SINGLE_LINE, black_white), (PSM.RAW_LINE, narrow),
                         (PSM.SINGLE_LINE, gray)):
        ocr.SetPageSegMode(mode)
        ocr.SetImage(ImageOps.expand(sample, border=12, fill=255))
        value = normalize(ocr.GetUTF8Text().strip())
        if value is not None:
            votes[value].append(ocr.MeanTextConf())
    if observed_lengths is not None and digit_count and any(
        len(value) == digit_count and max(scores) >= 55 for value, scores in votes.items()
    ):
        observed_lengths.add(digit_count)
    confirmed = [value for value, scores in votes.items() if len(scores) >= 2 and max(scores) >= 60
                 and (digit_count is None or len(value) == digit_count)]
    if len(confirmed) == 1 and digits and any(value != confirmed[0] and len(value) == digit_count and max(scores) >= 55
                                              for value, scores in votes.items()):
        return None
    return confirmed[0] if len(confirmed) == 1 else None


def _horizontal_fields(gray, x, y, w, h):
    line = _tile_ink(gray[y + round(h * 0.14):y + round(h * 0.86), x:x + w - 2])
    _, boxes = _glyphs(line)
    if len(boxes) < 2:
        return line[:, :0], line[:, :0]
    starts = [left for left, _, _, _ in boxes]
    ends = [left + width for left, _, width, _ in boxes]
    gaps = np.asarray(starts[1:]) - ends[:-1]
    text_height = np.median([box[3] for box in boxes])
    breaks = np.flatnonzero(gaps > text_height)
    if not len(breaks):
        return line[:, :0], line[:, :0]
    end_of_code = breaks[0]
    later_breaks = np.flatnonzero(gaps[end_of_code + 1:] > 0.7 * text_height)
    end_count = ends[end_of_code + 1 + later_breaks[0]] if len(later_breaks) else line.shape[1]
    return line[:, :ends[end_of_code] + 3], line[:, starts[end_of_code + 1] - 2:end_count + 2]


def _tile_fields(gray, x, y, w, h, dark, *, retry=False):
    dx = max(2, round(w * 0.08))
    if w >= 3 * h:
        if not retry:
            return _horizontal_fields(gray, x, y, w, h)
        # The horizontal layout aligns both fields to the left within each tile.
        # A second, tighter crop avoids diagonal watermark fragments in the gap.
        return (gray[y + round(h * 0.21):y + round(h * 0.76), x + round(h * 0.07):x + round(h * 1.10)],
                gray[y + round(h * 0.20):y + round(h * 0.77), x + round(h * 1.31):x + round(h * 2.90)])
    if dark:
        if retry:
            return (gray[y + 1:y + round(h * 0.50), x + dx:x + w - dx],
                    gray[y + round(h * 0.55):y + round(h * 0.87), x + dx:x + w - dx])
        split = y + round(h * 0.52)
        start, end = y + 1, y + round(h * 0.93)
    else:
        split = y + h
        if retry and w < 1.8 * h:
            return (gray[y + round(h * 0.37):y + round(h * 0.71), x + dx:x + w - dx],
                    gray[split + round(h * 0.11):split + round(h * 0.47), x + dx:x + w - dx])
        start = y + round(h * (0.28 if retry else 0.20))
        end = split + round(h * 0.58)
    return gray[start:split - 1, x + dx:x + w - dx], gray[split:end, x + dx:x + w - dx]


def _stroke_fields(gray, *, light, units):
    import cv2 as cv

    if min(gray.shape) < 4:
        return
    residual = gray.astype(np.float32) - np.median(gray)
    for sign in (-1, 1) if light else (-1,):
        signal = cv.resize(sign * residual, None, fx=4, fy=4, interpolation=cv.INTER_CUBIC)
        peak = signal.max()
        if peak < 20:
            continue
        height, width = signal.shape
        ink = np.clip(signal * (255 / (0.86 * peak)), 0, 255).astype(np.uint8)
        for level in (0.35, 0.47, 0.58):
            mask = (signal >= max(12, peak * level)).astype(np.uint8)
            _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
            keep = [index for index, (x, y, w, h, area) in enumerate(stats[1:], 1)
                    if x > 0 and x + w < width and h >= 0.29 * height and area >= 12
                    and y + h >= 0.40 * height and y <= 0.60 * height]
            mask = np.isin(labels, keep)
            cuts = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
            boxes = []
            for left, right in zip(cuts[::2], cuts[1::2], strict=True):
                if right - left >= 2:
                    ys = np.flatnonzero(mask[:, left:right].any(axis=1))
                    boxes.append((left, int(ys[0]), right, int(ys[-1] + 1)))
            if units and len(boxes) > 1:
                widths = [right - left for left, _, right, _ in boxes]
                left, top, right, bottom = boxes[-1]
                if right - left >= 0.78 * (bottom - top) and widths[-1] >= 1.2 * np.median(widths[:-1]):
                    boxes.pop()
            if boxes:
                yield ink, mask.astype(np.uint8) * 255, boxes


def _read_strokes(ocr, ink, boxes, height, mode, characters, *, stretch=1):
    left, right = boxes[0][0], boxes[-1][2]
    top, bottom = min(box[1] for box in boxes), max(box[3] for box in boxes)
    image = Image.fromarray(255 - ink[top:bottom, left:right])
    width = round(stretch * image.width * height / image.height)
    image = image.resize((max(1, width), height), Image.Resampling.LANCZOS)
    ocr.SetVariable("tessedit_char_whitelist", characters)
    ocr.SetPageSegMode(mode)
    ocr.SetImage(ImageOps.expand(image, border=11, fill=255))
    return ocr.GetUTF8Text().strip(), ocr.MeanTextConf()


def _retry_text(ocr, gray, letters, normalize, *, count=False, parentheses=False, units=False,
                corroborate=False, color_code=None):
    from tesserocr import PSM

    digits = "0123456789"
    words, split = defaultdict(list), defaultdict(list)
    for ink, mask, boxes in _stroke_fields(gray, light=not count or parentheses, units=units):
        if parentheses:
            if len(boxes) < 3 or any(right - left >= 0.57 * (bottom - top)
                                     for left, top, right, bottom in (boxes[0], boxes[-1])):
                continue
            boxes = boxes[1:-1]
        length = len(boxes)
        heights = [bottom - top for _, top, _, bottom in boxes]
        if not (1 if count else 2) <= length <= 6 or min(heights) < 0.63 * max(heights):
            continue
        if any(right - left >= 1.3 * (bottom - top) for left, top, right, bottom in boxes):
            continue
        characters = digits if count else letters + digits
        saw_word = False
        for sample, height, mode, stretch in ((mask, 30, PSM.SINGLE_LINE, 1), (ink, 42, PSM.SINGLE_LINE, 1),
                                              (ink, 34, PSM.SINGLE_WORD, 1.16)):
            raw, confidence = _read_strokes(ocr, sample, boxes, height, mode, characters, stretch=stretch)
            value = normalize(raw)
            # A speck can split a letter into two components. Strong color
            # corroboration tolerates an extra fragment for code OCR only.
            if value and (len(value) == length or (value == color_code and len(value) == length - 1)):
                words[value].append(confidence)
                saw_word |= confidence >= 35
        # Read the characters separately only when the column gaps are explicit.
        if not saw_word:
            continue
        glyphs = [_read_strokes(ocr, ink, [box], 38, PSM.SINGLE_CHAR, digits if count or index else letters)
                  for index, box in enumerate(boxes)]
        if all(len(raw) == 1 for raw, _ in glyphs):
            value = normalize("".join(raw for raw, _ in glyphs))
            if value:
                split[value].append(min(confidence for _, confidence in glyphs))

    winners = []
    for value, scores in words.items():
        corroborated = max(split.get(value, [-1])) >= 70
        high = sum(score >= 62 for score in scores)
        if corroborate and not corroborated:
            continue
        if (high >= 2 and max(scores) >= 78) or (corroborated and max(scores) >= 50):
            winners.append(value)
    if count and len(winners) > 1:
        # A shorter crop may have dropped a digit. Keep a longer result only
        # with a complete split reading and no competing same-length result.
        longest = max(map(len, winners))
        winners = [value for value in winners if len(value) == longest
                   and (max(split.get(value, [-1])) >= 70 or sum(score >= 70 for score in words[value]) >= 4)]
    if not count and color_code in words and color_code not in winners:
        scores = words[color_code]
        if len(scores) >= 2 and (max(scores) >= 35 or max(split.get(color_code, [-1])) >= 65):
            winners.append(color_code)
    if len(winners) != 1:
        return None
    value = winners[0]
    rivals = words.keys() | split.keys()
    if any(other != value and (not count or len(other) >= len(value))
           and max([*words[other], *split[other]]) >= 65 for other in rivals):
        return None
    return value


def _swatch_rgb(rgb, x, y, w, h, dark):
    top, bottom = y + round(0.13 * h), y + round((0.48 if dark else 0.85) * h)
    left, right = max(0, x + round(0.11 * w)), x + round(0.89 * w)
    fill = rgb[top:bottom, left:right]
    if fill.size:
        return tuple(np.rint(np.median(fill, axis=(0, 1))).astype(int).tolist())
    return None


def _corroborating_color(fill, palette_rgb):
    if fill is None or len(palette_rgb) < 2:
        return None
    codes = tuple(palette_rgb)
    distances = np.linalg.norm(np.asarray(tuple(palette_rgb.values())) - fill, axis=1)
    first, second = np.argsort(distances, kind="stable")[:2]
    if distances[first] <= 14 and distances[second] - distances[first] >= 7:
        return codes[first]
    return None


def _field_shapes(gray):
    """Recover small, separated characters without forcing a particular word length."""
    import cv2 as cv

    if min(gray.shape) < 4:
        return None, []
    delta = gray.astype(np.float32) - np.median(gray)
    low, high = np.percentile(delta, (5, 95))
    if max(-low, high) < 14:
        return None, []
    signal = cv.resize(delta if high > -low else -delta, None, fx=5, fy=5, interpolation=cv.INTER_CUBIC)
    ink = np.clip(signal * 255 / max(1, np.percentile(signal, 99)), 0, 255).astype(np.uint8)
    height, width = ink.shape
    _, labels, stats, _ = cv.connectedComponentsWithStats((ink > 0.30 * 255).astype(np.uint8))
    keep = [i for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
            if h >= 0.24 * height and y + h >= 0.38 * height and y <= 0.60 * height
            and area > 25 and x > 0 and x + w < width]
    mask = np.isin(labels, keep)
    cuts = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
    boxes = []
    for left, right in zip(cuts[::2], cuts[1::2], strict=True):
        rows = np.flatnonzero(mask[:, left:right].any(axis=1))
        top, bottom = rows[0], rows[-1] + 1
        # At phone resolution two neighboring digits can touch. Split only
        # unusually wide runs, then verify against whole-word OCR below.
        pieces = max(1, round((right - left) / (0.85 * (bottom - top))))
        bounds = np.rint(np.linspace(left, right, pieces + 1)).astype(int)
        boxes.extend((a, top, b, bottom) for a, b in zip(bounds, bounds[1:]))
    return ink, boxes


def _shape_votes(ocr, ink, boxes, characters):
    from tesserocr import PSM

    votes = defaultdict(list)
    if not boxes:
        return votes
    for sample in (ink, (ink > 80).astype(np.uint8) * 255, (ink > 120).astype(np.uint8) * 255):
        for mode, stretch in ((PSM.SINGLE_LINE, 1), (PSM.SINGLE_WORD, 1.18), (PSM.RAW_LINE, 0.84)):
            text, score = _read_strokes(ocr, sample, boxes, 34, mode, characters, stretch=stretch)
            if text:
                votes[text].append(score)
    return votes


def _split_code(ocr, gray, letters, codes, fill, palette_rgb, *, wide=False):
    """Read the prefix separately so a thin leading digit can survive."""
    ink, boxes = _field_shapes(gray)
    if wide:
        if len(boxes) < 3:
            return None
        # A wide capital can touch the crop or lose its left stem. Rejoin
        # only fragments separated by less than half an original pixel.
        if boxes[1][0] - boxes[0][2] > 2 or boxes[1][2] - boxes[0][0] > ink.shape[0]:
            return None
        boxes[:2] = [(0, 0, boxes[2][0], round(0.8 * ink.shape[0]))]
    if not 2 <= len(boxes) <= 4 or fill is None:
        return None
    prefix = _shape_votes(ocr, ink, boxes[:1], letters)
    suffix = _shape_votes(ocr, ink, boxes[1:], "0123456789")
    candidates = []
    for letter, first in prefix.items():
        for digits, rest in suffix.items():
            word = letter + digits
            if len(letter) != 1 or len(word) != len(boxes) or word not in codes or max(rest) < 60:
                continue
            code = codes[word]
            if code not in palette_rgb or np.linalg.norm(np.subtract(fill, palette_rgb[code])) > 20:
                continue
            if min(len(first), len(rest)) >= 2 and min(max(first), max(rest)) >= 65:
                candidates.append(code)
            elif code == _corroborating_color(fill, palette_rgb) and max(first) >= 40 and len(rest) >= 3:
                candidates.append(code)
    return candidates[0] if len(candidates) == 1 else None


def _digit_shapes(ink, boxes):
    import cv2 as cv

    for left, top, right, bottom in boxes:
        digit = ink[top:bottom, left:right]
        ratio = digit.shape[1] / digit.shape[0]
        vector = cv.resize(digit, (18, 24), interpolation=cv.INTER_AREA).astype(float).ravel()
        vector -= vector.mean()
        yield ratio, vector / max(1, np.linalg.norm(vector))


def _template_number(ink, boxes, templates):
    """Require a clear best match for every digit in this footer's own typeface."""
    if not 1 <= len(boxes) <= 6 or len({char for char, _, _ in templates}) < 10:
        return None
    word = ""
    for width, shape in _digit_shapes(ink, boxes):
        scores = defaultdict(float)
        for char, reference_width, reference in templates:
            score = shape @ reference - 0.45 * abs(width - reference_width)
            scores[char] = max(scores[char], score)
        best, second = sorted(scores, key=scores.get, reverse=True)[:2]
        if scores[best] < 0.80 or scores[best] - scores[second] < 0.035:
            return None
        word += best
    return word


def _bracketed_count(ocr, field, height):
    ink, boxes = _field_shapes(field)
    votes = _shape_votes(ocr, ink, boxes, "0123456789()")
    if len(votes) != 1:
        return None
    (text, scores), = votes.items()
    if not re.fullmatch(r"\([0-9]{1,6}\)", text) or len(scores) < 6 or min(scores) < 70:
        return None
    # A diagonal watermark can join the last digit and right bracket.
    # Check both parentheses and the gaps again above the baseline.
    short, parts = _field_shapes(field[:round(height * 0.60) - round(height * 0.20)])
    if len(parts) != len(text):
        return None
    repeat = _shape_votes(ocr, short, parts, "0123456789()")
    if len(repeat) == 1 and len(repeat.get(text, [])) >= 6:
        return text[1:-1]
    return None


def _matched_count(ocr, ink, boxes, templates):
    word = _template_number(ink, boxes, templates)
    if not word:
        return None
    scores = _shape_votes(ocr, ink, boxes, "0123456789").get(word, [])
    if len(scores) >= 2 and max(scores) >= 40:
        return word
    if scores and all(max(_shape_votes(ocr, ink, [box], "0123456789").get(digit, [-1])) >= 70
                      for box, digit in zip(boxes, word, strict=True)):
        return word
    return None


def _compact_count(ocr, field):
    """Re-read wide, square digits below the tile with two narrower aspect ratios."""
    from tesserocr import PSM

    ink, boxes = _field_shapes(field)
    if not 1 <= len(boxes) <= 6:
        return None
    votes = Counter()
    for stretch in (0.65, 0.75):
        for image in (ink, (ink > 75).astype(np.uint8) * 255, (ink > 125).astype(np.uint8) * 255):
            for mode, height in ((PSM.SINGLE_LINE, 32), (PSM.SINGLE_WORD, 40)):
                text, score = _read_strokes(ocr, image, boxes, height, mode, "0123456789", stretch=stretch)
                if len(text) == len(boxes) and text.isdigit() and score >= 60:
                    votes[text] += 1
    if len(votes) == 1 and max(votes.values()) >= 8:
        return next(iter(votes))
    return None


def _footer_counts(ocr, gray, dark, results, slots):
    """Recheck remaining slots. Never use the grid tally as a printed count."""
    pending = [i for i, (_, _, _, code, count) in enumerate(results) if code and count is None]
    if not pending:
        return
    templates = []
    if dark:
        # Freeze the known digits before any retries. Newly recovered numbers
        # cannot enter the template bank, even for a later tile in the same row.
        for (_, _, _, code, count), slot in zip(results, slots, strict=True):
            x, y, w, h = slot[2]
            if not code or not count or w >= 3 * h:
                continue
            _, field = _tile_fields(gray, x, y, w, h, dark, retry=True)
            ink, boxes = _field_shapes(field)
            if len(boxes) == len(count):
                templates.extend((digit, width, vector) for digit, (width, vector) in
                                 zip(count, _digit_shapes(ink, boxes), strict=True))

    for i in pending:
        row, column, fill, code, _ = results[i]
        _, _, (x, y, w, h), _, _, _, lengths = slots[i]
        if w >= 3 * h:
            _, field = _tile_fields(gray, x, y, w, h, dark, retry=True)
            count = _bracketed_count(ocr, field, h)
        elif dark:
            _, field = _tile_fields(gray, x, y, w, h, dark, retry=True)
            ink, boxes = _field_shapes(field)
            count = _matched_count(ocr, ink, boxes, templates)
        elif w < 1.8 * h:
            field = gray[y + h + round(h * 0.10):y + h + round(h * 0.50), max(0, x - 1):x + w + 1]
            count = _compact_count(ocr, field)
        else:
            continue
        if count and len(count) >= max(lengths, default=0):
            results[i] = row, column, fill, code, count


def _read_tiles(ocr, gray: np.ndarray, rows: list[list[tuple[int, int, int, int]]],
                dark: bool, codes: set[str], rgb: np.ndarray,
                swatches: list[LegendSwatch] | None,
                unread: list[UnreadLegendSlot] | None,
                palette_rgb: dict[str, tuple[int, int, int]],
                grid_evidence: LegendGridEvidence | None) -> tuple[str, dict[str, int]]:
    letters = "".join(sorted({char.upper() for code in codes for char in code if char.isascii() and char.isalpha()}))
    digits = "0123456789"
    lookup = {code.upper(): code for code in codes}

    def code_value(text):
        if text in lookup:
            return lookup[text]
        match = re.fullmatch(r"([A-Z])([0-9IOSBZ]+)", text)
        if match:
            return lookup.get(match[1] + match[2].translate(_DIGIT_ALIASES))

    def count_value(text):
        match = re.fullmatch(r"(?:([0-9]{1,6})|\(\s*([0-9]{1,6})\s*\))", text)
        return (match[1] or match[2]) if match else None

    slots = []
    initial_counts = defaultdict(set)
    for row_number, row in enumerate(rows, 1):
        for column, (x, y, w, h) in enumerate(row, 1):
            horizontal = w >= 3 * h
            units = not dark and not horizontal
            fields = _tile_fields(gray, x, y, w, h, dark)
            code_ink, count_ink = fields if horizontal else map(_tile_ink, fields)
            code = _tile_text(ocr, code_ink, letters + digits, code_value)
            count = None
            observed_lengths = set()
            if code is not None or not horizontal:
                count = _tile_text(ocr, count_ink, digits + "()", count_value, digits=not horizontal, units=units,
                                   observed_lengths=observed_lengths)
            fill = _swatch_rgb(rgb, x, y, w, h, dark)
            if grid_evidence is not None:
                if fill is not None and (not horizontal or code_ink.size):
                    grid_evidence.swatches.append(LegendSwatch(code, fill))
                if code is not None and count is not None:
                    initial_counts[code].add(int(count))
            slots.append((row_number, column, (x, y, w, h), fill, code, count, observed_lengths))
    if grid_evidence is not None:
        grid_evidence.counts.update({code: values.pop() for code, values in initial_counts.items() if len(values) == 1})

    duplicates = Counter(code for _, _, _, _, code, _, _ in slots if code is not None)
    results = []
    for row, column, (x, y, w, h), fill, code, count, observed_lengths in slots:
        horizontal = w >= 3 * h
        if code is None or duplicates[code] > 1 or count is None:
            code_gray, count_gray = _tile_fields(gray, x, y, w, h, dark, retry=True)
            if code is None or duplicates[code] > 1:
                color_code = _corroborating_color(fill, palette_rgb)
                reread = _retry_text(ocr, code_gray, letters, code_value, color_code=color_code)
                if reread is None and dark:
                    dx = max(3, round(w * 0.14))
                    inner = gray[y + 1:y + round(h * 0.50), x + dx:x + w - dx]
                    reread = _tile_text(ocr, _tile_ink(inner), letters + digits, code_value)
                if reread is None and not dark and w < 1.8 * h:
                    dx = max(3, round(w * 0.08))
                    inner = gray[y + round(h * 0.29):y + round(h * 0.74), x + dx:x + w - dx]
                    reread = _tile_text(ocr, _tile_ink(inner), letters + digits, code_value)
                    if reread != color_code:
                        reread = None
                if reread is not None:
                    code = reread
            if count is None and code is not None:
                tiny = not dark and w < 1.8 * h
                count = _retry_text(ocr, count_gray, letters, count_value, count=True, parentheses=horizontal,
                                    units=not dark and 1.8 * h < w < 3 * h, corroborate=tiny or horizontal)
                if horizontal and count is not None:
                    _, original_count = _horizontal_fields(gray, x, y, w, h)
                    if count != _tile_text(ocr, original_count, digits + "()", count_value):
                        count = None
                if dark and count is None:
                    count = _tile_text(ocr, _tile_ink(count_gray), digits, count_value, digits=True)
                if count is not None and len(count) < max(observed_lengths, default=0):
                    count = None
        results.append((row, column, fill, code, count))

    # Recheck genuinely unread fields independently of both the grid and first-pass OCR.
    for i, (row, column, fill, code, count) in enumerate(results):
        if code is not None:
            continue
        x, y, w, h = slots[i][2]
        field, _ = _tile_fields(gray, x, y, w, h, dark, retry=True)
        code = _split_code(ocr, field, letters, lookup, fill, palette_rgb)
        if code is None and dark:
            dx = max(1, round(w * 0.04))
            wider = gray[y + 1:y + round(h * 0.50), x + dx:x + w - dx]
            code = _split_code(ocr, wider, letters, lookup, fill, palette_rgb, wide=True)
        if code:
            # Initial count OCR can be unreliable when the label was missing.
            results[i] = row, column, fill, code, None
    _footer_counts(ocr, gray, dark, results, slots)

    frequency = Counter(code for _, _, _, code, _ in results if code is not None)
    counts = {}
    for row, column, fill, code, count in results:
        if frequency[code] > 1:
            code = None
        if code is not None and count is not None:
            counts[code] = int(count)
        elif unread is not None:
            unread.append(UnreadLegendSlot(row, column, code))
        if swatches is not None and fill is not None:
            swatches.append(LegendSwatch(code, fill))
    if not counts:
        return "not_found", {}
    return ("available" if len(counts) == sum(map(len, rows)) else "partial"), counts


def _remove_swatch_boxes(crop: Image.Image) -> Image.Image:
    """分离深色文字和规则的实心/带描边方形色块。"""
    try:
        import cv2
    except ImportError:
        return crop
    gray = np.array(crop)
    mask = (gray < 161).astype(np.uint8)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, w, h, area in boxes[1:]:
        if min(w, h) < 20 or not 0.72 <= w / h <= 1.39 or max(w, h) > 0.48 * min(gray.shape):
            continue
        part = mask[y:y + h, x:x + w]
        outline = np.mean([part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()])
        if area / (w * h) > 0.76 or outline > 0.72:
            gray[y:y + h, x:x + w] = 255
    return Image.fromarray(gray)


def read_legend(rgb: np.ndarray, x_lines: np.ndarray, y_lines: np.ndarray,
                codes: set[str], *, require_ocr: bool = False,
                legend_strip: np.ndarray | None = None,
                swatches: list[LegendSwatch] | None = None,
                unread: list[UnreadLegendSlot] | None = None,
                palette_rgb: dict[str, tuple[int, int, int]] | None = None,
                grid_evidence: LegendGridEvidence | None = None) -> tuple[str, dict[str, int]]:
    """Read verified pairs and optionally collect screenshot swatches and unread slots."""
    crops = _legend_crops(rgb, x_lines, y_lines) if legend_strip is None else _ocr_crop(legend_strip)
    if not crops and not require_ocr:
        return "not_found", {}
    entries = defaultdict(Counter)
    try:
        from tesserocr import PSM

        letters = "".join(sorted({char for code in codes for char in code if char.isascii() and char.isalpha()}))
        whitelist = letters.upper() + letters.lower() + "0123456789:=xX()-_ "
        with open_english_ocr() as ocr:
            if legend_strip is not None and crops:
                gray = np.asarray(Image.fromarray(legend_strip).convert("L"))
                dark, rows = _tile_rows(gray, float(np.median(np.diff(y_lines))))
                if rows:
                    return _read_tiles(ocr, gray, rows, dark, codes, legend_strip, swatches, unread,
                                       palette_rgb or {}, grid_evidence)
            for crop in crops:
                clean = _remove_swatch_boxes(crop)
                binary = clean.point(lambda value: 0 if value < 135 else 255)
                passes = ((crop, PSM.SINGLE_BLOCK, ""), (clean, PSM.SINGLE_BLOCK, ""),
                          (clean, PSM.SPARSE_TEXT, whitelist),
                          (binary, PSM.SINGLE_BLOCK, ""), (binary, PSM.SPARSE_TEXT, ""))
                for source, mode, characters in passes:
                    ocr.SetPageSegMode(mode)
                    ocr.SetVariable("tessedit_char_whitelist", characters)
                    ocr.SetImage(source)
                    for code, count in set(_legend_entries(ocr.GetUTF8Text(), codes)):
                        entries[code][count] += 1
    except (ImportError, OSError, RuntimeError) as exc:
        if require_ocr:
            raise OCRUnavailableError("识别服务的 OCR 不可用，请检查 tesserocr 和英文模型 eng.traineddata") from exc
        return "unavailable", {}

    counts = {}
    for code in sorted(entries):
        readings = entries[code].most_common(2)
        if len(readings) == 1 or readings[0][1] > readings[1][1]:
            counts[code] = readings[0][0]
    if grid_evidence is not None:
        grid_evidence.counts.update(counts)
    if len(counts) < len(entries):
        return "partial", counts
    return ("available" if counts else "not_found"), counts
