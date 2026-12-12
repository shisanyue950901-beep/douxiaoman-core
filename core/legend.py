"""从网格外的图例读取色号与颗数，仅接受色卡中的色号。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import re

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class Legend:
    status: str
    counts: dict[str, int]
    inconsistent_codes: list[str]


@dataclass(frozen=True)
class LegendSwatch:
    code: str | None
    rgb: tuple[int, int, int]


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
            fitted.append([(round(start + step * slot), y, w, min(h, height - y)) for slot in range(slots[-1] + 1)])
        candidates.append((sum(map(len, fitted)), dark, fitted))
    _, dark, rows = max(candidates, key=lambda item: item[0])
    return dark, rows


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
               units: bool = False) -> str | None:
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
    confirmed = [value for value, scores in votes.items() if len(scores) >= 2 and max(scores) >= 60
                 and (digit_count is None or len(value) == digit_count)]
    if len(confirmed) == 1 and digits and any(value != confirmed[0] and len(value) == digit_count and max(scores) >= 55
                                              for value, scores in votes.items()):
        return None
    return confirmed[0] if len(confirmed) == 1 else None


def _read_tiles(ocr, gray: np.ndarray, rows: list[list[tuple[int, int, int, int]]],
                dark: bool, codes: set[str], rgb: np.ndarray,
                swatches: list[LegendSwatch] | None) -> tuple[str, dict[str, int]]:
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

    readings = defaultdict(set)
    for row in rows:
        for x, y, w, h in row:
            if w >= 3 * h:
                line = _tile_ink(gray[y + round(h * 0.14):y + round(h * 0.86), x:x + w - 2])
                _, boxes = _glyphs(line)
                if len(boxes) < 2:
                    continue
                starts = [left for left, _, _, _ in boxes]
                ends = [left + width for left, _, width, _ in boxes]
                gaps = np.asarray(starts[1:]) - ends[:-1]
                text_height = np.median([box[3] for box in boxes])
                breaks = np.flatnonzero(gaps > text_height)
                if not len(breaks):
                    continue
                end_of_code = breaks[0]
                later_breaks = np.flatnonzero(gaps[end_of_code + 1:] > 0.7 * text_height)
                end_count = ends[end_of_code + 1 + later_breaks[0]] if len(later_breaks) else line.shape[1]
                code_ink = line[:, :ends[end_of_code] + 3]
                count_ink = line[:, starts[end_of_code + 1] - 2:end_count + 2]
            else:
                dx = max(2, round(w * 0.08))
                split = round(h * 0.52) if dark else h
                start = y + 1 if dark else y + round(h * 0.20)
                after = y + round(h * 0.93) if dark else y + h + round(h * 0.58)
                code_ink = _tile_ink(gray[start:y + split - 1, x + dx:x + w - dx])
                count_ink = _tile_ink(gray[y + split:after, x + dx:x + w - dx])
            code = _tile_text(ocr, code_ink, letters + digits, code_value)
            if swatches is not None:
                # The lower half of a dark-theme tile contains the count on a different fill.
                top, bottom = y + round(0.13 * h), y + round((0.48 if dark else 0.85) * h)
                left, right = max(0, x + round(0.11 * w)), x + round(0.89 * w)
                fill = rgb[top:bottom, left:right]
                if fill.size:
                    rgb_fill = tuple(np.rint(np.median(fill, axis=(0, 1))).astype(int).tolist())
                    swatches.append(LegendSwatch(code, rgb_fill))
            if code is None:
                continue
            count = _tile_text(ocr, count_ink, digits + "()", count_value, digits=w < 3 * h,
                               units=not dark and w < 3 * h)
            if count is not None:
                readings[code].add(int(count))
    counts = {code: next(iter(values)) for code, values in readings.items() if len(values) == 1}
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
                swatches: list[LegendSwatch] | None = None) -> tuple[str, dict[str, int]]:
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
                    return _read_tiles(ocr, gray, rows, dark, codes, legend_strip, swatches)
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
    if len(counts) < len(entries):
        return "partial", counts
    return ("available" if counts else "not_found"), counts
