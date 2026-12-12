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


def _legend_crops(rgb: np.ndarray, x_lines: np.ndarray, y_lines: np.ndarray) -> list[Image.Image]:
    x0, x1 = round(x_lines[0]), round(x_lines[-1])
    y0, y1 = round(y_lines[0]), round(y_lines[-1])
    regions = (rgb[y1 + 2:], rgb[:max(0, y0 - 1)], rgb[max(0, y0):y1 + 1, x1 + 2:],
               rgb[max(0, y0):y1 + 1, :max(0, x0 - 1)])
    crops = []
    for region in regions:
        h, w = region.shape[:2]
        if min(h, w) < 16 or max(h, w) < 34:
            continue
        gray = Image.fromarray(region).convert("L")
        values = np.asarray(gray)
        if np.count_nonzero(np.abs(values.astype(np.int16) - int(np.median(values))) > 32) < 22:
            continue
        # 驱动 OCR 的仅是网格外真实像素。留白边缘和格内标签不参与图例解析。
        factor = min(2, 2400 / max(h, w))
        scaled = gray.resize((round(w * factor), round(h * factor)), Image.Resampling.LANCZOS)
        crops.append(ImageOps.expand(scaled, border=12, fill=255))
    return crops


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
                codes: set[str], *, require_ocr: bool = False) -> tuple[str, dict[str, int]]:
    crops = _legend_crops(rgb, x_lines, y_lines)
    if not crops and not require_ocr:
        return "not_found", {}
    entries = defaultdict(Counter)
    try:
        from tesserocr import PSM

        letters = "".join(sorted({char for code in codes for char in code if char.isascii() and char.isalpha()}))
        whitelist = letters.upper() + letters.lower() + "0123456789:=xX()-_ "
        with open_english_ocr() as ocr:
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
