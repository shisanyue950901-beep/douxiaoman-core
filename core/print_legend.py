"""Read regularly spaced, outlined swatches in the rectified page footer."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .legend import UnreadLegendSlot


@dataclass
class Field:
    row: int
    column: int
    rgb: np.ndarray
    label: np.ndarray
    number: np.ndarray
    horizontal: bool
    polarity: int


def _rectangles(cv, gray):
    # Estimate geometry from solid swatches. Very pale/dark ones can disappear
    # entirely in a binary mask, so don't use the contour count as a slot count.
    sets = []
    for mask in (gray < 224, gray > 68):
        mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((7, 11), np.uint8))
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv.boundingRect(contour)
            if (y > 4 and h >= 18 and 1.1 < w/h < 4.5 and 32 <= w <= .29 * gray.shape[1]
                    and cv.contourArea(contour) > .75*w*h):
                boxes.append((x, y, w, h))
        sets.append(boxes)
    return max(sets, key=len)


def _slots(cv, gray):
    boxes = _rectangles(cv, gray)
    if not 3 <= len(boxes) <= 512:
        return
    w, h = np.rint(np.median(np.array(boxes)[:, 2:], axis=0)).astype(int)
    boxes = [(x, y) for x, y, width, height in boxes if abs(width-w) < .12*w and abs(height-h) < .16*h]
    gaps = [x-u for x, y in boxes for u, v in boxes if abs(y-v) < .2*h and w*.98 <= x-u < w*1.45]
    if not gaps:
        return
    step = np.median(gaps)
    origin = min(x for x, y in boxes)
    columns = np.rint([(x-origin)/step for x, y in boxes])
    step, origin = np.polyfit(columns, [x for x, y in boxes], 1)
    if np.max(np.abs(columns * step + origin - [x for x, y in boxes])) > w*.08:
        return
    origin -= round(origin/step)*step
    if origin < -w*.08:
        origin += step
    groups = []
    for y in sorted(y for x, y in boxes):
        if not groups or y-groups[-1][0] > h*.2:
            groups.append([])
        groups[-1].append(y)
    for row, group in enumerate(groups, 1):
        y = round(np.median(group))
        for col, offset in enumerate(np.arange(origin, gray.shape[1]-w+3, step), 1):
            x = max(0, round(offset))
            # A missing rectangle needs its own central text. Extrapolation
            # must not invent swatches in unused columns of the last row.
            inner = gray[y+h//7:y+int(h*.81), x+w//9:x+w-w//9]
            if np.ptp(inner) >= 74:
                yield row, col, x, y, w, h


def _ink(cv, gray):
    if not gray.size:
        return np.zeros((0, 0), np.float32)
    delta = gray.astype(np.float32) - np.median(gray)
    if -delta.min() > delta.max():
        delta *= -1
    peak = np.percentile(delta, 99)
    if peak < 43:
        return np.zeros((0, 0), np.float32)
    # Isolated compression and watermark strokes cannot set the text bounds.
    ink = np.clip((delta/peak - .16)/.84, 0, 1)
    _, _, stats, _ = cv.connectedComponentsWithStats((ink > .34).astype(np.uint8))
    boxes = [(x, y, x+w, y+h) for x, y, w, h, area in stats[1:] if h >= 5 and area >= 7]
    if not boxes:
        return np.zeros((0, 0), np.float32)
    left, top = np.min(boxes, axis=0)[:2]
    right, bottom = np.max(boxes, axis=0)[2:]
    return ink[top:bottom, left:right]


def _fields(cv, rgb):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    for row, col, x, y, w, h in _slots(cv, gray):
        horizontal = w/h >= 2.8
        double = w/h < 1.75
        inset = max(3, round(h*.1))
        inner = rgb[y+inset:y+h-inset, x+inset:x+w-inset]
        fill = np.median(inner.reshape(-1, 3), axis=0)
        region = gray[y+inset:y+h-inset, x+inset:x+w-inset]
        polarity = 1 if np.percentile(region, 99) + np.percentile(region, 1) > 2*np.median(region) else -1
        if horizontal:
            both = _ink(cv, region)
            start, end = int(both.shape[1]*.24), int(both.shape[1]*.69)
            if end <= start:
                yield Field(row, col, fill, both, both, True, polarity)
                continue
            gaps = np.flatnonzero(both[:, start:end].max(axis=0) < .35)
            runs = np.split(gaps, np.flatnonzero(np.diff(gaps)>1)+1)
            gap = max(runs, key=len)
            mid = start + int(np.mean(gap)) if gap.size else (start+end)//2
            label, number = both[:, :mid], both[:, mid:]
        else:
            split = y+round(h*.49) if double else y+h-2
            lo, hi = x+w//6, x+w-w//6
            label = _ink(cv, gray[y+inset:split, lo:hi])
            top, bottom = (split, y+h-inset) if double else (y+h+1, y+h+round(h*.73))
            number = _ink(cv, gray[top:bottom, lo:hi])
        yield Field(row, col, fill, label, number, horizontal, polarity)


def _trim(ink):
    rows, cols = np.nonzero(ink > .36)
    if not len(rows):
        return ink[:0, :0]
    return ink[rows.min():rows.max()+1, cols.min():cols.max()+1]


def _vector(cv, ink):
    h, w = ink.shape
    small = cv.resize(ink, (36, 16), interpolation=cv.INTER_AREA)
    small = cv.GaussianBlur(small, (5, 3), .9).ravel()
    return small / max(.1, np.linalg.norm(small)), w/h


@lru_cache(maxsize=1)
def _fonts():
    fonts = [ImageFont.load_default(size=26)]
    for path in ("dejavu/DejaVuSans.ttf", "liberation/LiberationSans-Regular.ttf", "noto/NotoSans-Regular.ttf"):
        try:
            fonts.append(ImageFont.truetype("/usr/share/fonts/truetype/"+path, 26))
        except OSError:
            pass
    return fonts


@lru_cache(maxsize=4096)
def _render(text):
    import cv2 as cv
    refs = []
    for font in _fonts():
        mask = Image.new("L", (max(1, len(text))*32, 44))
        ImageDraw.Draw(mask).text((1, 1), text, font=font, fill=255)
        crop = _trim(np.asarray(mask, dtype=np.float32)/255)
        if crop.size:
            refs.append(_vector(cv, crop))
    return np.stack([v for v, ratio in refs]), np.array([ratio for v, ratio in refs])


def _similarity(text, vec, ratio):
    bank, aspects = _render(text)
    return float(np.max(bank @ vec - .30*abs(np.log(aspects/ratio))))


def _code(cv, ocr, field, codes, colors):
    ink = _trim(field.label)
    if min(ink.shape) < 6:
        return None
    vector, ratio = _vector(cv, ink)
    distances = np.linalg.norm(colors - field.rgb, axis=1)
    choices = []
    for i in np.argsort(distances)[:8]:
        if distances[i] > 48:
            continue
        similarity = _similarity(codes[i], vector, ratio)
        choices.append((similarity - distances[i]*.006, similarity, codes[i]))
    choices.sort(reverse=True)
    if len(choices) > 1 and choices[0][0] - choices[1][0] < .10:
        from tesserocr import PSM

        ocr.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        ocr.SetPageSegMode(PSM.SINGLE_LINE)
        _set_ink(cv, ocr, ink, 1.)
        read = ocr.GetUTF8Text().strip()
        for score, similarity, code in choices:
            if read == code and similarity > .77 and choices[0][0] - score < .10:
                return code
    if (choices and choices[0][1] > .69
            and (len(choices) == 1 or choices[0][0]-choices[1][0] > .022)):
        return choices[0][2]
    return None


def _read_number(cv, ocr, field):
    from tesserocr import PSM

    ink = _trim(field.number)
    if min(ink.shape) < 4:
        return None
    vector, ratio = _vector(cv, ink)
    ocr.SetVariable("tessedit_char_whitelist", "0123456789")
    readings = {}
    for mode, stretch in ((PSM.SINGLE_WORD, 1), (PSM.SINGLE_LINE, .87)):
        ocr.SetPageSegMode(mode)
        _set_ink(cv, ocr, ink, stretch)
        text = ocr.GetUTF8Text().strip()
        if re.fullmatch(r"[1-9][0-9]{0,5}", text):
            word = "("+text+")" if field.horizontal else text
            score = _similarity(word, vector, ratio)
            readings[text] = score
            if score > .90:
                return int(text)
    if readings and max(readings.values()) > .80:
        return int(max(readings, key=readings.get))
    return None


def _set_ink(cv, ocr, ink, stretch):
    im = cv.resize(ink, None, fx=3*stretch, fy=3, interpolation=cv.INTER_CUBIC)
    src = 255-np.clip(im * 255, 0, 255).astype(np.uint8)
    ocr.SetImage(Image.fromarray(np.pad(src, 12, constant_values=255)))


@dataclass
class Footer:
    counts: dict[str, int]
    unread: list[UnreadLegendSlot]
    labels: dict[str, Field]

    def complete(self, size):
        return (bool(self.labels) and not self.unread and self.counts.keys() == self.labels.keys()
                and sum(self.counts.values()) == size)


def read_footer(cv, ocr, rgb, palette, compact=False):
    """Pair within each slot. Never infer a printed quantity from the grid."""
    swatches = {s.code: s.rgb for s in palette.colors if re.fullmatch(r"[A-Z][0-9]{1,3}", s.code)}
    if not swatches or not rgb.size:
        return None
    codes, colors = list(swatches), np.asarray(list(swatches.values()))
    fields = list(_compact_fields(cv, rgb) if compact else _fields(cv, rgb))
    if not 3 <= len(fields) <= len(codes):
        return None
    decode = _compact_code if compact else _code
    readings = [decode(cv, ocr, field, codes, colors) for field in fields]
    frequency = Counter(readings)
    result = Footer({}, [], {})
    for field, code in zip(fields, readings):
        if frequency[code] > 1:
            code = None
        if code is not None:
            result.labels[code] = field
            number = _read_number(cv, ocr, field)
            if number is not None:
                result.counts[code] = number
                continue
        result.unread.append(UnreadLegendSlot(field.row, field.column, code))
    return result if len(result.labels) >= .7 * len(fields) else None


def _compact_fields(cv, rgb):
    """Split outlined code/count pairs or square swatches on an indexed sheet."""
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    mask = cv.morphologyEx((gray < 215).astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    groups = []
    for box in sorted(map(cv.boundingRect, contours), key=lambda b: b[1]):
        x, y, w, h = box
        if h < 15 or w > gray.shape[1] / 4 or not (.85 < w/h < 1.15 or 2.9 < w/h < 3.9):
            continue
        if not groups or y - groups[-1][0][1] > h * .25:
            groups.append([])
        groups[-1].append(box)
    for row, boxes in enumerate(groups, 1):
        if len(boxes) < 3:
            continue
        w, h = np.rint(np.median(boxes, axis=0)[2:]).astype(int)
        square = w/h < 1.15
        if square:
            # Fit the slot pitch across touching swatches, retaining the gap
            # for the code and quantity of each individual square.
            lefts = np.sort([b[0] for b in boxes])
            gaps = np.diff(lefts)
            steps = gaps[(gaps > w*.96) & (gaps < w*1.3)]
            if len(steps) < 2:
                continue
            indices = np.rint((lefts-lefts[0])/np.median(steps))
            step, start = np.polyfit(indices, lefts, 1)
            if np.max(abs(start+indices*step-lefts)) > 3:
                continue
            boxes = [(round(start+i*step), round(np.median(boxes, axis=0)[1]), w, h)
                     for i in range(int(indices.max())+1)]
        for column, (x, y, w, h) in enumerate(sorted(boxes), 1):
            if square:
                tile = rgb[y+5:y+h-5, x+4:x+w-4]
                number = gray[y+h+1:y+h+round(h*.6), x:x+w]
            else:
                mid = x + round(.44*w)
                tile = rgb[y+2:y+h-2, x+2:mid-2]
                number = gray[y+2:y+h-2, mid+2:x+w-2]
            if not tile.size:
                continue
            label = cv.cvtColor(tile, cv.COLOR_RGB2GRAY)
            fill = np.median(tile.reshape(-1, 3), axis=0)
            polarity = 1 if label.max()+float(label.min()) > 2*np.median(label) else -1
            ink = _ink(cv, label)
            if not ink.size and np.ptp(label) >= 30:
                # Dark ink on a saturated swatch can have very little luma
                # contrast. Normalize the label only, never the quantity.
                ink = _ink(cv, cv.normalize(label, None, 0, 255, cv.NORM_MINMAX))
            yield Field(row, column, fill, ink, _ink(cv, number), False, polarity)


def _compact_code(cv, ocr, field, codes, colors):
    from tesserocr import PSM

    ink = _trim(field.label)
    if min(ink.shape) < 5:
        return None
    vector, ratio = _vector(cv, ink)
    visual = _code(cv, ocr, field, codes, colors)
    ocr.SetVariable("tessedit_char_whitelist", "".join(sorted(set("".join(codes)))))
    ocr.SetPageSegMode(PSM.SINGLE_LINE)
    readings = Counter()
    for stretch in (1, 1.22, .8):
        _set_ink(cv, ocr, ink, stretch)
        text = ocr.GetUTF8Text().strip()
        if (text in codes and _similarity(text, vector, ratio) > .70
                and np.linalg.norm(colors[codes.index(text)]-field.rgb) < 85):
            readings[text] += 1
    if len(readings) == 1:
        return next(iter(readings))
    if readings:
        best, count = readings.most_common(1)[0]
        if count >= 2 and all(other == best or _similarity(best, vector, ratio) >
                              _similarity(other, vector, ratio) + .04 for other in readings):
            return best
    return visual if not readings or visual in readings else None
