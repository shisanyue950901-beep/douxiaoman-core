"""回归手机查看器黑边、原图坐标和图例识别。"""

from importlib.util import find_spec
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.cell_ocr import CellOCR
from core.palette import load_palette
from core.recognition import recognize_pattern
from core.screenshot import prepare_screenshot


def _phone_view(columns, rows, pitch, left, top, *, with_legend, unread_count=None):
    palette = load_palette("mard-221")
    codes = ("A7", "B15", "F19")
    swatches = {color.code: color.rgb for color in palette.colors if color.code in codes}
    width = columns * pitch + left + 33
    right, bottom = left + columns * pitch, top + rows * pitch
    image = Image.new("RGB", (width, bottom + 222), (12, 12, 12))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.text((width // 2, 26), "H7: 999  4/6", fill="white", font=font, anchor="mt")
    draw.rectangle((0, top - 46, width, bottom + 92), fill="white")
    draw.text((left, top - 32), "G6: 777", fill="black", font=font)
    truth = []
    for row in range(rows):
        truth.append([])
        for column in range(columns):
            code = codes[(row // 3 + column // 5) % len(codes)]
            truth[-1].append(code)
            x, y = left + column * pitch, top + row * pitch
            draw.rectangle((x, y, x + pitch, y + pitch), fill=swatches[code])
    for x in range(left, right + 1, pitch):
        draw.line((x, top, x, bottom), fill="black")
    for y in range(top, bottom + 1, pitch):
        draw.line((left, y, right, y), fill="black")

    listed = {"A7": 41, "B15": 61, "F19": 23}
    if with_legend:
        for index, (code, count) in enumerate(listed.items()):
            x, y = left + 70 * index, bottom + 27
            draw.rounded_rectangle((x, y, x + 63, y + 32), radius=6, fill=swatches[code])
            draw.text((x + 31, y + 16), code, font=font, fill="white" if code == "B15" else "black", anchor="mm")
            if code != unread_count:
                draw.text((x + 31, y + 40), str(count), font=font, fill="black", anchor="mm")
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=83)
    return Image.open(buffer), palette, truth, listed


@unittest.skipUnless(find_spec("cv2"), "需要 OpenCV")
class ScreenshotTests(unittest.TestCase):
    def test_isolates_grid_and_footer_at_different_sizes_and_offsets(self):
        for case in ((21, 16, 20, 27, 135), (25, 19, 17, 55, 169)):
            with self.subTest(case=case):
                columns, rows, pitch, left, top = case
                image, palette, truth, listed = _phone_view(*case, with_legend=True)
                screen = prepare_screenshot(np.asarray(image))
                self.assertIsNotNone(screen)
                result = recognize_pattern(image, palette)
                self.assertEqual((result.columns, result.rows), (columns, rows))
                self.assertEqual(result.codes, truth)
                self.assertAlmostEqual(result.x_lines[0] - result.image_to_grid[0][2], left, delta=2)
                self.assertAlmostEqual(result.y_lines[-1] - result.image_to_grid[1][2], top + rows * pitch, delta=2)
                if result.legend.status == "unavailable":
                    self.skipTest("需要 tesserocr 和 eng.traineddata")
                self.assertEqual(result.legend.counts, listed)
                for stat in result.color_stats:
                    self.assertEqual(stat.legend, listed[stat.code])
                    self.assertEqual(stat.delta, stat.recognized - stat.legend)

    def test_title_is_excluded_when_no_legend_is_present(self):
        image, palette, truth, _ = _phone_view(21, 16, 20, 27, 135, with_legend=False)
        result = recognize_pattern(image, palette)
        self.assertEqual(result.codes, truth)
        self.assertEqual((result.legend.status, result.legend.counts), ("not_found", {}))
        self.assertTrue(all(stat.legend is None and stat.delta is None for stat in result.color_stats))

    def test_partial_legend_reconciles_deleted_color_and_marks_unread_count(self):
        image, palette, truth, listed = _phone_view(21, 16, 20, 27, 135, with_legend=True, unread_count="F19")
        deleted = {"A7", "F19"}
        replacements = {(row, col): "B15" for row, line in enumerate(truth) for col, code in enumerate(line)
                        if code in deleted}
        with patch("core.recognition.read_cell_codes", return_value=(replacements, CellOCR("available"))):
            result = recognize_pattern(image, palette)
        if result.legend.status == "unavailable":
            self.skipTest("需要 tesserocr 和 eng.traineddata")
        payload = result.to_payload(palette)
        self.assertEqual(payload["counts"], {"B15": 21 * 16})
        self.assertEqual(payload["legend"], {
            "status": "partial", "counts": {"A7": listed["A7"], "B15": listed["B15"]},
            "inconsistent_codes": ["A7", "B15"],
            "unread_slots": [{"row": 1, "column": 3, "code": "F19", "status": "not_found"}],
        })
        self.assertEqual(payload["color_stats"], [
            {"code": "A7", "recognized": 0, "legend": 41, "delta": -41},
            {"code": "B15", "recognized": 336, "legend": 61, "delta": 275},
            {"code": "F19", "recognized": 0, "legend": None, "delta": None},
        ])
        hint, = payload["missing_color_hints"]
        self.assertEqual((hint["code"], hint["missing_count"]), ("A7", 41))
