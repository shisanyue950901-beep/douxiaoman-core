from functools import partial
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.cell_ocr import _Label, _component_reading, _legend_matches, _resolve_split, _same_color_components, _trusted_reading
from core.legend import LegendSwatch, OCRUnavailableError
from core.palette import Palette, Swatch
from core.recognition import recognize_pattern


_PALETTE = Palette("格内 OCR 测试", (
    Swatch("A25", (232, 214, 112)),
    Swatch("G20", (42, 77, 100)),
    Swatch("BLANK", (255, 255, 255)),
))
_RGB = {swatch.code: swatch.rgb for swatch in _PALETTE.colors}


def _printed_grid():
    image = Image.new("RGB", (4 * 44 + 21, 3 * 44 + 21), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    for row in range(3):
        for column in range(4):
            x, y = 10 + column * 44, 10 + row * 44
            fill, code, ink = (
                ("A25", "G20", "black"), ("G20", "A25", "white"),
                ("BLANK", "A25", "black"), ("A25", "", "black"),
            )[column]
            draw.rectangle((x, y, x + 44, y + 44), outline=(80, 80, 80), fill=_RGB[fill])
            draw.text((x + 22, y + 23), code, anchor="mm", font=font, fill=ink)
    return image


class CellOCRTests(unittest.TestCase):
    def test_printed_codes_override_color_and_keep_explicit_blank(self):
        result = recognize_pattern(_printed_grid(), _PALETTE, blank_code="BLANK", review_limit=None, require_ocr=True)
        self.assertEqual(result.codes, [["G20", "A25", "BLANK", "A25"]] * 3)
        self.assertEqual(result.counts, {"A25": 6, "G20": 3})
        self.assertEqual(result.cell_ocr.status, "available")
        self.assertEqual(result.cell_ocr.accepted, 6)
        self.assertEqual(result.cell_ocr.conflicts, 6)
        self.assertLess(result.cell_ocr.groups, result.cell_ocr.candidates)
        conflicts = [cell for cell in result.suspicious_cells if "cell_ocr_conflict" in cell.reasons]
        self.assertEqual({(cell.row, cell.column) for cell in conflicts},
                         {(row, column) for row in range(1, 4) for column in (1, 2)})
        self.assertEqual(conflicts[0].candidate_codes[:2], ["G20", "A25"])

    def test_disagreement_and_low_confidence_cannot_override_color(self):
        lookup = {"A25": "A25", "G20": "G20"}
        self.assertIsNone(_trusted_reading([("A25", 95), ("G20", 90)], lookup))
        self.assertIsNone(_trusted_reading([("A25", 42), ("A25", 33)], lookup))
        self.assertIsNone(_trusted_reading([("A25", 78), ("A25", 0)], lookup))
        self.assertIsNone(_trusted_reading([("G21", 99)], lookup))
        self.assertIsNone(_trusted_reading([("G2O", 96), ("G2O", 91)], lookup))
        self.assertEqual(_trusted_reading([("G2O", 90), ("G20", 82)], lookup), "G20")

    def test_components_separate_equal_rgb_with_different_glyphs(self):
        colors = np.zeros((2, 3, 3))
        features = np.array([[[1, 0], [1, 0], [0, 1]], [[1, 0], [0, 1], [0, 1]]])
        eligible = np.array([[True, True, True], [False, True, True]])
        groups = _same_color_components(colors, features, eligible, 4.5, 0.55)
        self.assertCountEqual(list(groups), [[0, 1], [2, 4, 5]])

    def test_partial_legend_keeps_unknown_swatches_as_competitors(self):
        swatches = [LegendSwatch("A25", (230, 230, 230)), LegendSwatch(None, (224, 224, 224)),
                    LegendSwatch("G20", (60, 65, 65))]
        fills = np.array([[225, 225, 225], [231, 231, 231], [60, 65, 66]])
        self.assertEqual(_legend_matches(fills, swatches, {"A25", "G20"}), {1: "A25", 2: "G20"})
        label = _Label(list(range(8)), np.empty(0), np.empty(0), "A25")
        lookup = {"A25": "A25", "G20": "G20"}
        self.assertEqual(_component_reading([], lookup, label, {"A25": 8}, allow_swatch=True), "A25")
        self.assertIsNone(_component_reading([], lookup, label, {"A25": 7}, allow_swatch=True))
        self.assertEqual(_component_reading([("G20", 98)], lookup, label, {"A25": 8}, allow_swatch=True), "G20")

    def test_split_needs_evidence_from_the_whole_label(self):
        label = _Label(list(range(9)), np.empty(0), np.empty(0), None)
        lookup = {"B18": "B18", "C11": "C11", "C1": "C1"}
        self.assertIsNone(_resolve_split([("B18", 78)], ("C1", 98), lookup, label, {}))
        self.assertIsNone(_resolve_split([("C11", 62)], ("C1", 98), lookup, label, {}))
        self.assertEqual(_resolve_split([("CN", 75)], ("C11", 68), lookup, label, {}), "C11")

    def test_conflicts_are_counted_even_at_zero_threshold_and_with_a_capped_list(self):
        result = recognize_pattern(_printed_grid(), _PALETTE, 0, blank_code="BLANK", review_limit=1)
        self.assertEqual(result.suspicious_total, 6)
        self.assertEqual(len(result.suspicious_cells), 1)
        self.assertIn("cell_ocr_conflict", result.suspicious_cells[0].reasons)

    def test_ocr_failure_reports_stage_and_fallback_status(self):
        recognize = partial(recognize_pattern, _printed_grid(), _PALETTE, blank_code="BLANK")
        with patch("core.legend.open_english_ocr", side_effect=RuntimeError("model missing")):
            self.assertEqual(recognize().cell_ocr.status, "unavailable")
            with self.assertRaisesRegex(OCRUnavailableError, "格内色号 OCR .*eng.traineddata"):
                recognize(require_ocr=True)

    def test_engine_false_is_reported_as_unavailable(self):
        recognize = partial(recognize_pattern, _printed_grid(), _PALETTE, blank_code="BLANK")
        with (patch("core.legend.open_english_ocr") as open_ocr,
              patch("core.recognition.read_legend", return_value=("not_found", {}))):
            engine = open_ocr.return_value.__enter__.return_value
            engine.Recognize.return_value = False
            result = recognize()
            self.assertEqual(result.cell_ocr.status, "unavailable")
            self.assertEqual(result.cell_ocr.accepted, 0)
            self.assertEqual(result.codes, [["A25", "G20", "BLANK", "A25"]] * 3)
            with self.assertRaises(OCRUnavailableError) as error:
                recognize(require_ocr=True)
            self.assertIn("montage", str(error.exception.__cause__))

    def test_opencv_preprocessing_failure_is_reported_as_unavailable(self):
        with patch("core.cell_ocr._cell_patches", side_effect=cv2.error("remap failed")):
            result = recognize_pattern(_printed_grid(), _PALETTE, blank_code="BLANK")
            self.assertEqual(result.cell_ocr.status, "unavailable")
            with self.assertRaisesRegex(OCRUnavailableError, "格内色号 OCR") as error:
                recognize_pattern(_printed_grid(), _PALETTE, blank_code="BLANK", require_ocr=True)
            self.assertIn("remap failed", str(error.exception.__cause__))


if __name__ == "__main__":
    unittest.main()
