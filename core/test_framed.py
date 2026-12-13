"""Checks on already revealed development images and independent negative controls."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from core.framed_grid import framed_grid
from core.grid import GridDetectionError
from core.legend import UnreadLegendSlot
from core.palette import load_palette
from core.print_legend import Footer
from core.recognition import recognize_pattern
from core.screenshot import prepare_screenshot


DEV = Path(__file__).resolve().parents[1] / "docs" / "盲测样本"


class FramedTests(unittest.TestCase):
    def test_reject_conflicting_spacing(self):
        # A continuous frame and a valid period on each axis are insufficient.
        rgb = np.full((500, 500, 3), 255, np.uint8)
        for x in range(50, 451, 20):
            cv.line(rgb, (x, 50), (x, 450), (0, 0, 0))
        for y in range(50, 451, 10):
            cv.line(rgb, (50, y), (450, y), (0, 0, 0))
        with self.assertRaises(GridDetectionError):
            framed_grid(cv, rgb)

    def test_four_previously_wrong_sizes(self):
        for name in ("N03", "N07", "N12", "N15"):
            with self.subTest(name=name), Image.open(DEV / (name + ".jpg")) as image:
                truth = json.loads((DEV / (name + ".json")).read_text())
                page = prepare_screenshot(np.asarray(image))
                self.assertEqual((len(page.x_lines)-1, len(page.y_lines)-1),
                                 (truth["columns"], truth["rows"]))

    def test_dense_text_and_legend_only_candidates(self):
        with Image.open(DEV / "N21.jpg") as image:
            result = recognize_pattern(image, load_palette("mard-221"), require_ocr=True, confidence_threshold=1)
        truth = json.loads((DEV / "N21.json").read_text())
        self.assertEqual(result.legend.counts, truth["counts"])
        self.assertGreater(np.mean(np.asarray(result.codes) == truth["codes"]), .98)
        for cell in result.suspicious_cells:
            self.assertLessEqual(set(cell.candidate_codes), set(truth["counts"]))

    def test_blank_and_white_are_separate(self):
        with Image.open(DEV / "N03.jpg") as image:
            result = recognize_pattern(image, load_palette("mard-221"), require_ocr=True)
        truth = json.loads((DEV / "N03.json").read_text())
        self.assertIsNone(result.codes[0][0])
        self.assertNotIn(None, result.counts)
        self.assertEqual(result.counts["H2"], truth["counts"]["H2"])
        self.assertEqual(sum(result.counts.values()), sum(truth["counts"].values()))

    def test_partial_legend_does_not_eliminate_missing_color(self):
        from core.print_legend import read_footer

        def partial(*args, **kwargs):
            footer = read_footer(*args, **kwargs)
            code = max(footer.counts, key=footer.counts.get)
            slot = footer.labels.pop(code)
            del footer.counts[code]
            footer.unread.append(UnreadLegendSlot(slot.row, slot.column, None))
            return footer

        with patch("core.dense_cells.read_footer", side_effect=partial), Image.open(DEV / "N01.jpg") as image:
            result = recognize_pattern(image, load_palette("mard-221"), require_ocr=True)
        truth = json.loads((DEV / "N01.json").read_text())
        missing = max(truth["counts"], key=truth["counts"].get)
        self.assertEqual(result.legend.status, "partial")
        self.assertNotIn(missing, result.legend.counts)
        self.assertGreater(result.counts[missing], .9 * truth["counts"][missing])

    def test_closed_legend_needs_slots_and_total(self):
        footer = Footer({"A1": 3}, [], {"A1": None})
        self.assertFalse(footer.complete(4))
        self.assertTrue(footer.complete(3))
        footer.unread.append(UnreadLegendSlot(1, 2, None))
        self.assertFalse(footer.complete(3))

    def test_numbered_rim_excluded_and_one_axis_conflict_rejected(self):
        from core.numbered_grid import strip_scales
        from PIL import ImageDraw, ImageFont
        n, pitch = 22, 32
        lines = np.arange(n+1) * pitch
        image = Image.new("RGB", (n*pitch+1, n*pitch+1), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=15)
        for i in range(1, n-1):
            for edge in (0, n-1):
                draw.text(((i+.5)*pitch, (edge+.5)*pitch), str(i), "black", font, anchor="mm")
        with self.assertRaises(GridDetectionError):
            strip_scales(np.asarray(image), lines, lines)
        for i in range(1, n-1):
            for edge in (0, n-1):
                draw.text(((edge+.5)*pitch, (i+.5)*pitch), str(i), "black", font, anchor="mm")
        for axis in strip_scales(np.asarray(image), lines, lines):
            np.testing.assert_equal(axis, lines[1:-1])
