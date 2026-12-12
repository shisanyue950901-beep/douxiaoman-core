"""Check the evidence needed for a second reading, independent of the real-image labels."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from core import cell_ocr, legend
from core.palette import Palette, Swatch


class PeerReadingTests(unittest.TestCase):
    def setUp(self):
        self.colors = np.full((1, 9, 3), 80.0)
        ink = np.zeros((24, 48), dtype=np.uint8)
        ink[3:21, 3:12] = 220
        ink[3:21, 31:45] = 220
        self.labels = [cell_ocr._Label(list(range(i, i + 3)), ink, ink, None) for i in range(0, 9, 3)]
        self.codes = {"Q5": "Q5", "Q9": "Q9"}

    def recover(self, votes, seeds):
        return cell_ocr._peer_readings(cv, self.labels, self.colors, votes, {}, self.codes, seeds, seeds)

    def test_needs_local_print_and_does_not_chain(self):
        self.colors[0, 3:6] += 10
        self.colors[0, 6:] += 20
        votes = [[], [("QS", 20)], [("QS", 20)]]
        self.assertEqual(self.recover(votes, {0: "Q5"}), {1: "Q5"})
        self.assertEqual(self.recover([[], [], []], {0: "Q5"}), {})

    def test_peer_conflict_wrong_shape_or_strong_local_rival_blocks_transfer(self):
        votes = [[], [("Q5", 0)], []]
        self.assertEqual(self.recover(votes, {0: "Q5", 2: "Q9"}), {})
        self.assertEqual(self.recover([[], [("Q5", 0), ("Q9", 91)], []], {0: "Q5"}), {})
        self.labels[1].ink = 255 - self.labels[1].ink
        self.assertEqual(self.recover(votes, {0: "Q5"}), {})

    def test_missing_digit_needs_visible_gaps_and_legend_support(self):
        codes = {"Q9": "Q9", "Q91": "Q91"}
        palette = Palette("test", (Swatch("Q91", (80, 80, 80)), Swatch("Q9", (20, 20, 20))))
        label = self.labels[0]
        label.visual = "Q91"

        def recover(listed):
            result = {0: "Q9"}
            cell_ocr._recover_small_print(cv, [label], self.colors, [[("Q9", 90)]], {}, codes,
                                          palette, listed, result)
            return result[0]

        self.assertEqual(recover({"Q91": 7}), "Q9")
        label.ink[3:21, 18:23] = 220
        self.assertEqual(recover({}), "Q9")
        self.assertEqual(recover({"Q91": 7}), "Q91")

    def test_isolated_label_needs_palette_swatch_and_printed_prefix(self):
        palette = Palette("test", (Swatch("Q9", (80, 80, 80)), Swatch("Q5", (10, 10, 10))))
        label = self.labels[0]
        label.cells = [1]
        label.visual = "Q9"

        def recover(swatch, text):
            result = {}
            label.swatch = swatch
            cell_ocr._recover_small_print(cv, [label], self.colors, [[(text, 30)]], {}, self.codes,
                                          palette, {"Q9": 2}, result)
            return result

        self.assertEqual(recover("Q5", "Q"), {})
        self.assertEqual(recover("Q9", "X"), {})
        self.assertEqual(recover("Q9", "Q"), {0: "Q9"})

    def test_suffix_requires_corroboration_and_cannot_overrule_an_exact_rival(self):
        palette = Palette("test", (Swatch("Q9", (80, 80, 80)), Swatch("Q5", (10, 10, 10))))
        label = self.labels[0]
        label.visual = "Q9"

        def recover(words):
            result = {}
            cell_ocr._recover_small_print(cv, [label], self.colors, [[(w, 30) for w in words]],
                                          {}, self.codes, palette, {"Q9": 4}, result)
            return result

        label.ink[:] = 0
        self.assertEqual(recover(["9"]), {})
        self.assertEqual(recover(["Q5", "9"]), {})
        self.assertEqual(recover(["Q", "9"]), {0: "Q9"})

    def test_extra_tile_does_not_change_primary_montage(self):
        rgb = np.full((10, 40, 3), 80, dtype=np.uint8)
        palette = Palette("test", (Swatch("Q9", (80, 80, 80)), Swatch("Q5", (10, 10, 10))))
        primary, extra = self.labels[:2]
        extra.cells = [3]
        extra.visual = extra.swatch = "Q9"
        extra.ink = primary.ink[:, :25]
        batches = []

        def labels(*args):
            args[-1].append(extra)
            return [primary]

        def read(ocr, tiles, **kwargs):
            if not tiles:
                return []
            batches.append([tile.shape[1] for tile in tiles])
            return [(0, ("Q5", 95) if len(batches) == 1 else ("Q", 30))]

        with (patch.object(cell_ocr, "_read_labels", side_effect=labels),
              patch.object(cell_ocr, "_read_tiles", side_effect=read),
              patch.object(legend, "open_english_ocr")):
            result, info = cell_ocr.read_cell_codes(
                rgb, rgb, np.arange(5) * 10, np.arange(2) * 10, np.eye(3), np.ones((1, 4), bool),
                set(self.codes), palette=palette, verified_counts={"Q9": 1}, require_ocr=True,
            )
        self.assertEqual(batches, [[48], [25]])
        self.assertEqual((info.batches, info.groups, info.accepted), (2, 2, 4))
        self.assertEqual(result, {(0, 0): "Q5", (0, 1): "Q5", (0, 2): "Q5", (0, 3): "Q9"})


class LegendEvidenceTests(unittest.TestCase):
    def test_templates_must_be_distinct_and_corroborated_by_ocr(self):
        ink = np.random.default_rng(13).integers(0, 256, (24, 180), dtype=np.uint8)
        boxes = [(18*i, 0, 18*i+18, 24) for i in range(10)]
        bank = [(str(i), width, vec) for i, (width, vec) in enumerate(legend._digit_shapes(ink, boxes))]
        number = boxes[1:3]
        self.assertEqual(legend._template_number(ink, number, bank), "12")
        self.assertIsNone(legend._template_number(ink, number, bank[:2]))
        ambiguous = bank + [("7", *bank[1][1:])]
        self.assertIsNone(legend._template_number(ink, number, ambiguous))
        with patch.object(legend, "_shape_votes", return_value={"72": [95, 94]}):
            self.assertIsNone(legend._matched_count(None, ink, number, bank))

    def test_bracketed_count_rejects_crop_disagreement_and_lost_digit(self):
        field = np.zeros((20, 60), np.uint8)
        with (patch.object(legend, "_field_shapes", return_value=(field, range(4))) as shapes,
              patch.object(legend, "_shape_votes", side_effect=[{"(12)": [93]*8}, {"(17)": [96]*9}]) as votes):
            self.assertIsNone(legend._bracketed_count(None, field, 35))
            shapes.return_value = field, range(5)
            votes.side_effect = [{"(12)": [93]*8}]
            self.assertIsNone(legend._bracketed_count(None, field, 35))

    def test_compact_field_requires_full_length_and_no_high_scoring_rival(self):
        field = np.zeros((18, 50), np.uint8)
        with (patch.object(legend, "_field_shapes", return_value=(field, range(3))),
              patch.object(legend, "_read_strokes", return_value=("21", 96)) as read):
            self.assertIsNone(legend._compact_count(None, field))
            read.side_effect = [("211", 90)]*11 + [("271", 85)]
            self.assertIsNone(legend._compact_count(None, field))
            read.side_effect = [("211", 90)]*12
            self.assertEqual(legend._compact_count(None, field), "211")
