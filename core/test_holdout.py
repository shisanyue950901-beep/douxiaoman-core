"""Exercise the offline scorer on tiny hand-written data, without running recognition."""
import unittest

from core.holdout.score import score


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.label = dict(columns=2, rows=2, colors=2, seed=1, kind="截图", level=0, style="横排括号",
                          pitch=10, jpeg=92, codes=[["A1", "B1"], ["A1", None]], counts={"A1": 2, "B1": 1},
                          grid_to_image=[[10, 0, 100], [0, 10, 90], [0, 0, 1]])
        self.result = dict(columns=2, rows=2, codes=[["A1", "B1"], ["A1", "H2"]], blank_code=None,
                           model_version="core-review-v6", x_lines=[0, 10, 20], y_lines=[0, 10, 20],
                           image_to_grid=[[1, 0, -100], [0, 1, -90], [0, 0, 1]],
                           confidence=[[.9, .5], [.6, .7]], confidence_threshold=.7,
                           legend={"counts": {"A1": 2, "B1": 1}})

    def measure(self, status=200):
        return score("test", self.label, dict(status=status, seconds=1,
                                              payload=self.result if status == 200 else {}))

    def test_blank_has_no_beads_but_still_gets_scored(self):
        row = self.measure()
        self.assertEqual((row["hit"], row["cells"], row["wrong_blank"], row["unflagged"]), (3, 4, 1, 1))
        self.assertEqual((row["pairs"], row["colors"]), (2, 2))

    def test_422_keeps_all_denominators(self):
        row = self.measure(422)
        self.assertEqual((row["grid"], row["hit"], row["cells"], row["pairs"], row["colors"]),
                         ("拒识", 0, 4, 0, 2))

    def test_bad_size_has_no_cell_credit(self):
        self.result.update(rows=1, codes=[["A1", "B1"]])
        row = self.measure()
        self.assertEqual((row["grid"], row["hit"], row["pairs"]), ("错尺寸", 0, 2))

    def test_geometry_limits_apply_even_with_matching_dimensions(self):
        self.result["x_lines"] = [0, 10, 26]
        self.result["y_lines"] = [0, 10, 26]
        row = self.measure()
        self.assertEqual((row["grid"], row["hit"]), ("几何超限", 0))

    def test_wrong_legend_and_cell_codes(self):
        self.result.update(codes=[["A1", "A1"], ["C2", "H2"]], legend={"counts": {"A1": 1, "C2": 1}})
        row = self.measure()
        self.assertEqual((row["wrong_blank"], row["wrong_listed"], row["wrong_unlisted"]), (1, 1, 1))
        self.assertEqual((row["pairs"], row["wrong_count"], row["missing"], row["extra"]), (0, 1, 1, 1))

    def test_inconsistent_truth_rejected(self):
        self.label["counts"]["A1"] += 1
        with self.assertRaises(ValueError):
            self.measure()
