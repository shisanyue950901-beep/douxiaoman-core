"""用已知像素验证图纸转换与识别的命令行输出。"""

import base64
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from core.blind_test import BLIND_SAMPLES, DIRTY_SAMPLES, FINAL_BLIND_SAMPLES, SAMPLES, SECOND_BLIND_SAMPLES, render
from core.grid import GridDetectionError
from core.legend import _legend_entries
from core.palette import EXAMPLE_PALETTE
from core.recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT, recognize_pattern
from core.server import RecognitionHandler


class CoreCommandTests(unittest.TestCase):
    def setUp(self):
        core = Path(__file__).resolve().parent
        directory = TemporaryDirectory(dir=core)
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.root = core.parent

    def _palette(self, colors):
        path = self.directory / "palette.json"
        path.write_text(json.dumps({
            "name": "测试色卡",
            "colors": [{"code": code, "rgb": rgb} for code, rgb in colors.items()],
        }), encoding="utf-8")
        return str(path)

    def _run(self, command, image, *arguments):
        path = self.directory / "input.png"
        image.save(path)
        return subprocess.run([sys.executable, "-B", "-m", "core", command, str(path), *arguments],
                              cwd=self.root, capture_output=True, text=True)

    def test_photo_centers_crop_and_counts_52_by_52(self):
        image = Image.new("RGBA", (156, 104), (0, 255, 0, 255))
        draw = ImageDraw.Draw(image)
        draw.rectangle((26, 0, 77, 103), fill=(200, 0, 0, 255))
        draw.rectangle((78, 0, 129, 103), fill=(0, 0, 0, 0))
        palette = self._palette({"红": (200, 0, 0), "白": (255, 255, 255), "绿": (0, 255, 0)})
        output_path = self.directory / "result.json"
        run = self._run("photo", image, "--size", "52x52", "--palette", palette, "--output", str(output_path))
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual((result["rows"], result["columns"]), (52, 52))
        self.assertEqual(result["counts"], {"红": 1352, "白": 1352})
        self.assertEqual(result["codes"], [["红"] * 26 + ["白"] * 26 for _ in range(52)])

    def test_recognize_returns_grid_and_one_based_review_coordinates(self):
        red, blue = (216, 48, 64), (56, 107, 191)
        palette = self._palette({"R7": red, "B6": blue})
        image = Image.new("RGB", (97, 78), "white")
        draw = ImageDraw.Draw(image)
        expected = [["R7", "B6", "R7", "B6"], ["B6", "R7", "R7", "B6"], ["R7", "B6", "B6", "R7"]]
        for row, codes in enumerate(expected):
            for column, code in enumerate(codes):
                x, y = 8 + 20 * column, 8 + 20 * row
                fill = (255, 170, 174) if (row, column) == (1, 2) else {"R7": red, "B6": blue}[code]
                draw.rectangle((x + 1, y + 1, x + 19, y + 19), fill=fill)
        for x in range(8, 89, 20):
            draw.line((x, 8, x, 68), fill="black")
        for y in range(8, 69, 20):
            draw.line((8, y, 88, y), fill="black")

        run = self._run("recognize", image, "--palette", palette, "--threshold", "0.70")
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual((result["rows"], result["columns"]), (3, 4))
        self.assertEqual(result["codes"], expected)
        self.assertEqual(result["counts"], {"R7": 6, "B6": 6})
        self.assertEqual(result["x_lines"], [8, 28, 48, 68, 88])
        self.assertEqual(result["y_lines"], [8, 28, 48, 68])
        self.assertEqual(result["confidence"][0], [1, 1, 1, 1])
        confidence = result["confidence"][1][2]
        self.assertLess(confidence, 0.70)
        self.assertEqual(result["low_confidence"], [
            {"row": 2, "column": 3, "code": "R7", "confidence": confidence},
        ])
        self.assertEqual(result["suspicious_cells"], [
            {"row": 2, "column": 3, "code": "R7", "confidence": confidence,
             "candidate_codes": ["R7", "B6"], "reasons": ["low_visual_confidence"]},
        ])
        self.assertEqual(result["legend"], {"status": "not_found", "counts": {}, "inconsistent_codes": []})
        self.assertEqual(result["color_stats"], [
            {"code": "B6", "recognized": 6, "legend": None, "delta": None},
            {"code": "R7", "recognized": 6, "legend": None, "delta": None},
        ])

    def test_recognize_reports_missing_grid(self):
        run = self._run("recognize", Image.new("RGB", (100, 100), "white"))
        self.assertEqual(run.returncode, 2)
        self.assertEqual(run.stdout, "")
        self.assertIn("缺少足够的等距网格线", run.stderr)

    def test_recognize_mard_with_local_anchors(self):
        image = Image.new("RGB", (97, 78), "white")
        draw = ImageDraw.Draw(image)
        expected = [["H7", "A1", "BLANK", "A1"], ["A1", "BLANK", "H7", "A1"],
                    ["H7", "A1", "A1", "BLANK"]]
        swatches = {"H7": (38, 34, 36), "A1": (250, 245, 205), "BLANK": (183, 162, 181)}
        for row, line in enumerate(expected):
            for col, code in enumerate(line):
                x, y = 8 + col * 20, 8 + row * 20
                draw.rectangle((x, y, x + 20, y + 20), fill=swatches[code])
        for x in range(8, 89, 20):
            draw.line((x, 8, x, 68), fill="black")
        for y in range(8, 69, 20):
            draw.line((8, y, 88, y), fill="black")

        path = self.directory / "anchors.json"
        path.write_text(json.dumps([{"row": 1, "column": 1, "code": "H7"},
                                    {"row": 1, "column": 3, "code": "BLANK"}]), encoding="utf-8")
        run = self._run("recognize", image, "--palette", "mard-221", "--anchors", str(path),
                        "--blank-code", "BLANK")
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["palette"], "MARD 221（社区参考）")
        self.assertEqual(result["codes"], expected)
        self.assertEqual(result["counts"], {"H7": 3, "A1": 6})

        path.write_text(json.dumps([{"row": 99, "column": 1, "code": "H7"}]), encoding="utf-8")
        run = self._run("recognize", image, "--palette", "mard-221", "--anchors", str(path))
        self.assertEqual(run.returncode, 2)
        self.assertIn("R99C1 超出网格", run.stderr)

    def test_printed_legend_flags_whole_missing_color_and_proposes_blank_cells(self):
        sample = DIRTY_SAMPLES[-1]
        image, truth = render(sample)
        colors = {swatch.code: swatch.rgb for swatch in EXAMPLE_PALETTE.colors} | {"BLANK": (255, 255, 255)}
        run = self._run("recognize", image, "--palette", self._palette(colors), "--blank-code", "BLANK")
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        if result["legend"]["status"] == "unavailable":
            self.skipTest("需要 tesserocr 和 eng.traineddata")
        code = sample.swatches[0]
        expected = {(row + 1, col + 1) for row, codes in enumerate(truth) for col, value in enumerate(codes)
                    if value == code}
        self.assertEqual(result["legend"]["counts"][code], 33)
        self.assertEqual(result["legend"]["inconsistent_codes"], [code])
        self.assertIn({"code": code, "recognized": 0, "legend": 33, "delta": -33}, result["color_stats"])
        self.assertNotIn("BLANK", result["counts"])
        hint, = result["missing_color_hints"]
        self.assertEqual((hint["code"], hint["missing_count"]), (code, 33))
        self.assertEqual({(cell["row"], cell["column"]) for cell in hint["candidate_cells"]}, expected)
        items = result["suspicious_cells"]
        order = [(cell["confidence"], cell["row"], cell["column"]) for cell in items]
        self.assertEqual(order, sorted(order))
        self.assertTrue(expected <= {(cell["row"], cell["column"]) for cell in items
                                    if "legend_mismatch" in cell["reasons"]})


class RecognitionTests(unittest.TestCase):
    def test_review_list_caps_results_but_preserves_threshold_total(self):
        image, _ = render(DIRTY_SAMPLES[1])
        result = recognize_pattern(image, confidence_threshold=1)
        flagged = sorted((score, row, column)
                         for row, line in enumerate(result.confidence, 1)
                         for column, score in enumerate(line, 1) if score < 1)
        self.assertGreater(len(flagged), DEFAULT_REVIEW_LIMIT)
        self.assertEqual(result.suspicious_total, len(flagged))
        self.assertEqual(result.review_limit, DEFAULT_REVIEW_LIMIT)
        self.assertEqual(result.confidence_threshold, 1)
        self.assertEqual([(cell.confidence, cell.row, cell.column) for cell in result.suspicious_cells],
                         flagged[:DEFAULT_REVIEW_LIMIT])
        self.assertEqual([(cell.confidence, cell.row, cell.column) for cell in result.low_confidence],
                         flagged[:DEFAULT_REVIEW_LIMIT])

    def test_rejects_cropped_cell_and_wrong_expected_size(self):
        image, _ = render(SAMPLES[0])
        cropped = image.crop((20, 0, image.width, image.height))
        with self.assertRaisesRegex(GridDetectionError, "裁切或边界漏检"):
            recognize_pattern(cropped)
        with self.assertRaisesRegex(GridDetectionError, "预期为 7×8"):
            recognize_pattern(image, expected_size=(7, 8))
        result = recognize_pattern(image, expected_size=(8, 8))
        self.assertEqual((result.columns, result.rows), (8, 8))

    def test_rejects_locally_shifted_grid(self):
        image, _ = render(SAMPLES[0])
        shifted = Image.new("RGB", (image.width + 6, image.height), SAMPLES[0].background)
        cut = image.height // 2
        shifted.paste(image.crop((0, 0, image.width, cut)), (0, 0))
        shifted.paste(image.crop((0, cut, image.width, image.height)), (6, cut))
        with self.assertRaises(GridDetectionError):
            recognize_pattern(shifted)

    def test_screenshot_border_does_not_break_compressed_grid(self):
        sample = FINAL_BLIND_SAMPLES[2]
        image, _ = render(sample)
        result = recognize_pattern(image)
        self.assertEqual((result.columns, result.rows), (sample.columns, sample.rows))

    @unittest.skipUnless(find_spec("cv2"), "需要 OpenCV")
    def test_perspective_with_side_legend_recovers_full_grid(self):
        for sample in (BLIND_SAMPLES[1], SECOND_BLIND_SAMPLES[0]):
            with self.subTest(sample=sample.name):
                image, truth = render(sample)
                result = recognize_pattern(image)
                self.assertEqual((result.columns, result.rows), (sample.columns, sample.rows))
                self.assertGreaterEqual(sum(a == b for actual, expected in zip(result.codes, truth)
                                            for a, b in zip(actual, expected)), 0.98 * truth.size)
                self.assertNotEqual(result.image_to_grid, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_ocr_parser_accepts_unique_alias_and_rejects_ambiguous_or_broken_counts(self):
        result = _legend_entries("Al: 125 B5x33 C3 17\nF13: 8&2 G6=52\nZ5: 6 $16 (0)",
                                 {"A1", "B5", "C3", "F13", "G6", "S16", "ZS", "25"})
        self.assertEqual(result, [("A1", 125), ("B5", 33), ("C3", 17), ("G6", 52), ("S16", 0)])

    def test_ocr_unavailable_preserves_grid_counts(self):
        sample = DIRTY_SAMPLES[4]
        image, truth = render(sample)
        import_module = __import__

        def import_without_ocr(name, *args, **kwargs):
            if name == "tesserocr":
                raise ImportError(name)
            return import_module(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_ocr):
            result = recognize_pattern(image)
        self.assertEqual(result.codes, truth.tolist())
        self.assertEqual(result.legend.status, "unavailable")
        self.assertEqual(result.legend.inconsistent_codes, [])
        self.assertTrue(all(stat.delta is None for stat in result.color_stats))

    def test_require_evidence_before_suggesting_coordinates(self):
        image, _ = render(SAMPLES[6])
        with patch("core.recognition.read_legend", return_value=("available", {"S14": 77, "S08": 2})):
            result = recognize_pattern(image, confidence_threshold=0)
        self.assertEqual(result.suspicious_cells, [])
        self.assertEqual(result.legend.inconsistent_codes, ["S08"])
        hint, = result.missing_color_hints
        self.assertEqual((hint.code, hint.missing_count, hint.candidate_cells), ("S08", 2, []))

    def test_blank_code_must_belong_to_palette(self):
        with self.assertRaisesRegex(ValueError, "空白色号必须在所用色卡中"):
            recognize_pattern(Image.new("RGB", (100, 100)), blank_code="BLANK")


class RecognitionHTTPTests(unittest.TestCase):
    def setUp(self):
        handler = partial(RecognitionHandler, palette=EXAMPLE_PALETTE, blank_code=None, allow_origin=None)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.address = server.server_address

    def _request(self, method, path, body=None, mime=None):
        connection = HTTPConnection(*self.address, timeout=10)
        try:
            headers = {"Content-Type": mime} if mime else {}
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    @staticmethod
    def _png(image):
        with BytesIO() as stream:
            image.save(stream, "PNG")
            return stream.getvalue()

    def test_http_recognition_matches_python_and_accepts_browser_upload(self):
        status, health = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health, {"status": "ok", "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
                                  "review_limit": DEFAULT_REVIEW_LIMIT})
        image, _ = render(SAMPLES[0])
        png = self._png(image)
        expected = recognize_pattern(image).to_payload(EXAMPLE_PALETTE)
        self.assertEqual(self._request("POST", "/core/recognize", png, "image/png"), (200, expected))
        browser_body = json.dumps({
            "image": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
            "columns": 52,
            "rows": 52,
            "mode": "recognize",
        })
        self.assertEqual(self._request("POST", "/core/recognize", browser_body, "application/json"), (200, expected))
        form = (b'--test\r\nContent-Disposition: form-data; name="image"; filename="grid.png"\r\n'
                b'Content-Type: image/png\r\n\r\n' + png + b'\r\n--test--\r\n')
        self.assertEqual(self._request("POST", "/recognize", form, "multipart/form-data; boundary=test"),
                         (200, expected))
        status, error = self._request("POST", "/core/recognize?expected_columns=9&expected_rows=8", png, "image/png")
        self.assertEqual((status, error["error"]["code"]), (422, "grid_detection_failed"))

    def test_http_grid_and_decode_errors_have_explicit_status(self):
        blank = self._png(Image.new("RGB", (100, 100), "white"))
        for data, status, code in ((blank, 422, "grid_detection_failed"), (b"broken", 400, "invalid_image")):
            with self.subTest(code=code):
                actual_status, payload = self._request("POST", "/core/recognize", data, "image/png")
                self.assertEqual(actual_status, status)
                self.assertEqual(payload["status"], "error")
                self.assertEqual(payload["error"]["code"], code)
                self.assertNotIn("codes", payload)

    def test_http_returns_503_when_ocr_cannot_start_even_without_a_legend(self):
        image, _ = render(SAMPLES[0])
        with patch("core.legend.open_english_ocr", side_effect=RuntimeError("missing English model")):
            status, payload = self._request("POST", "/core/recognize", self._png(image), "image/png")
        self.assertEqual(status, 503)
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["error"]["code"], "ocr_unavailable")
        self.assertIn("eng.traineddata", payload["error"]["message"])


if __name__ == "__main__":
    unittest.main()
