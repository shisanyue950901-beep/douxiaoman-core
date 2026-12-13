"""形象图转换、色卡约束及 HTTP 校对页契约。"""

import base64
from collections import Counter
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.convert import (
    BLANK, SubjectNotFound, _align_portrait_grid, _refine_portrait_features,
    _sample, _skin_safe_mask, _subcell_detail, convert_image, parse_options,
)
from core.palette import EXAMPLE_PALETTE, _rgb_to_lab, load_palette
from core.server import RecognitionHandler


CARD = {c.code: c.rgb for c in load_palette("mard-221").colors}
REAL_SAMPLES = Path(__file__).resolve().parent.parent / "docs/真实样本"
HANFU_SAMPLE = REAL_SAMPLES / "2F200998-B2B5-4716-A96A-4FA3179DF9E2-photo-0B2A99BF-910D-43C8-BAA8-89F5499A11F7.jpg"
PORTRAIT_R2_SAMPLES = {
    "396EAA55": REAL_SAMPLES / "396EAA55-7247-4752-BAE0-0A95E15AFD09-photo-FDBA6F21-F869-499C-B7FA-32BB16DE646A.jpg",
    "5018DC73": REAL_SAMPLES / "5018DC73-8679-42A1-9463-DCC1B15F84B7-photo-B4C519E7-6DB1-4596-A561-E4C2F2C958A7.jpg",
    "FB4F8CDA": REAL_SAMPLES / "FB4F8CDA-42FF-4F17-A5A5-B04F4EE567F6-photo-09338282-9240-426A-8598-E7544BE3E229.jpg",
    "2A2F2365": REAL_SAMPLES / "2A2F2365-32A5-4762-9E19-BEE82F206C69-photo-A5742538-CA2F-441C-9DD9-93551F456FEC.jpg",
}


class ConvertTests(unittest.TestCase):
    def check_counts(self, result):
        matrix = result["codes"]
        self.assertEqual(len(matrix), result["rows"])
        self.assertTrue(all(len(row) == result["columns"] for row in matrix))
        counts = Counter(c for row in matrix for c in row if c != result["blank_code"])
        self.assertEqual(counts, result["counts"])
        self.assertEqual(counts, result["legend"]["counts"])
        self.assertEqual(result["legend"]["source"], "generated")
        self.assertEqual(result["color_count"], len(counts))
        self.assertEqual(result["total_beads"], sum(counts.values()))
        self.assertEqual(result["color_stats"], [dict(code=c, recognized=n, legend=n, delta=0)
                                                  for c, n in sorted(counts.items())])
        for code in counts:
            self.assertEqual(result["hex_map"][code], "#%02X%02X%02X" % CARD[code])
        self.assertLessEqual(len(counts), result["conversion"]["max_colors"])

    def test_full_card_and_caps(self):
        image = Image.new("RGB", (22, 10))
        image.putdata(list(CARD.values()))
        for cap in [1, 7, 16, 221]:
            with self.subTest(cap=cap):
                result = convert_image(image, size="22x10", background="keep", max_colors=cap, denoise=False)
                self.check_counts(result)
                self.assertEqual(result["total_beads"], 220)
                if cap == 221:
                    self.assertEqual([c for row in result["codes"] for c in row], list(CARD))

    def test_default_caps_use_short_side_and_respect_explicit_values(self):
        self.assertEqual(parse_options({})["max_colors"], 32)
        for size, limit in [(39, 16), ("40x78", 24), (52, 24), ("104x64", 24),
                            (65, 32), ("78", 32), (104, 32), (208, 32)]:
            with self.subTest(size=size):
                self.assertEqual(parse_options(dict(size=size))["max_colors"], limit)
                self.assertEqual(parse_options(dict(size=size, max_colors="13"))["max_colors"], 13)

    def test_downsample_preserves_small_saturated_accents_and_dark_line(self):
        image = Image.new("RGB", (160, 160), CARD["C18"])
        for x, code in [(22, "G5"), (62, "F19"), (102, "D6")]:
            image.paste(CARD[code], (x, 42, x + 6, 48))
        image.paste(CARD["G16"], (0, 80, 160, 160))
        image.paste(CARD["H7"], (64, 80, 68, 160))
        result = convert_image(image, size=16, background="keep", max_colors=6)
        self.check_counts(result)
        self.assertEqual(result["codes"][4][2:13:4], ["G5", "F19", "D6"])
        for row in result["codes"][8:]:
            self.assertLess(max(CARD[row[6]]), 100)
            self.assertEqual(row[5:8:2], ["G16", "G16"])

    def test_warm_gradient_keeps_distinct_light_and_dark_steps(self):
        image = Image.new("RGB", (240, 40))
        steps = "G1 G16 E14 G3 G2 F16 G9 G4 M13 G21 G14 G8".split()
        for i, code in enumerate(steps):
            image.paste(CARD[code], (20 * i, 0, 20 * i + 20, 40))
        result = convert_image(image, background="keep", size="48x8", max_colors=8)
        self.check_counts(result)
        row = result["codes"][2]
        self.assertEqual((row[0], row[-1]), ("G1", "G8"))
        self.assertGreaterEqual(len(set(row[:24])), 4)
        self.assertEqual(len(set(row)), 8)
        self.assertTrue(all(other == row for other in result["codes"]))

    def test_outline_wraps_attached_quarter_cell_stroke_without_covering_it(self):
        image = Image.new("RGBA", (128, 128), (0, 255, 0, 0))
        image.paste(CARD["F2"], (0, 0, 64, 128))
        image.paste(CARD["F2"], (64, 50, 128, 54))
        result = convert_image(image, size=10, max_colors=2, outline=True)
        self.check_counts(result)
        self.assertEqual(result["counts"], {"F2": 36, "H7": 30})
        self.assertEqual(result["codes"][4], ["H7"] + ["F2"] * 8 + ["H7"])
        self.assertEqual(result["codes"][3][5:], ["H7"] * 4 + [BLANK])

    def test_flat_matte_fringe_does_not_expand_subject_or_add_white_beads(self):
        image = Image.new("RGB", (128, 128), "white")
        fringe = tuple(round(c * 0.3 + 255 * 0.7) for c in CARD["C12"])
        image.paste(fringe, (15, 15, 113, 113))
        image.paste(CARD["C12"], (16, 16, 112, 112))
        result = convert_image(image, size=16)
        self.assertEqual(result["conversion"]["background_method"], "border")
        self.assertEqual(result["x_lines"][::16], [16, 112])
        self.assertEqual(result["counts"], {"C12": 256})

    def test_flat_border_preserves_enclosed_white_and_uses_original_coordinates(self):
        image = Image.new("RGB", (60, 50), "white")
        image.paste(CARD["A10"], (10, 5, 30, 45))
        image.paste("white", (15, 15, 25, 35))
        cut = convert_image(image, size=16, background="remove")
        self.check_counts(cut)
        self.assertEqual(cut["counts"], {"A10": 96, "H2": 32})
        self.assertEqual(cut["codes"][0], [BLANK] * 4 + ["A10"] * 8 + [BLANK] * 4)
        self.assertEqual([cut["x_lines"][i] for i in (4, 12)], [10, 30])
        self.assertEqual([cut["y_lines"][i] for i in (0, 16)], [5, 45])
        keep = convert_image(image, size="60x50", background="keep")
        self.assertEqual(keep["counts"], {"A10": 600, "H2": 2400})

    def test_grabcut_on_gradient_is_repeatable_and_retains_silhouette(self):
        y, x = np.mgrid[0:144, 0:112]
        rgb = np.stack([180 + y // 4, 182 + y // 4, 185 + y // 4], axis=-1).astype(np.uint8)
        rgb[((x - 56) / 30)**2 + ((y - 72) / 60)**2 <= 1] = CARD["F2"]
        image = Image.fromarray(rgb)
        result = convert_image(image, size=52)
        self.assertEqual(result, convert_image(image, size=52))
        self.assertEqual(result["conversion"]["background_method"], "grabcut")
        self.assertEqual(result["codes"][26][26], "F2")
        self.assertEqual(result["codes"][0][0], BLANK)
        self.assertAlmostEqual(result["total_beads"], np.pi * 13 * 26, delta=70)
        self.check_counts(result)

    def test_textured_jpeg_background_uses_perimeter_seeds(self):
        noise = np.random.default_rng(82).normal([175, 190, 175], 25, (125, 125, 3))
        rgb = np.clip(noise, 0, 255).astype(np.uint8)
        rgb[22:103, 36:89] = [234, 78, 37]
        stream = BytesIO()
        Image.fromarray(rgb).save(stream, "JPEG", quality=90)
        with Image.open(stream) as image:
            result = convert_image(image, size=52, max_colors=4)
        self.check_counts(result)
        self.assertEqual(result["conversion"]["background_method"], "grabcut")
        self.assertEqual(result["codes"][26][0], BLANK)
        self.assertEqual(result["codes"][26][26], "A14")
        self.assertAlmostEqual(result["total_beads"], 52 ** 2 * 53 / 81, delta=150)

    def test_alpha_excludes_hidden_rgb_and_preserves_white_beads(self):
        image = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
        image.paste("white", (8, 8, 24, 24))
        image.paste((0, 255, 0, 0), (12, 12, 20, 20))
        image.putpixel((8, 8), (255, 0, 0, 0))
        result = convert_image(image, size=8)
        self.assertEqual(result["conversion"]["background_method"], "alpha")
        self.assertEqual(result["counts"], {"H2": 48})
        self.assertEqual(result["codes"][4][4], BLANK)
        self.check_counts(result)

    def test_empty_and_indistinguishable_backgrounds(self):
        with self.assertRaises(SubjectNotFound):
            convert_image(Image.new("RGBA", (30, 30)))
        opaque = Image.new("RGB", (8, 8), CARD["C12"])
        with self.assertRaises(SubjectNotFound):
            convert_image(opaque, background="remove")
        result = convert_image(opaque)
        self.assertEqual(result["conversion"]["background_method"], "fallback_keep")
        self.assertEqual(result["counts"], {"C12": 78 * 78})

    def test_orientation_and_letterboxing(self):
        image = Image.new("RGB", (16, 8), CARD["C12"])
        image.paste(CARD["A10"], (0, 0, 8, 8))
        image.getexif()[274] = 6
        result = convert_image(image, size=16, background="keep")
        self.assertEqual(result["codes"][0], [BLANK] * 4 + ["A10"] * 8 + [BLANK] * 4)
        self.assertEqual(result["codes"][-1][6], "C12")
        self.assertEqual(result["counts"], {"A10": 64, "C12": 64})

    def test_outline_has_its_own_beads_inside_budget(self):
        image = Image.new("RGB", (20, 20), CARD["A10"])
        for limit in (1, 2):
            result = convert_image(image, size=12, max_colors=limit, outline=True, background="keep")
            self.check_counts(result)
            self.assertEqual(result["counts"], {"H7": 140} if limit == 1 else {"H7": 40, "A10": 100})
            self.assertEqual(result["codes"][0], [BLANK] + ["H7"] * 10 + [BLANK])

    def test_denoise_merges_near_colors_but_keeps_black_detail(self):
        image = Image.new("RGB", (12, 12), CARD["H2"])
        image.putpixel((4, 5), CARD["H9"])
        image.putpixel((7, 5), CARD["H7"])
        raw = convert_image(image, size=12, background="keep", denoise=False)
        clean = convert_image(image, size=12, background="keep")
        self.assertEqual(raw["counts"], {"H2": 142, "H7": 1, "H9": 1})
        self.assertEqual(clean["counts"], {"H2": 143, "H7": 1})

    def test_transparent_speck_does_not_change_framing_when_denoised(self):
        image = Image.new("RGBA", (50, 50))
        image.paste("white", (10, 10, 40, 40))
        image.putpixel((0, 0), (0, 0, 0, 255))
        self.assertEqual(convert_image(image, size=40)["counts"], {"H2": 1600})
        self.assertEqual(convert_image(image, size=40, denoise=False)["counts"], {"H2": 900, "H7": 1})

    def test_mode_option_and_portrait_skin_forbids_gray_purple(self):
        for mode in ("auto", "general", "portrait"):
            self.assertEqual(parse_options(dict(mode=mode))["mode"], mode)
        with self.assertRaises(ValueError):
            parse_options(dict(mode="anime"))

        # 模拟冷光欠曝人像肤色（原图接近 E23 紫灰 / H4 中性灰）
        cool_skin = Image.new("RGB", (48, 48), (147, 132, 139))
        general = convert_image(cool_skin, size=16, background="keep", max_colors=8, mode="general")
        self.check_counts(general)
        self.assertEqual(general["conversion"]["mode"], "general")
        self.assertTrue(set(general["counts"]).issubset({"E23", "H4", "M10", "E20"}))

        portrait = convert_image(cool_skin, size=16, background="keep", max_colors=8, mode="portrait")
        self.check_counts(portrait)
        self.assertEqual(portrait["conversion"]["mode"], "portrait")
        palette = load_palette("mard-221")
        card_lab = _rgb_to_lab([c.rgb for c in palette.colors]).astype(np.float32)
        safe_codes = {palette.colors[i].code for i in np.nonzero(_skin_safe_mask(card_lab))[0]}
        self.assertTrue(set(portrait["counts"]).issubset(safe_codes), portrait["counts"])
        for forbidden in ("E23", "H4", "H3", "H20", "H22", "H23", "M10", "M15"):
            self.assertNotIn(forbidden, portrait["counts"])

        # 人像模式 + 描边 + 极小色数预算不崩溃
        for limit in (1, 2):
            outlined = convert_image(cool_skin, size=12, background="keep", max_colors=limit,
                                     outline=True, mode="portrait")
            self.check_counts(outlined)
            self.assertIn("H7", outlined["counts"])

    def test_portrait_sampling_keeps_eye_line_narrow_at_all_source_scales(self):
        meta = ((2, 2, 36, 36), 0, [])
        for n in (1, 2, 3, 4, 6):
            with self.subTest(pixels_per_cell=n):
                image = Image.new("RGBA", (40 * n, 40 * n), (180, 150, 135, 255))
                # 一根只覆盖一行的暗线，上下行仍须明亮，空白脸颊没有凭空产生的笔画。
                image.paste((72, 50, 47, 255), (9 * n, 15 * n, 15 * n, 15 * n + 1))
                lab, coverage = _sample(image, 40, 40, meta)
                self.assertTrue(np.allclose(coverage, 1))
                light = lab[:, :, 0]
                self.assertLess(light[15, 12], light[22, 8] - 6)
                self.assertGreaterEqual(min(light[14, 12], light[16, 12]), light[22, 8] - 0.01)
                self.assertTrue(np.allclose(light[23:30, 17:22], light[22, 8], atol=0.01))

    def test_portrait_partial_coverage_does_not_create_highlights(self):
        meta = ((2, 2, 36, 36), 0, [])
        # 在眼区穿过一道透明缝。缝右边一格只覆盖三分之二，邻域亮度也必须按透明度归一。
        image = Image.new("RGBA", (120, 120), (198, 148, 149, 255))
        image.paste((0, 255, 0, 0), (31, 0, 40, 120))
        lab, coverage = _sample(image, 40, 40, meta)
        self.assertAlmostEqual(float(coverage[15, 13]), 2 / 3, places=5)
        self.assertTrue(np.allclose(lab[15, 13:17], lab[20, 20], atol=0.02))

    def test_small_face_aligns_split_lines_without_clipping(self):
        image = Image.new("RGBA", (640, 640), (235, 182, 133, 255))
        bounds = (0, 0, 640, 640)
        meta = ((240, 240, 160, 160), 0, [], False)
        self.assertEqual(_align_portrait_grid(image, bounds, 80, 80, meta), bounds)
        # 两条眼线和唇缝各占半格，恰好被原格线均分。
        for x in (290, 346):
            image.paste((36, 31, 31, 255), (x - 10, 302, x + 10, 306))
        image.paste((116, 53, 46, 255), (299, 358, 341, 362))
        box = _align_portrait_grid(image, bounds, 80, 80, meta)
        x, y, right, bottom = box
        self.assertTrue(x <= 0 and y <= 0 and right >= 640 and bottom >= 640)
        self.assertTrue(right - x == bottom - y <= 647)
        before, _ = _sample(image, 80, 80)
        after, _ = _sample(image.crop(box), 80, 80)
        self.assertLess(after[36:40, 35:38, 0].min(), before[36:40, 35:38, 0].min() - 8)
        self.assertEqual(_align_portrait_grid(image, bounds, 160, 160, meta), bounds)
        self.assertEqual(_align_portrait_grid(image, bounds, 80, 80, meta), box)

    def test_subcell_detail_separates_equal_means_and_preserves_flat_neighbors(self):
        mean = np.full((11, 15), 50, np.float32)
        samples = np.full((44, 60), 50, np.float32)
        # 相邻两格均为左暗右亮，面积均值相同。远看应左格更暗、右格更亮。
        samples[:, 24:26] = samples[:, 28:30] = 30
        samples[:, 26:28] = samples[:, 30:32] = 70
        alpha = np.ones_like(samples)
        delta = _subcell_detail(mean, samples, alpha, 30)
        self.assertLess(delta[5, 6], -1)
        self.assertGreater(delta[5, 7], 1)
        self.assertFalse(delta[:, :6].any() or delta[:, 8:].any())
        alpha[:, 24:32] = 0
        self.assertFalse(_subcell_detail(mean, samples, alpha, 30).any())

    def test_portrait_refinement_respects_mask_palette_and_denoise(self):
        detail = np.zeros((8, 10), bool)
        detail[2, 3] = detail[5, 8] = True
        lab = np.zeros((*detail.shape, 3), np.float32)
        lab[:, :, 0] = 50
        lab[2, 3, 0], lab[5, 8, 0] = 53, 68
        colors = np.zeros((4, 3), np.float32)
        colors[:, 0] = [50, 54, 66, 68]
        # 最亮的候选色有偏色惩罚，应使用明度接近的第三色。
        costs = np.array([[6, 2, 26, 30], [36, 28, 4, 65]], np.float32)
        for denoise in (False, True):
            indices = np.zeros(detail.shape, np.int32)
            indices[0, :] = -1
            initial = indices.copy()
            _refine_portrait_features(indices, lab, colors, detail, costs, 32, denoise)
            np.testing.assert_array_equal(indices[~detail], initial[~detail])
            self.assertEqual(indices[2, 3], 0 if denoise else 1)
            self.assertEqual(indices[5, 8], 2)

    def test_detected_face_in_rectangular_grid_with_tiny_palette(self):
        image = Image.new("RGB", (160, 240), (225, 174, 142))
        image.paste((32, 18, 10), (55, 72, 73, 78))
        meta = ((36, 40, 88, 88), -12, [(64, 75, 20, 20)])
        with patch("core.convert._detect_portrait_meta", return_value=meta):
            for cap in (1, 2, 48):
                with self.subTest(cap=cap):
                    result = convert_image(image, size="52x78", background="keep",
                                           outline=True, max_colors=cap, denoise=False)
                    self.check_counts(result)
                    self.assertIn("H7", result["counts"])
                    self.assertEqual(result["conversion"]["mode"], "portrait")
                    self.assertTrue(np.allclose(np.diff(result["x_lines"], n=2), 0))
                    self.assertTrue(np.allclose(np.diff(result["y_lines"], n=2), 0))

    def test_portrait_tiles_count_final_outline_and_include_empty_boards(self):
        image = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        image.paste(CARD["F2"], (20, 0, 29, 48))
        for size in (156, 208):
            with self.subTest(size=size):
                result = convert_image(image, mode="portrait", background="keep",
                                       size=size, max_colors=2, outline=True)
                self.check_counts(result)
                self.assertIn("H7", result["counts"])
                tiles = result["conversion"]["tiles"]
                self.assertEqual(len(tiles), (size // 52) ** 2)
                self.assertTrue(any(not t["counts"] for t in tiles))
                total = Counter()
                for i, tile in enumerate(tiles):
                    row, col = divmod(i, size // 52)
                    x, y = col * 52, row * 52
                    self.assertEqual(tile["box"], [x, y, x + 52, y + 52])
                    part = Counter(c for line in result["codes"][y:y + 52]
                                   for c in line[x:x + 52] if c != BLANK)
                    self.assertEqual(tile["counts"], part)
                    self.assertEqual(tile["total_beads"], sum(part.values()))
                    total.update(part)
                self.assertEqual(total, result["counts"])
        for mode, size in (("general", 156), ("portrait", 104), ("portrait", "156x208")):
            result = convert_image(image, mode=mode, size=size, background="keep")
            self.assertNotIn("tiles", result["conversion"])

    def test_portrait_hanfu_sample_crop_matting_and_skin_fidelity(self):
        if not HANFU_SAMPLE.exists():
            self.skipTest("缺少汉服人像样本")
        with Image.open(HANFU_SAMPLE) as image:
            auto = convert_image(image, size=104, max_colors=32)
            explicit = convert_image(image, size=104, max_colors=32, mode="portrait")
            general = convert_image(image, size=104, max_colors=32, mode="general")
        self.check_counts(auto)
        self.check_counts(general)
        self.assertEqual(auto, explicit)
        self.assertEqual(auto["conversion"]["mode"], "portrait")
        self.assertEqual(auto["conversion"]["background_method"], "grabcut")
        crop_box = auto["conversion"]["crop_box"]
        self.assertEqual(len(crop_box), 4)
        self.assertLess(crop_box[3] - crop_box[1], 1400)
        self.assertGreater(auto["total_beads"], general["total_beads"])
        # 确认坐标线单调且落在原图裁剪区域尺度
        self.assertTrue(all(a < b for a, b in zip(auto["x_lines"], auto["x_lines"][1:])))
        self.assertTrue(all(a < b for a, b in zip(auto["y_lines"], auto["y_lines"][1:])))
        # 核心肤色/面部禁止落入大面积灰紫（原通用模式 H4+E23+H23 超 1200 颗）
        bad_general = sum(general["counts"].get(c, 0) for c in ("H4", "H3", "E23", "H23", "H20", "M15"))
        bad_portrait = sum(auto["counts"].get(c, 0) for c in ("H4", "H3", "E23", "H23", "H20", "M15"))
        self.assertGreater(bad_general, 1000)
        self.assertLess(bad_portrait, 120)

    def test_portrait_r2_trigger_wide_scene_no_miscrop_and_facial_details(self):
        missing = [k for k, p in PORTRAIT_R2_SAMPLES.items() if not p.exists()]
        if missing:
            self.skipTest(f"缺少第二轮人像样本: {missing}")

        palette = load_palette("mard-221")
        lab_map = {c.code: _rgb_to_lab([c.rgb])[0] for c in palette.colors}

        for tag, path in PORTRAIT_R2_SAMPLES.items():
            with self.subTest(sample=tag), Image.open(path) as image:
                auto = convert_image(image, size=104, max_colors=32)
                explicit = convert_image(image, size=104, max_colors=32, mode="portrait")
            self.check_counts(auto)
            self.assertEqual(auto, explicit)
            self.assertEqual(auto["conversion"]["mode"], "portrait")
            self.assertEqual(auto["conversion"]["background_method"], "grabcut")
            self.assertTrue(all(a < b for a, b in zip(auto["x_lines"], auto["x_lines"][1:])))
            self.assertTrue(all(a < b for a, b in zip(auto["y_lines"], auto["y_lines"][1:])))

            if tag in ("396EAA55", "FB4F8CDA"):
                # 镜面场景与全身场景不应强行半身裁切，并保持完整纵向构图。
                self.assertNotIn("crop_box", auto["conversion"])
                non_blank_rows = [r for r, row in enumerate(auto["codes"]) if any(c != BLANK for c in row)]
                self.assertGreaterEqual(non_blank_rows[-1] - non_blank_rows[0] + 1, 95)
            else:
                self.assertIn("crop_box", auto["conversion"])

            if tag == "2A2F2365":
                # 手机截图底部纯黑工具栏不应被误保留为大块黑底横条。
                bottom_black = sum(1 for row in auto["codes"][-4:] for c in row if c in ("H7", "H6"))
                self.assertLess(bottom_black, 12)

            # 五官色阶：需同时保留暗眼/发色与暖红唇色。
            has_dark = any(lab_map[c][0] < 32.0 for c in auto["counts"])
            has_lip_tone = any(lab_map[c][1] >= 12.0 and lab_map[c][0] >= 35.0 for c in auto["counts"])
            self.assertTrue(has_dark, f"{tag} 缺少深色眼眉/发色")
            self.assertTrue(has_lip_tone, f"{tag} 缺少红润唇色阶")


class ConversionHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = partial(RecognitionHandler, palette=EXAMPLE_PALETTE, blank_code="S01",
                          allow_origin="http://localhost:8001")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.addClassCleanup(cls.server.server_close)
        thread = Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)
        stream = BytesIO()
        Image.new("RGB", (20, 20), CARD["H2"]).save(stream, "PNG")
        cls.png = stream.getvalue()
        cls.data_url = "data:image/png;base64," + base64.b64encode(cls.png).decode("ascii")

    def request(self, path, data=None, mime="image/png", method="POST"):
        conn = HTTPConnection(*self.server.server_address, timeout=10)
        try:
            conn.request(method, path, self.png if data is None else data, {"Content-Type": mime})
            response = conn.getresponse()
            self.assertEqual(response.getheader("Access-Control-Allow-Origin"), "http://localhost:8001")
            body = response.read()
            return response.status, json.loads(body) if body else None
        finally:
            conn.close()

    def test_raw_json_form_and_cors_use_mard_without_recognition(self):
        self.assertEqual(self.request("/core/convert", b"", method="OPTIONS"), (204, None))
        with patch("core.recognition.recognize_pattern", side_effect=AssertionError("不应进入识别链")):
            raw = self.request("/core/convert?size=52&background=keep&outline=true&max_colors=2")
        self.assertEqual(raw[0], 200)
        payload = raw[1]
        self.assertEqual(payload["model_version"], "core-convert-v1")
        self.assertEqual(payload["counts"], {"H2": 2500, "H7": 200})
        self.assertEqual(payload["blank_code"], "BLANK")
        self.assertEqual(payload["cell_ocr"]["status"], "not_run")
        self.assertEqual(payload["suspicious_cells"], [])
        body = json.dumps(dict(image=self.data_url, size=52, background="keep", outline=True, max_colors=2))
        self.assertEqual(self.request("/convert", body, "application/json"), raw)
        form = (b'--test\r\nContent-Disposition: form-data; name="image"; filename="toy.png"\r\n'
                b'Content-Type: image/png\r\n\r\n' + self.png + b'\r\n'
                b'--test\r\nContent-Disposition: form-data; name="size"\r\n\r\n52\r\n'
                b'--test\r\nContent-Disposition: form-data; name="outline"\r\n\r\n1\r\n--test--\r\n')
        self.assertEqual(self.request("/core/convert?background=keep&max_colors=2", form,
                                      "multipart/form-data; boundary=test"), raw)

    def test_reject_bad_parameters_and_mixed_duplicates(self):
        for query in ("size=0", "size=52x", "size=209", "size=52&size=52", "max_colors=222",
                      "max_colors=0", "background=no", "mode=bad", "outline=maybe", "denoise=", "image=x", "other=1"):
            with self.subTest(query=query):
                status, body = self.request("/core/convert?" + query)
                self.assertEqual((status, body["error"]["code"]), (400, "invalid_request"))
        for params in (dict(size=False), dict(denoise=[]), dict(max_colors=2.1), dict(outline=True)):
            data = json.dumps(dict(image=self.data_url, **params))
            status, body = self.request("/core/convert?outline=1", data, "application/json")
            self.assertEqual((status, body["error"]["code"]), (400, "invalid_request"))

    def test_upload_limits_and_specific_errors(self):
        for path, data, mime, expected in (
            ("/core/convert?background=remove", self.png, "image/png", (422, "subject_not_found")),
            ("/core/convert", b"bad", "application/octet-stream", (400, "invalid_image")),
            ("/core/convert", self.png, "text/plain", (415, "unsupported_media_type")),
        ):
            status, body = self.request(path, data, mime)
            self.assertEqual((status, body["error"]["code"]), expected)
        with patch("core.server._MAX_PIXELS", 399):
            status, body = self.request("/core/convert")
            self.assertEqual((status, body["error"]["code"]), (413, "image_too_large"))


if __name__ == "__main__":
    unittest.main()
