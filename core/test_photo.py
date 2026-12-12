"""验证带手机边框、文字、摩尔纹和透视的拍屏识别。"""

from importlib.util import find_spec
from io import BytesIO
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.grid import GridDetectionError
from core.palette import EXAMPLE_PALETTE
from core.recognition import recognize_pattern


def _phone_photo(rows, columns, pitch, corners, seed):
    import cv2

    rng = np.random.default_rng(seed)
    swatches = EXAMPLE_PALETTE.colors
    blocks = rng.choice([0, 3, 8, 10, 13, 14], size=(rows // 5 + 1, columns // 4 + 1))
    indices = blocks[np.arange(rows)[:, None] // 5, np.arange(columns)[None, :] // 4]
    colors = np.asarray([color.rgb for color in swatches], dtype=np.uint8)
    cells = np.repeat(np.repeat(colors[indices], pitch, axis=0), pitch, axis=1)
    inset = 46
    width, height = columns * pitch, rows * pitch
    screen = Image.new("RGB", (width + 2 * inset + 1, height + 2 * inset + 1), (24, 22, 26))
    draw = ImageDraw.Draw(screen)
    draw.rectangle((13, 11, screen.width - 14, screen.height - 10), fill=(242, 240, 233))
    screen.paste(Image.fromarray(cells), (inset, inset))
    for row in range(rows + 1):
        y = inset + row * pitch
        draw.line((inset, y, inset + width, y), fill=(127, 125, 121) if row % 5 == 0 or row == rows else (185, 180, 167))
    for col in range(columns + 1):
        x = inset + col * pitch
        draw.line((x, inset, x, inset + height), fill=(126, 124, 121) if col % 5 == 0 or col == columns else (187, 181, 167))
    font = ImageFont.load_default(size=max(6, round(pitch * 0.31)))
    for row, col in np.ndindex(rows, columns):
        xy = inset + (col + 0.5) * pitch, inset + (row + 0.5) * pitch
        draw.text(xy, swatches[indices[row, col]].code, fill=(74, 69, 70), anchor="mm", font=font)
    source = np.float32([[0, 0], [screen.width - 1, 0], [screen.width - 1, screen.height - 1], [0, screen.height - 1]])
    transform = cv2.getPerspectiveTransform(source, np.float32(corners))
    out_width, out_height = np.max(corners, axis=0) + 25
    pixels = cv2.warpPerspective(np.asarray(screen), transform, (out_width, out_height), borderValue=(62, 87, 70))
    yy, xx = np.ogrid[:out_height, :out_width]
    moire = np.sin(0.82 * xx + 0.96 * yy) * 5 + np.sin(1.5 * xx - 0.28 * yy) * 3
    noisy = pixels + moire[..., None] * [1, -0.3, -0.8] + rng.normal(0, 1.6, pixels.shape)
    buffer = BytesIO()
    Image.fromarray(noisy.clip(0, 255).astype(np.uint8)).save(buffer, format="JPEG", quality=79)
    width += inset
    height += inset
    grid = np.float32([[[inset, inset], [width, inset], [width, height], [inset, height]]])
    truth = np.asarray([swatch.code for swatch in swatches])[indices]
    return Image.open(buffer), truth, cv2.perspectiveTransform(grid, transform)[0]


@unittest.skipUnless(find_spec("cv2"), "需要 OpenCV")
class PhonePhotoTests(unittest.TestCase):
    photographs = (
        (27, 21, 22, [(34, 39), (594, 26), (562, 742), (37, 695)], 82),
        (34, 29, 17, [(68, 51), (625, 83), (643, 746), (38, 666)], 339),
        (22, 31, 24, [(52, 91), (820, 30), (894, 647), (29, 711)], 71),
    )

    def test_recovers_phone_grid_and_original_coordinates(self):
        import cv2

        cases = [(case, 1) for case in self.photographs] + [(self.photographs[0], 3)]
        for case, scale in cases:
            with self.subTest(dimensions=case[:2], scale=scale):
                image, truth, corners = _phone_photo(*case)
                if scale > 1:
                    image = image.resize((image.width * scale, image.height * scale), Image.Resampling.BICUBIC)
                    corners = (corners + 0.5) * scale - 0.5
                result = recognize_pattern(image)
                self.assertEqual((result.rows, result.columns), truth.shape)
                self.assertGreaterEqual(np.mean(np.asarray(result.codes) == truth), 0.98)
                self.assertEqual(result.legend.status, "not_found")
                mapped = cv2.perspectiveTransform(corners[None], np.array(result.image_to_grid))[0]
                x0, x1 = result.x_lines[0], result.x_lines[-1]
                y0, y1 = result.y_lines[0], result.y_lines[-1]
                error = np.linalg.norm(mapped - [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], axis=1)
                self.assertLess(max(error), 0.3 * case[2])

    def test_rejects_a_partial_row_even_if_other_rows_are_visible(self):
        for case in self.photographs[:2]:
            with self.subTest(dimensions=case[:2]):
                image, _, corners = _phone_photo(*case)
                cut = round(corners[:, 1].min() + case[2] * 0.7)
                with self.assertRaisesRegex(GridDetectionError, "完整拍入图纸四边"):
                    recognize_pattern(image.crop((0, cut, image.width, image.height)))
