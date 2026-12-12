"""色号与 sRGB 的对应关系，以及 Lab 最近邻匹配。"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Swatch:
    code: str
    rgb: tuple[int, int, int]


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]).T
    xyz /= [0.95047, 1.0, 1.08883]
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


class Palette:
    def __init__(self, name: str, colors: tuple[Swatch, ...]):
        if not isinstance(name, str) or not name.strip() or not colors:
            raise ValueError("色卡需要名称和至少一种颜色")
        self.name = name
        self.colors = tuple(colors)
        codes = set()
        for color in self.colors:
            if not isinstance(color.code, str) or not color.code.strip() or color.code in codes:
                raise ValueError("色卡中的色号必须是唯一的非空字符串")
            if len(color.rgb) != 3 or any(type(value) is not int or not 0 <= value <= 255 for value in color.rgb):
                raise ValueError(f"色号 {color.code} 需要三个 0 到 255 之间的 RGB 整数")
            codes.add(color.code)
        self._lab = _rgb_to_lab([color.rgb for color in self.colors])

    @classmethod
    def from_json(cls, path: str | Path) -> "Palette":
        """读取形如 {"name": "...", "colors": [{"code": "...", "rgb": [r, g, b]}]} 的色卡。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            colors = tuple(Swatch(item["code"], tuple(item["rgb"])) for item in data["colors"])
            return cls(data["name"], colors)
        except (KeyError, TypeError) as exc:
            raise ValueError("色卡 JSON 需要 name 和 colors，每项需要 code 和 rgb") from exc

    def match(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回色卡下标、最佳色差和次佳色差，形状与 RGB 输入的空间维度一致。"""
        indices, distances = self.nearest(rgb, 2)
        second = distances[..., 1] if len(self.colors) > 1 else np.full(rgb.shape[:-1], np.inf)
        return indices[..., 0], distances[..., 0], second

    def distances_to(self, rgb: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """计算像素到指定候选色号的 ΔE76。"""
        return np.linalg.norm(_rgb_to_lab(rgb)[..., None, :] - self._lab[indices], axis=-1)

    def nearest(self, rgb: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """返回按色差升序排列的色卡下标及 ΔE76，最后一维为候选数。"""
        count = min(count, len(self.colors))
        shape = rgb.shape[:-1]
        pixels = rgb.reshape(-1, 3)
        indices = np.empty((len(pixels), count), dtype=np.intp)
        distances = np.empty_like(indices, dtype=float)
        for start in range(0, len(pixels), 2048):
            batch = slice(start, start + 2048)
            lab = _rgb_to_lab(pixels[batch])
            squared = np.sum((lab[:, None, :] - self._lab[None, :, :]) ** 2, axis=2)
            indices[batch] = np.argsort(squared, axis=1, kind="stable")[:, :count]
            distances[batch] = np.sqrt(np.take_along_axis(squared, indices[batch], axis=1))
        return indices.reshape((*shape, count)), distances.reshape((*shape, count))


EXAMPLE_PALETTE = Palette("示例色卡", (
    Swatch("S01", (248, 244, 234)),  # 米白
    Swatch("S02", (31, 32, 36)),     # 近黑
    Swatch("S03", (153, 150, 151)),  # 灰
    Swatch("S04", (128, 79, 52)),    # 棕
    Swatch("S05", (245, 149, 172)),  # 粉
    Swatch("S06", (222, 60, 76)),    # 亮红
    Swatch("S07", (204, 46, 65)),    # 深红
    Swatch("S08", (251, 143, 54)),   # 橙
    Swatch("S09", (250, 215, 74)),   # 黄
    Swatch("S10", (164, 208, 94)),   # 浅绿
    Swatch("S11", (61, 145, 87)),    # 绿
    Swatch("S12", (47, 159, 158)),   # 蓝绿
    Swatch("S13", (117, 190, 233)),  # 浅蓝
    Swatch("S14", (51, 107, 190)),   # 蓝
    Swatch("S15", (145, 105, 190)),  # 紫
    Swatch("S16", (232, 217, 189)),  # 浅米色
))


@lru_cache(maxsize=1)
def _mard_221_palette() -> Palette:
    path = Path(__file__).resolve().parent.parent / "data" / "colorcard.mard-221.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    colors = tuple(
        Swatch(item["code"], tuple(item["rgb"][channel] for channel in "rgb"))
        for item in data["colors"]
        if item["code"] and item["rgb"] is not None and item["verification"]["status"] != "deprecated"
    )
    return Palette("MARD 221（社区参考）", colors)


def load_palette(selection: str = "example") -> Palette:
    """加载内置色卡或既有扁平 JSON 文件。"""
    if selection == "example":
        return EXAMPLE_PALETTE
    if selection == "mard-221":
        return _mard_221_palette()
    return Palette.from_json(selection)
