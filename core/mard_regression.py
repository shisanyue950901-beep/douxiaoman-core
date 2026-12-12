"""复跑两张真实拍屏的印刷色号抽查。校准格与评分格使用独立坐标。"""

from collections import Counter
from pathlib import Path

from PIL import Image

from .palette import load_palette
from .recognition import recognize_pattern


_SAMPLE_DIR = Path(__file__).resolve().parent.parent / "docs" / "真实样本"
_SCORE_ROWS = (12, 26, 34, 44, 54, 62)
_SAMPLES = {
    "6062FC81": {
        "size": (50, 68),
        "labels": (
            "8:H7",
            "8:C11 24:C11 42:C11",
            "8:B18 13:B18 24:B18 30:H7 36:B18 42:H7 47:H7",
            "8:B18 13:G21 18:G4 24:B18 30:F4 36:F4 42:H7 47:H7",
            "8:B18 13:F4 18:F4 24:F4 30:C4 36:F4 42:H7 47:C11",
            "8:H7 24:H7 42:H7",
        ),
        "anchors": {
            "H7": [(23, 14), (28, 19), (61, 47)], "C11": [(25, 17), (60, 29)],
            "B18": [(29, 22), (35, 13)], "G21": [(40, 15), (46, 21), (50, 21)],
            "G4": [(39, 16), (51, 15)], "F4": [(9, 16), (42, 30), (55, 25)],
            "C4": [(48, 38), (52, 37), (53, 33)], "H2": [(9, 15), (17, 22), (46, 29)],
            "C10": [(16, 25), (21, 20), (64, 10)], "C19": [(18, 31), (61, 9), (60, 4)],
            "C25": [(24, 17), (58, 14), (24, 31)], "B24": [(31, 29), (33, 28)],
            "B3": [(29, 15), (30, 16)], "B15": [(29, 17), (30, 13)], "B8": [(31, 14), (33, 18)],
            "D12": [(14, 8), (18, 6), (32, 47)], "A10": [(14, 43), (36, 22), (38, 11)],
            "F6": [(29, 28), (43, 25), (47, 32)], "G8": [(37, 17), (41, 16)],
            "G3": [(46, 13)], "F1": [(50, 25), (52, 10), (53, 19)], "BLANK": [(4, 8), (64, 20)],
        },
    },
    "6F1E3810": {
        "size": (51, 68),
        "labels": (
            "8:E4 18:H7 36:H7",
            "8:A7 24:A7 42:A7 47:A11",
            "8:H7 13:C4 24:H7 30:H7 36:A4 42:B29 47:H7",
            "8:H7 13:H2 18:A4 30:A4 42:B29",
            "8:H7 13:C4 18:A4 30:A4 36:B29 42:C5 47:H7",
            "8:H7 24:H7 42:H7",
        ),
        "anchors": {
            "H7": [(23, 16), (28, 19), (57, 27)], "E4": [(13, 8), (14, 9), (39, 47)],
            "A7": [(4, 27), (25, 15), (59, 35)], "C4": [(29, 13), (30, 27), (53, 12)],
            "H2": [(16, 24), (35, 23), (52, 16)], "A4": [(10, 17), (47, 25)],
            "A11": [(24, 25), (38, 4), (58, 24)], "B29": [(35, 41), (40, 41), (49, 40)],
            "C5": [(13, 44), (31, 47)], "E2": [(14, 5), (15, 10), (17, 9)], "F13": [(25, 5), (27, 15)],
            "F23": [(17, 27), (19, 29), (21, 22)], "G17": [(30, 16), (46, 20), (49, 27)],
            "G19": [(34, 18), (47, 32), (53, 23)], "B26": [(34, 39), (45, 38)], "B17": [(38, 40), (45, 40)],
            "F9": [(51, 26), (52, 27)], "BLANK": [(4, 10), (16, 14), (63, 32)],
        },
    },
}


def main() -> None:
    reference = load_palette("mard-221")
    totals = Counter()
    scored = 0
    for prefix, sample in _SAMPLES.items():
        source, = _SAMPLE_DIR.glob(f"{prefix}-*.jpg")
        truth = {}
        for row, readings in zip(_SCORE_ROWS, sample["labels"], strict=True):
            for item in readings.split():
                column, code = item.split(":")
                truth[row, int(column)] = code
        anchors = {cell: code for code, cells in sample["anchors"].items() for cell in cells}
        if anchors.keys() & truth.keys():
            raise ValueError(f"{prefix} 的校准坐标与评分坐标重叠")
        scored += len(truth)
        print(f"{prefix} {sample['size'][0]}×{sample['size'][1]}，校准格 {len(anchors)}")
        with Image.open(source) as image:
            results = {
                "example": recognize_pattern(image),
                "mard-221": recognize_pattern(image, reference),
                "mard-221 + anchors": recognize_pattern(image, reference, anchors=anchors, blank_code="BLANK"),
            }
        for method, result in results.items():
            if (result.columns, result.rows) != sample["size"]:
                raise ValueError(f"{prefix} {method} 检出的网格尺寸不符")
            wrong = {f"R{r}C{c}": f"{code}→{result.codes[r - 1][c - 1]}"
                     for (r, c), code in truth.items() if code != result.codes[r - 1][c - 1]}
            hits = len(truth) - len(wrong)
            totals[method] += hits
            print(f"  {method}: {hits}/{len(truth)}，待复核 {result.suspicious_total} 格")
            if method == "mard-221 + anchors":
                print("  错格 " + "、".join(f"{cell} {codes}" for cell, codes in wrong.items()))
    for method, hits in totals.items():
        print(f"{method}: {hits}/{scored}（{hits / scored:.2%}）")


if __name__ == "__main__":
    main()
