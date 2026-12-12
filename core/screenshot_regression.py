"""通过本地 HTTP 复跑 8 张实图，按原图人工复核的标注评分。"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .mard_regression import _SAMPLES, _SCORE_ROWS


_SCREENSHOTS = {
    "22E9526C": (
        (52, 52),
        ("20:F11 26:F11", "13:A5 20:G6 26:B26 32:G7", "6:G6 13:B17 26:B26 32:B17 39:B18",
         "6:G6 13:B17 20:B26 26:B18 32:B17 39:B17 46:B18", "6:G6 13:B26 20:G6 26:B17 32:A16 46:B18",
         "13:G7 20:F10 26:B18 32:B17 39:B18 46:F10", "26:G6 32:B11 39:F10"),
        "A5:69 A16:47 A26:19 B11:21 B17:315 B18:232 B23:33 B26:200 F10:236 F11:18 G5:89 G6:170 G7:75",
    ),
    "AB1DEDBA": (
        (67, 62),
        ("8:H7 17:H7 25:G18 34:M4", "25:G13", "8:G13 17:G13 25:G13 34:G13",
         "8:G14 17:H16 25:H7 34:H7 42:H7", "8:G14 17:G18 25:G14 34:H7 42:H7 50:H7",
         "8:G12 17:G12 25:G12 34:G12 42:H5 50:B9 59:G13", "8:H16 34:H16"),
        "B9:29 B11:44 F1:29 F10:294 F11:126 G9:18 G12:62 G13:539 G14:226 G16:4 G17:50 G18:120 "
        "H3:45 H4:45 H5:14 H7:793 H11:24 H16:57 H21:5 M4:76 M7:33 M12:54",
    ),
    "E6DBD8F7": (
        (55, 48),
        ("21:M12 28:A25 34:A25", "7:B17 14:A25 21:A25 28:G13 34:A25 41:A25",
         "7:B17 14:G20 21:F18 28:G13 34:A25 41:A25 48:G19", "7:G10 14:H9 21:A10 28:G20 34:G10 41:G20 48:A8",
         "7:F25 14:H9 21:A10 28:M4 34:M12 41:A7 48:G20", "14:H9 21:G20 28:A7 34:F6 41:A26",
         "21:F25 28:G20 34:B11 41:M12"),
        "A7:33 A8:9 A10:16 A12:9 A25:355 A26:20 B11:33 B15:19 B17:103 F1:16 F6:57 F18:56 F19:19 F23:17 F25:38 "
        "G6:20 G8:15 G10:136 G13:61 G19:39 G20:182 G21:32 H8:6 H9:99 H17:8 M4:81 M12:145",
    ),
    "F0BF8FBD": (
        (78, 78),
        ("", "20:H3 39:A26 49:A14 58:F15", "20:F8 29:F4 49:E14 58:A10 68:H2",
         "10:H3 20:M10 29:F8 49:A10 58:A10 68:H2", "39:E17 49:G3 58:F23 68:E23",
         "20:E21 29:F8 39:F21 49:E14 58:E17", "39:E23 49:E23"),
        "A14:253 F3:196 A10:173 F8:166 F4:132 E17:125 M10:122 F7:114 F19:110 E20:102 F15:99 H8:91 E14:87 "
        "E21:86 H2:76 F24:75 A6:66 E23:65 G3:59 H3:55 M14:53 A23:50 F20:48 F11:43 F14:40 F25:36 "
        "F6:36 F21:33 F17:31 F23:28 A7:27 D16:27 A9:23 A26:7",
    ),
}
_CLIPPED = {"8F86672E", "9E852D03"}


def _post(port: int, photo: Path, repeat: int) -> tuple[int, dict, float]:
    request = Request(f"http://127.0.0.1:{port}/core/recognize", photo.read_bytes(),
                      {"Content-Type": "image/jpeg"})
    elapsed = []
    for _ in range(repeat):
        start = perf_counter()
        try:
            with urlopen(request, timeout=60) as response:
                status, payload = response.status, json.load(response)
        except HTTPError as error:
            with error:
                status, payload = error.code, json.load(error)
        elapsed.append(perf_counter() - start)
    return status, payload, median(elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--details", action="store_true", help="逐色打印识别数、OCR 数和差值")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 需要正整数")

    samples = Path(__file__).resolve().parent.parent / "docs" / "真实样本"
    for photo in sorted(samples.glob("*.jpg")):
        prefix = photo.name[:8]
        if prefix not in _SCREENSHOTS.keys() | _SAMPLES.keys() | _CLIPPED:
            continue
        status, payload, elapsed = _post(args.port, photo, args.repeat)
        if status != 200:
            print(f"{prefix} {status} {elapsed:.3f}s {payload['error']['code']} · {payload['error']['message']}", flush=True)
            continue
        width, height = payload["columns"], payload["rows"]
        print(f"{prefix} {status} {elapsed:.3f}s {width}×{height} {payload['palette']} "
              f"legend={payload['legend']['status']}", flush=True)
        if prefix in _SCREENSHOTS:
            size, labels, printed = _SCREENSHOTS[prefix]
            rows = [round(size[1] * part / 8) for part in range(1, 8)]
        elif prefix in _SAMPLES:
            size, labels, printed = _SAMPLES[prefix]["size"], _SAMPLES[prefix]["labels"], ""
            rows = _SCORE_ROWS
        else:
            print("  完整网格应被拒绝", flush=True)
            continue
        if (width, height) != size:
            print(f"  网格尺寸应为 {size[0]}×{size[1]}", flush=True)
            continue
        truth = [(row, int(col), code) for row, entries in zip(rows, labels, strict=True)
                 for col, code in (pair.split(":") for pair in entries.split())]
        hit = sum(payload["codes"][row - 1][col - 1] == code for row, col, code in truth)
        print(f"  印刷色号 {hit}/{len(truth)} ({hit / len(truth):.2%})", flush=True)
        expected = dict(pair.split(":") for pair in printed.split())
        actual = payload["legend"]["counts"]
        if expected:
            correct = [code for code, count in actual.items() if str(count) == expected.get(code)]
            missing = expected.keys() - actual.keys()
            wrong = actual.keys() - set(correct)
            print(f"  图例正确 {len(correct)}/{len(expected)}，返回 {len(actual)}，"
                  f"not_found {' '.join(sorted(missing)) or '—'}，误读 {' '.join(sorted(wrong)) or '—'}", flush=True)
        if args.details:
            stats = {item["code"]: item for item in payload["color_stats"]}
            for code in sorted(stats.keys() | expected.keys()):
                item = stats.get(code, {"recognized": 0, "legend": None, "delta": None})
                legend = item["legend"] if item["legend"] is not None else "not_found"
                delta = item["delta"] if item["delta"] is not None else "—"
                print(f"  {code:4s} {item['recognized']:4d} {str(legend):>9s} {delta}", flush=True)


if __name__ == "__main__":
    main()
