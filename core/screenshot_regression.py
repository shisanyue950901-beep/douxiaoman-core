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
_CELL_OCR_BASELINE = {"22E9526C": 13, "AB1DEDBA": 13, "E6DBD8F7": 36, "F0BF8FBD": 13,
                      "6062FC81": 21, "6F1E3810": 20}
_LEGEND_OCR_BASELINE = {"22E9526C": 29, "AB1DEDBA": 29, "E6DBD8F7": 39, "F0BF8FBD": 23,
                        "6062FC81": 27, "6F1E3810": 24}
_LEGEND_BASELINE_COUNTS = {"22E9526C": 2, "AB1DEDBA": 18, "E6DBD8F7": 23, "F0BF8FBD": 14}


def _post(port: int, photo: Path, repeat: int) -> tuple[int, dict, float, float]:
    request = Request(f"http://127.0.0.1:{port}/core/recognize", photo.read_bytes(),
                      {"Content-Type": "image/jpeg"})
    elapsed = []
    previous = None
    for _ in range(repeat):
        start = perf_counter()
        try:
            with urlopen(request, timeout=60) as response:
                status, payload = response.status, json.load(response)
        except HTTPError as error:
            with error:
                status, payload = error.code, json.load(error)
        elapsed.append(perf_counter() - start)
        if previous is not None and (status, payload) != previous:
            raise ValueError(f"{photo.name} 重复请求返回不一致")
        previous = status, payload
    return status, payload, median(elapsed), max(elapsed)


def _check_legend_payload(payload, expected_slots):
    """Check the serialized reconciliation and explicit unread-slot accounting."""
    counts = payload["counts"]
    legend = payload["legend"]
    listed = legend["counts"]
    unread = legend.get("unread_slots", [])
    expected_stats = []
    for code in sorted(counts.keys() | listed.keys() | {slot["code"] for slot in unread if slot["code"]}):
        recognized, printed = counts.get(code, 0), listed.get(code)
        expected_stats.append({"code": code, "recognized": recognized, "legend": printed,
                               "delta": recognized - printed if printed is not None else None})
    failures = []
    if payload["color_stats"] != expected_stats:
        failures.append("三栏应覆盖识别、已读及色号已知的未读图例")
    inconsistent = [item["code"] for item in expected_stats if item["delta"] not in (None, 0)]
    if legend["inconsistent_codes"] != inconsistent:
        failures.append("对账差值与报警色号不一致")
    missing = {item["code"]: item["legend"] for item in expected_stats if item["recognized"] == 0 and item["legend"]}
    hints = {hint["code"]: hint["missing_count"] for hint in payload["missing_color_hints"]}
    if missing != hints:
        failures.append("整色漏检与补格提示不一致")
    if expected_slots:
        positions = {(slot["row"], slot["column"]) for slot in unread}
        if (len(unread) + len(listed) != expected_slots or len(positions) != len(unread)
                or any(min(position) < 1 for position in positions)
                or any(slot["status"] != "not_found" or slot["code"] in listed for slot in unread)):
            failures.append("图例槽位未完整标出已读项及 not_found")
        status = "partial" if listed and unread else "available" if listed else "not_found"
        if legend["status"] != status:
            failures.append("图例状态与槽位读数不一致")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--baseline-port", type=int, help="同时请求基线服务，比较完整网格和图例")
    parser.add_argument("--baseline", choices=("visual", "cell-ocr", "legend-ocr"), default="visual",
                        help="选择取色、116/186 格内 OCR 或 171/186 图例 OCR 基线")
    parser.add_argument("--max-seconds", type=float, help="每张成功样本的 HTTP 延迟中位数上限")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--details", action="store_true", help="逐色打印识别数、OCR 数和差值")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 需要正整数")
    if args.baseline_port == args.port:
        parser.error("--baseline-port 需要与 --port 不同")
    if args.max_seconds is not None and not 0 < args.max_seconds < float("inf"):
        parser.error("--max-seconds 需要为有限正数")

    samples = Path(__file__).resolve().parent.parent / "docs" / "真实样本"
    failures = []
    by_type = {"截图": [0, 0], "拍屏": [0, 0]}
    baseline_hits = {"截图": 0, "拍屏": 0}
    legend_hits = legend_total = 0
    timings, baseline_timings = {}, {}
    slowest_success = 0.0
    successful = set()
    for prefix in sorted(_SCREENSHOTS.keys() | _SAMPLES.keys() | _CLIPPED):
        matches = list(samples.glob(f"{prefix}-*.jpg"))
        if len(matches) != 1:
            failures.append(f"{prefix} 应有 1 个样本文件，实际 {len(matches)} 个")
            continue
        photo, = matches
        if args.baseline_port is not None:
            baseline_status, baseline, baseline_elapsed, _ = _post(args.baseline_port, photo, args.repeat)
            baseline_timings[prefix] = baseline_elapsed
        status, payload, elapsed, slowest = _post(args.port, photo, args.repeat)
        timings[prefix] = elapsed
        if args.baseline_port is not None:
            print(f"{prefix} 基线 {baseline_elapsed:.3f}s，HTTP 增量 {elapsed - baseline_elapsed:+.3f}s", flush=True)
            geometry = ("columns", "rows", "x_lines", "y_lines", "image_to_grid", "error")
            legend_fields = ("status", "counts")
            legend_changed = any(payload.get("legend", {}).get(field) != baseline.get("legend", {}).get(field)
                                 for field in legend_fields)
            if (status != baseline_status or any(payload.get(field) != baseline.get(field) for field in geometry)
                    or (args.baseline != "legend-ocr" and legend_changed)):
                failures.append(f"{prefix} 网格或图例与基线不一致")
            if args.baseline == "legend-ocr" and payload.get("codes") != baseline.get("codes"):
                failures.append(f"{prefix} 完整格内色号矩阵与基线不一致")
        if status != 200:
            error = payload["error"]
            print(f"{prefix} {status} {elapsed:.3f}s {error['code']} · {error['message']}", flush=True)
            if prefix not in _CLIPPED or (status, error["code"]) != (422, "grid_detection_failed"):
                failures.append(f"{prefix} 返回意外错误 {status} {error['code']}")
            continue
        width, height = payload["columns"], payload["rows"]
        print(f"{prefix} {status} {elapsed:.3f}s {width}×{height} {payload['palette']} "
              f"legend={payload['legend']['status']}", flush=True)
        if prefix in _SCREENSHOTS:
            kind = "截图"
            size, labels, printed = _SCREENSHOTS[prefix]
            rows = [round(size[1] * part / 8) for part in range(1, 8)]
        elif prefix in _SAMPLES:
            kind = "拍屏"
            size, labels, printed = _SAMPLES[prefix]["size"], _SAMPLES[prefix]["labels"], ""
            rows = _SCORE_ROWS
        else:
            failures.append(f"{prefix} 为缺边拍屏，应返回 422 grid_detection_failed")
            continue
        successful.add(prefix)
        slowest_success = max(slowest_success, slowest)
        if args.max_seconds is not None and elapsed > args.max_seconds:
            failures.append(f"{prefix} HTTP 中位数 {elapsed:.3f}s 超过 {args.max_seconds:g}s")
        if (width, height) != size:
            failures.append(f"{prefix} 网格尺寸应为 {size[0]}×{size[1]}，实际 {width}×{height}")
            continue
        truth = [(row, int(col), code) for row, entries in zip(rows, labels, strict=True)
                 for col, code in (pair.split(":") for pair in entries.split())]
        hit = sum(payload["codes"][row - 1][col - 1] == code for row, col, code in truth)
        by_type[kind][0] += hit
        by_type[kind][1] += len(truth)
        before = None
        if (args.baseline_port is not None and baseline_status == 200
                and (baseline.get("columns"), baseline.get("rows")) == size):
            before = sum(baseline["codes"][row - 1][col - 1] == code for row, col, code in truth)
        if args.baseline in ("cell-ocr", "legend-ocr"):
            expected_before = (_LEGEND_OCR_BASELINE if args.baseline == "legend-ocr" else _CELL_OCR_BASELINE)[prefix]
            if before is not None and before != expected_before:
                failures.append(f"{prefix} 实测基线 {before} 格，应为 {expected_before} 格")
            before = expected_before if before is None else before
            if hit < expected_before:
                failures.append(f"{prefix} 命中 {hit} 格，低于基线 {expected_before} 格")
        comparison = ""
        if before is not None:
            baseline_hits[kind] += before
            comparison = f"（基线 {before}/{len(truth)}）"
        print(f"  印刷色号 {hit}/{len(truth)} ({hit / len(truth):.2%}){comparison}", flush=True)
        if "cell_ocr" in payload:
            ocr = payload["cell_ocr"]
            print(f"  格内 OCR {ocr['status']}，候选 {ocr['candidates']} 格 / {ocr['groups']} 组 / "
                  f"{ocr['batches']} 批，采用 {ocr['accepted']} 格，冲突 {ocr['conflicts']} 格", flush=True)
        expected = dict(pair.split(":") for pair in printed.split())
        actual = payload["legend"]["counts"]
        if args.baseline == "legend-ocr":
            failures.extend(f"{prefix} {failure}" for failure in _check_legend_payload(payload, len(expected)))
        if expected:
            correct = [code for code, count in actual.items() if str(count) == expected.get(code)]
            legend_hits += len(correct)
            legend_total += len(expected)
            missing = expected.keys() - actual.keys()
            wrong = actual.keys() - set(correct)
            print(f"  图例正确 {len(correct)}/{len(expected)}，返回 {len(actual)}，"
                  f"not_found {' '.join(sorted(missing)) or '—'}，误读 {' '.join(sorted(wrong)) or '—'}", flush=True)
            if args.baseline == "legend-ocr":
                expected_count = _LEGEND_BASELINE_COUNTS[prefix]
                if args.baseline_port is not None:
                    before_legend = baseline["legend"]["counts"]
                    if len(before_legend) != expected_count or any(str(count) != expected.get(code)
                                                                   for code, count in before_legend.items()):
                        failures.append(f"{prefix} 图例基线应为 {expected_count} 项正确读数")
                    if before_legend.keys() - actual.keys():
                        failures.append(f"{prefix} 图例退步，丢失基线色号 {sorted(before_legend.keys() - actual.keys())}")
                if wrong or len(correct) < expected_count:
                    failures.append(f"{prefix} 图例出现误读 {sorted(wrong)}，或低于基线 {expected_count} 项")
        if args.details:
            stats = {item["code"]: item for item in payload["color_stats"]}
            for code in sorted(stats.keys() | expected.keys()):
                item = stats.get(code, {"recognized": 0, "legend": None, "delta": None})
                legend = item["legend"] if item["legend"] is not None else "not_found"
                delta = item["delta"] if item["delta"] is not None else "—"
                print(f"  {code:4s} {item['recognized']:4d} {str(legend):>9s} {delta}", flush=True)

    if timings and successful:
        print(f"HTTP 成功图中位数 {median(timings[prefix] for prefix in successful):.3f}s，"
              f"全部 {len(timings)} 张中位数 {median(timings.values()):.3f}s，成功请求最大 {slowest_success:.3f}s")
        if baseline_timings:
            print(f"HTTP 基线成功图中位数 {median(baseline_timings[prefix] for prefix in successful):.3f}s，"
                  f"全部 {len(baseline_timings)} 张中位数 {median(baseline_timings.values()):.3f}s")
    total = [sum(counts) for counts in zip(*by_type.values())]
    for label, (hit, count) in (*by_type.items(), ("合计", total), ("图例", (legend_hits, legend_total))):
        if count:
            print(f"{label} {hit}/{count} ({hit / count:.2%})")
    if args.baseline_port is not None or args.baseline in ("cell-ocr", "legend-ocr"):
        for label, before in (*baseline_hits.items(), ("合计", sum(baseline_hits.values()))):
            hit, count = total if label == "合计" else by_type[label]
            if count:
                print(f"{label} 基线 {before}/{count} ({before / count:.2%})，"
                      f"变化 {(hit - before) / count * 100:+.2f} 个百分点")
    if args.baseline == "visual" and args.baseline_port is not None:
        if baseline_hits != {"截图": 42, "拍屏": 6}:
            failures.append("基线应复现截图 42/127、拍屏 6/59")
        if any(by_type[kind][0] < baseline_hits[kind] for kind in baseline_hits) or total[0] <= sum(baseline_hits.values()):
            failures.append("逐格色号命中率未达到取色基线比较要求")
    if args.baseline == "cell-ocr" and (total[1] != 186 or legend_total != 96 or legend_hits < 57):
        failures.append(f"同抽样需 186 格及 96 项图例，且图例至少命中 57 项。实际 {total[1]} 格和 {legend_hits}/{legend_total}")
    if args.baseline == "legend-ocr" and (total[1] != 186 or legend_total != 96 or legend_hits <= 57):
        failures.append(f"同抽样需 186 格及 96 项图例，且图例须提升。实际 {total[1]} 格和 {legend_hits}/{legend_total}")
    if failures:
        parser.exit(1, "回归失败\n" + "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
