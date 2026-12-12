"""运行 `python3 -m core` 导出图纸 JSON。"""

import argparse
import json
from pathlib import Path

from PIL import Image

from .legend import OCRUnavailableError
from .palette import load_palette
from .recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT, photo_to_pattern, recognize_pattern


def _size(value: str) -> tuple[int, int]:
    try:
        columns, rows = (int(part) for part in value.lower().split("x"))
        if min(columns, rows) >= 1:
            return columns, rows
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("格数格式为宽x高，两个方向均须为正整数，例如 52x52")


def _anchors(path: Path) -> dict[tuple[int, int], str]:
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("校准 JSON 需要非空数组，每项为 row、column、code")
    anchors = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"row", "column", "code"}:
            raise ValueError("每个校准格需要 row、column、code")
        row, column, code = item["row"], item["column"], item["code"]
        if (type(row) is not int or type(column) is not int or min(row, column) < 1
                or not isinstance(code, str) or not code.strip() or (row, column) in anchors):
            raise ValueError("校准格须有唯一的正整数行列坐标和非空色号")
        anchors[row, column] = code
    return anchors


def main() -> None:
    parser = argparse.ArgumentParser(description="拼豆照片转图纸与已有图纸识别")
    commands = parser.add_subparsers(dest="command", required=True)
    photo = commands.add_parser("photo", help="照片转图纸")
    photo.add_argument("--size", required=True, type=_size, help="目标宽x高（列x行），例如 52x52")
    recognize = commands.add_parser("recognize", help="自动识别已有带网格的图纸")
    recognize.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD,
                           help=f"低置信度阈值，默认 {DEFAULT_CONFIDENCE_THRESHOLD:.2f}")
    recognize.add_argument("--review-limit", type=int, default=DEFAULT_REVIEW_LIMIT,
                           help=f"最多输出多少条待复核格，默认 {DEFAULT_REVIEW_LIMIT}")
    recognize.add_argument("--expected-size", type=_size, help="已确认的列x行。自动检测结果不符时返回错误")
    recognize.add_argument("--blank-code", help="将此色卡色号视为空格，识别矩阵保留该值但颗数不计入")
    recognize.add_argument("--anchors", type=Path, help="本图已确认的校准格 JSON，行列从 1 开始")
    for command in (photo, recognize):
        command.add_argument("image", type=Path, help="输入图片路径")
        command.add_argument("--palette", default="example", help="内置色卡 mard-221、example（默认）或自定义 JSON 路径")
        command.add_argument("--output", type=Path, help="输出 JSON 路径，默认写入标准输出")
    args = parser.parse_args()

    try:
        palette = load_palette(args.palette)
        with Image.open(args.image) as image:
            if args.command == "photo":
                pattern = photo_to_pattern(image, *args.size, palette)
            else:
                pattern = recognize_pattern(image, palette, args.threshold, blank_code=args.blank_code,
                                            review_limit=args.review_limit, expected_size=args.expected_size,
                                            require_ocr=True,
                                            anchors=_anchors(args.anchors) if args.anchors else None)
        payload = json.dumps(pattern.to_payload(palette), ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
    except (OSError, ValueError, Image.DecompressionBombError, OCRUnavailableError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    main()
