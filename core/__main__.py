"""运行 `python3 -m core` 导出图纸 JSON。"""

import argparse
import json
from pathlib import Path

from PIL import Image

from .palette import EXAMPLE_PALETTE, Palette
from .recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT, photo_to_pattern, recognize_pattern


def _size(value: str) -> tuple[int, int]:
    try:
        columns, rows = (int(part) for part in value.lower().split("x"))
        if min(columns, rows) >= 1:
            return columns, rows
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("格数格式为宽x高，两个方向均须为正整数，例如 52x52")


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
    for command in (photo, recognize):
        command.add_argument("image", type=Path, help="输入图片路径")
        command.add_argument("--palette", type=Path, help="自定义色卡 JSON，默认使用内置示例色卡")
        command.add_argument("--output", type=Path, help="输出 JSON 路径，默认写入标准输出")
    args = parser.parse_args()

    try:
        palette = Palette.from_json(args.palette) if args.palette else EXAMPLE_PALETTE
        with Image.open(args.image) as image:
            if args.command == "photo":
                pattern = photo_to_pattern(image, *args.size, palette)
            else:
                pattern = recognize_pattern(image, palette, args.threshold, blank_code=args.blank_code,
                                            review_limit=args.review_limit, expected_size=args.expected_size)
        payload = json.dumps(pattern.to_payload(palette), ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    main()
