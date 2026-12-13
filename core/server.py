"""用标准库 HTTP 服务提供图纸识别与形象图转换。"""

from __future__ import annotations

import argparse
import base64
from email import policy
from email.parser import BytesParser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from io import BytesIO
import json
import os
import re
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

if TYPE_CHECKING:
    from .palette import Palette


_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_JSON_BYTES = ((_MAX_IMAGE_BYTES + 2) // 3) * 4 + 4096
_MAX_FORM_BYTES = _MAX_IMAGE_BYTES + 64 * 1024
_MAX_PIXELS = 16_000_000
_DATA_URL = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,")
_RECOGNIZE_PATHS = {"/recognize", "/core/recognize"}
_CONVERT_PATHS = {"/convert", "/core/convert"}
_POST_PATHS = _RECOGNIZE_PATHS | _CONVERT_PATHS


class RequestError(ValueError):
    def __init__(self, status: HTTPStatus, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class RecognitionHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, palette: Palette, blank_code: str | None, allow_origin: str | None, **kwargs):
        self.palette = palette
        self.blank_code = blank_code
        self.allow_origin = allow_origin
        super().__init__(*args, **kwargs)

    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def _reply(self, status: HTTPStatus, payload: dict | None = None):
        self.send_response(status)
        if self.allow_origin is not None:
            self.send_header("Access-Control-Allow-Origin", self.allow_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
        if payload is None:
            self.end_headers()
            return
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, code: str, message: str):
        self._reply(status, {"status": "error", "error": {"code": code, "message": message}})

    def do_GET(self):
        if self.path != "/health":
            self._error(HTTPStatus.NOT_FOUND, "not_found", "没有这个接口")
            return
        from .recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT

        self._reply(HTTPStatus.OK, {
            "status": "ok",
            "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "review_limit": DEFAULT_REVIEW_LIMIT,
        })

    def do_OPTIONS(self):
        if urlsplit(self.path).path not in _POST_PATHS:
            self._error(HTTPStatus.NOT_FOUND, "not_found", "没有这个接口")
            return
        self._reply(HTTPStatus.NO_CONTENT)

    def _read_image(self, fields: dict | None = None) -> bytes:
        media_type = self.headers.get_content_type()
        limits = {"application/json": _MAX_JSON_BYTES, "multipart/form-data": _MAX_FORM_BYTES,
                  "application/octet-stream": _MAX_IMAGE_BYTES}
        limit = _MAX_IMAGE_BYTES if media_type.startswith("image/") else limits.get(media_type)
        if limit is None:
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type",
                               "请发送图片字节、图片表单或包含图片 Data URL 的 JSON")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,18}", lengths[0]):
            raise RequestError(HTTPStatus.BAD_REQUEST, "invalid_request", "请求需要有效的 Content-Length")
        length = int(lengths[0])
        if length > limit:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "image_too_large", "图片超过上传大小限制")
        body = self.rfile.read(length)
        if len(body) != length:
            raise RequestError(HTTPStatus.BAD_REQUEST, "invalid_request", "请求正文不完整")
        if media_type == "application/json":
            payload = json.loads(body)
            url = payload.get("image") if isinstance(payload, dict) else None
            prefix = _DATA_URL.match(url) if isinstance(url, str) else None
            if prefix is None:
                raise ValueError("image 必须是 Base64 编码的图片 Data URL")
            if fields is not None:
                for name, value in payload.items():
                    if name != "image":
                        fields.setdefault(name, []).append(value)
            body = base64.b64decode(url[prefix.end():], validate=True)
        elif media_type == "multipart/form-data":
            content_type = self.headers["Content-Type"]
            if "\r" in content_type or "\n" in content_type:
                raise ValueError("图片表单的 Content-Type 无效")
            form = BytesParser(policy=policy.default).parsebytes(
                f"Content-Type: {content_type}\r\n\r\n".encode("ascii") + body)
            parts = [part for part in form.iter_parts() if part.get_param("name", header="Content-Disposition") == "image"]
            if form.defects or len(parts) != 1 or parts[0].is_multipart():
                raise ValueError("图片表单需要一个 image 文件字段")
            if fields is not None:
                for part in form.iter_parts():
                    if part is parts[0]:
                        continue
                    name = part.get_param("name", header="Content-Disposition")
                    if not name or part.is_multipart() or part.get_filename() is not None:
                        raise ValueError("转换参数须为简单表单字段")
                    fields.setdefault(name, []).append(part.get_payload(decode=True).decode("utf-8"))
            body = parts[0].get_payload(decode=True)
        if len(body) > _MAX_IMAGE_BYTES:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "image_too_large", "图片超过上传大小限制")
        return body

    def do_POST(self):
        endpoint = urlsplit(self.path)
        if endpoint.path not in _POST_PATHS:
            self._error(HTTPStatus.NOT_FOUND, "not_found", "没有这个接口")
            return
        converting = endpoint.path in _CONVERT_PATHS
        try:
            query = parse_qs(endpoint.query, keep_blank_values=True)
            expected_size = None
            if not converting and ("expected_columns" in query or "expected_rows" in query):
                columns, rows = query.get("expected_columns", []), query.get("expected_rows", [])
                if len(columns) != 1 or len(rows) != 1 or min(int(columns[0]), int(rows[0])) < 2:
                    raise ValueError("expected_columns 与 expected_rows 须同时给出，且均为至少 2 的整数")
                expected_size = int(columns[0]), int(rows[0])
            image_bytes = self._read_image(query if converting else None)
            if converting and any(len(values) != 1 for values in query.values()):
                raise RequestError(HTTPStatus.BAD_REQUEST, "invalid_request", "转换参数不能重复")
        except RequestError as exc:
            self._error(exc.status, exc.code, str(exc))
            return
        except ValueError:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_request", "请求参数或图片上传格式无效")
            return
        except TimeoutError:
            self._error(HTTPStatus.REQUEST_TIMEOUT, "request_timeout", "接收图片超时")
            return

        from PIL import Image

        from .grid import GridDetectionError
        from .legend import OCRUnavailableError
        from .recognition import recognize_pattern

        try:
            with Image.open(BytesIO(image_bytes)) as image:
                if image.width * image.height > _MAX_PIXELS:
                    raise Image.DecompressionBombError()
                image.load()
        except Image.DecompressionBombError:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "image_too_large", "图片超过 1600 万像素")
            return
        except (OSError, ValueError, SyntaxError):
            self._error(HTTPStatus.BAD_REQUEST, "invalid_image", "无法解码图片")
            return

        if converting:
            from .convert import SubjectNotFound, convert_image

            try:
                payload = convert_image(image, **{name: values[0] for name, values in query.items()})
            except SubjectNotFound as exc:
                self._error(HTTPStatus.UNPROCESSABLE_ENTITY, "subject_not_found", str(exc))
                return
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, "invalid_request", str(exc))
                return
            self._reply(HTTPStatus.OK, payload)
            return

        try:
            result = recognize_pattern(image, self.palette, blank_code=self.blank_code, expected_size=expected_size,
                                       require_ocr=True)
        except GridDetectionError as exc:
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, "grid_detection_failed", str(exc))
            return
        except OCRUnavailableError as exc:
            self.log_error("%s (%s)", exc, exc.__cause__)
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "ocr_unavailable", str(exc))
            return
        self._reply(HTTPStatus.OK, result.to_payload(self.palette))


def _check_dependencies() -> None:
    for package, module in (("numpy", "numpy"), ("Pillow", "PIL.Image"), ("opencv-python-headless", "cv2")):
        try:
            import_module(module)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"无法加载识别依赖 {package}，请安装 core/requirements.txt 中的锁定版本：{exc}") from exc

    from .legend import open_english_ocr

    try:
        with open_english_ocr():
            pass
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"无法初始化 OCR，请检查 tesserocr、英文模型 eng.traineddata 和 TESSDATA_PREFIX：{exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="豆小满图纸识别与形象图转换服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8765"),
                        help="监听端口，默认使用 PORT，未设置时为 8765")
    parser.add_argument("--palette", default="example", help="内置色卡 mard-221、example（默认）或自定义 JSON 路径")
    parser.add_argument("--blank-code", help="视为空格的色卡色号")
    parser.add_argument("--allow-origin", help="允许跨源访问的前端 origin，例如 http://127.0.0.1:8000")
    args = parser.parse_args()
    try:
        _check_dependencies()
        from .palette import load_palette

        palette = load_palette(args.palette)
        if args.blank_code is not None and args.blank_code not in {color.code for color in palette.colors}:
            raise ValueError("空白色号必须在所用色卡中")
        if args.allow_origin is not None and not re.fullmatch(r"https?://[a-zA-Z0-9.-]+(?::[0-9]+)?",
                                                              args.allow_origin):
            raise ValueError("allow-origin 须为一个 HTTP 或 HTTPS origin")
        handler = partial(RecognitionHandler, palette=palette, blank_code=args.blank_code,
                          allow_origin=args.allow_origin)
        server = ThreadingHTTPServer((args.host, args.port), handler)
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        parser.exit(2, f"错误：{exc}\n")
    with server:
        print(f"识别服务运行于 http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
