# 豆小满图纸识别 API

署名 Astra

## 输入和运行

在项目根目录调用 `python3 -m core recognize`。输入为 Pillow 可解码的图纸图片路径，例如 PNG、JPEG 或 WebP。核心会应用 EXIF 方向并把透明区域合成到白底。

```bash
python3 -B -m core recognize pattern.png --palette mard-221
python3 -B -m core recognize pattern.jpg --palette palette.json --blank-code BLANK --output result.json
```

| 参数 | 约定 |
| --- | --- |
| `--palette` | `mard-221` 使用 MARD 基础社区参考色卡。`example` 为默认 16 色示例卡。自定义路径仍读取 `{"name":"色卡名","colors":[{"code":"A1","rgb":[255,255,255]}]}`。 |
| `--blank-code` | 可选。空格保留此色号并从颗数排除。色号须在所用色卡中，或者由 `--anchors` 提供确认为空格的格子，例如 `BLANK`。 |
| `--anchors` | 可选，仅用于 `recognize` 命令和下方 Python 接口。文件每项为 `{"row":1,"column":3,"code":"H7"}`，行列从 1 开始。 |
| `--threshold` | 可选，范围 `[0,1]`。置信度严格小于阈值或印刷色号与取色冲突的格子判为标红。JSON 的 `confidence_threshold` 返回实际生效的值。 |
| `--review-limit` | 可选，正整数，默认 `40`。可疑清单最多返回这么多条。 |
| `--expected-size` | 可选，已确认的列数×行数，例 `20x20`。自动检测的行列数与预期不符时报错。 |
| `--output` | 可选，UTF-8 JSON 输出路径。省略时输出到标准输出。 |

`--threshold` 默认 `0.70`。

```python
from io import BytesIO
from PIL import Image
from core.palette import load_palette
from core.recognition import recognize_pattern

def recognize_upload(image_bytes: bytes) -> dict:
    palette = load_palette("mard-221")
    with Image.open(BytesIO(image_bytes)) as image:
        return recognize_pattern(image, palette).to_payload(palette)
```

命令成功返回退出码 `0`。图像解码失败、参数无效或网格证据不足时返回 `2`，标准错误包含原因。Python 网格识别失败抛出 `core.grid.GridDetectionError`，它继承 `ValueError`。网格定位要求每个方向至少恢复三条格线，拟合格距至少 6 px。格线对齐冲突、疑似边界裁切和已知尺寸冲突均可触发网格失败。OCR 降级时仍可使用通过验证的网格结果。`photo` 入口继续接受照片及目标行列数。

`core-review-v7` 对有黑边的整页截图和拍屏先尝试定位四边，按外框拟合透视并保留校正后的页脚。网格内部按横纵三带独立验证格距和格数。四侧成对的灰色刻度带或可读的连续编号可用于剔除边缘坐标格。候选格距冲突时拒识。

规则图例可为密格提供同页印刷字形。该路径按格内上下带估计底色，以文字极性、归一化笔画和同组样本校正小字识别。仅在全部槽位读全且印刷总数等于非空格数时，才将此路径的预测和复核候选限制在图例色号内。槽位不完整或总数不符时返回 `partial`，保留全卡回退。图例颗数来自原图，逐色差值仍需核对。Dockerfile 增加 DejaVu Sans、Liberation Sans 和 Noto Sans 字体，供本地字形核验使用。缺少某个字体时跳过对应模板。

`recognize` 在常规网格定位失败后，会尝试拍屏照片预处理。它依据两轴格线周期定位图纸，校正透视，抑制高频摩尔纹并在亮度图上做局部对比度增强。验证边界和原图覆盖后裁掉外围区域，再用配置的色卡逐格取色。若发现边缘格未完整入镜，HTTP 返回 `422 grid_detection_failed` 并提示重拍。此分支按网格边界裁切，可能裁掉网格外的独立图例。

格内 OCR 在已验证的网格内按底色和印刷形状连接相邻格。相近的重复域共享一张代表裁片，每批最多提交 144 个裁片。拍屏从原图投影读取小字。重复小字按亚像素网格对齐后融合，再做局部对比度增强、灰度与二值多尺度批读。弱读数可用独立识别的图例色块或格角底色佐证，部分图例仍保留完整色卡候选。含可分笔画的重复色号可回读字母与数字。底色、字宽及笔画都相近的组可以相互佐证。只有本组也读到相应的整词或分字结果时才能采纳。经组间互证补出的色号不再作为其他组的参照。可信读数用于 `codes`、`counts` 和图例差值，证据不足时沿用 RGB 匹配。与 RGB 首选冲突的格优先进可疑清单。显式 `blank_code` 由取色规则判定，空白格跳过 OCR 并排除在颗数外。

MARD 内置卡读取 `data/colorcard.mard-221.json`，其中 220 个有社区 RGB 的色号参与匹配。H1 的 RGB 缺失。拍屏时可按清楚的格内标签提供本图校准格。每格取四角内侧的像素中位数，同一色号的多个校准格再取中位数。校准 RGB 只在该次识别中覆盖对应色号，其余色号继续使用色卡参考值。Python 参数为 `anchors={(1, 3): "H7"}`。CLI 示例使用一份校准格数组文件。

```bash
python3 -B -m core recognize pattern.jpg --palette mard-221 --anchors anchors.json --blank-code BLANK
```

## 本地 HTTP 服务

在项目根目录启动。`--host` 默认为 `127.0.0.1`，端口按 `--port`、环境变量 `PORT`、`8765` 的顺序取值。服务监听前会导入 NumPy、Pillow 和 OpenCV，并实际加载 Tesseract 英文模型。任一项失败会在标准错误输出原因并以退出码 `2` 结束。

```bash
python3 -B -m core.server
python3 -B -m core.server --port 8765 --palette mard-221
python3 -B -m core.server --port 8765 --palette palette.json --blank-code BLANK
```

| 请求 | 约定 |
| --- | --- |
| `GET /health` | 返回 HTTP 200，含 `status: "ok"`、默认 `confidence_threshold` 和 `review_limit`。 |
| `POST /core/recognize` | 支持 `image/*` 或 `application/octet-stream` 的原始图片字节、`application/json` 的 `{"image":"data:image/png;base64,…"}`，以及 `multipart/form-data` 的单个 `image` 文件字段。成功返回 HTTP 200 和下方 JSON。 |
| `POST /core/recognize?expected_columns=20&expected_rows=20` | 调用方可在已知实际尺寸时同时提供列数和行数。表单或 JSON 中的 `columns`、`rows` 是前端旧版占位字段，自动检测按图片进行。 |

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8765/health
curl --noproxy '*' -fsS -H 'Content-Type: image/png' --data-binary @pattern.png \
  'http://127.0.0.1:8765/core/recognize'
curl --noproxy '*' -fsS -F image=@pattern.png 'http://127.0.0.1:8765/core/recognize'
```

`/recognize` 也接受同样的请求。每张图片上限为 16 MiB、1,600 万像素。色卡和空白色号通过启动参数设置。HTTP 使用服务默认阈值，以响应字段为准。当前前端默认向 `http://127.0.0.1:8765/core/recognize` 上传原始图片。前端通过另一端口提供，例如 `python3 -m http.server 8001 --bind 127.0.0.1 --directory app`，服务可用 `--allow-origin http://127.0.0.1:8001` 放行对应源。前端收到网格失败时进入重拍或手动校正流程。

| HTTP | `error.code` | 说明 |
| ---: | --- | --- |
| 400 | `invalid_request` / `invalid_image` | 请求、图片 Data URL 或图片解码失败 |
| 404 | `not_found` | 路径不存在 |
| 408 | `request_timeout` | 接收图片超时 |
| 413 | `image_too_large` | 超过图片上限 |
| 415 | `unsupported_media_type` | 请求的内容类型不受支持 |
| 422 | `grid_detection_failed` | 网格证据不足或与已知尺寸冲突 |
| 503 | `ocr_unavailable` | 格内或图例识别无法使用 Tesseract OCR 或英文模型 |

## Render Docker 部署

在 Render 创建 Web Service，Language 选 `Docker`，Instance Type 选 `Free`。Root Directory 留空，Docker Build Context Directory 填 `.`，Dockerfile Path 填 `./core/Dockerfile`，Health Check Path 填 `/health`。Docker Command 留空，镜像启动后监听 `0.0.0.0` 和 Render 注入的 `PORT`，并通过 `--allow-origin` 放行 `https://shisanyue950901-beep.github.io`。参见 [Render Docker 部署](https://render.com/docs/docker)、[端口绑定](https://render.com/docs/web-services#port-binding)和[健康检查](https://render.com/docs/health-checks)。

格内 OCR 更新涉及 `core/cell_ocr.py`、`core/recognition.py` 和 `core/legend.py`。Dockerfile 依 `core/requirements.txt` 安装锁定依赖，经 `chmod -R a+rX /app/core /app/data` 确保 UID 65534 能进入目录并读取 Python 模块和色卡。可用 `/health` 和 `POST /core/recognize` 检查健康状态与 `model_version`。

部署镜像的启动命令默认加载 MARD 221 社区参考色卡。镜像包含该色卡和对应 MIT 许可。本地直接启动服务时可用 `--palette mard-221` 复现部署配置。

在项目根目录执行以下命令构建和运行镜像。

```bash
docker build -f core/Dockerfile -t douxiaoman-core .
docker run --rm -e PORT=10000 -p 127.0.0.1:10000:10000 douxiaoman-core
curl --noproxy '*' -fsS http://127.0.0.1:10000/health
```

安装好下方依赖后，可以直接复现部署启动命令。

```bash
PORT=10000 python3 -B -m core.server --host 0.0.0.0 \
  --palette mard-221 \
  --allow-origin https://shisanyue950901-beep.github.io
```

## 成功响应示例

```json
{
  "status": "ok",
  "model_version": "core-review-v7",
  "palette": "示例自定义色卡",
  "rows": 2,
  "columns": 3,
  "codes": [["S02", "BLANK", "S08"], ["S02", "S08", "S07"]],
  "counts": {"S02": 2, "S07": 1, "S08": 2},
  "confidence": [[0.99, 0.60, 0.97], [0.99, 0.96, 0.84]],
  "confidence_threshold": 0.70,
  "review_limit": 40,
  "suspicious_total": 1,
  "cell_ocr": {"status": "not_found", "candidates": 0, "groups": 0, "batches": 0, "accepted": 0, "conflicts": 0},
  "x_lines": [12, 32, 52, 72],
  "y_lines": [10, 30, 50],
  "image_to_grid": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "blank_code": "BLANK",
  "color_stats": [
    {"code": "S02", "recognized": 2, "legend": 2, "delta": 0},
    {"code": "S07", "recognized": 1, "legend": 1, "delta": 0},
    {"code": "S08", "recognized": 2, "legend": null, "delta": null},
    {"code": "S13", "recognized": 0, "legend": 1, "delta": -1}
  ],
  "legend": {
    "status": "available",
    "counts": {"S02": 2, "S07": 1, "S13": 1},
    "inconsistent_codes": ["S13"]
  },
  "low_confidence": [{"row": 1, "column": 2, "code": "BLANK", "confidence": 0.60}],
  "suspicious_cells": [
    {"row": 1, "column": 2, "code": "BLANK", "confidence": 0.60,
     "candidate_codes": ["BLANK", "S01", "S16"], "reasons": ["legend_mismatch"]}
  ],
  "missing_color_hints": [
    {"code": "S13", "missing_count": 1, "candidate_cells": [{"row": 1, "column": 2, "basis": "blank"}]}
  ]
}
```

### 色号矩阵和坐标

- `codes` 和 `confidence` 均为 `[rows][columns]`，数组下标从 `0` 开始。可疑格与补格提示的 `row`、`column` 从 `1` 开始，原点在图纸左上角。置信度是 `[0,1]` 内精确到三位小数的复核评分，数值越低越需要复核。
- 未指定 `blank_code` 和锚点时，规则印刷图中高亮且无明显文字的空格可返回 JSON `null`，不计入 `counts`。印有色号的白豆仍单独计数。调用方应先判断空格再查询色卡。显式空白色号的处理保持原样。
- `x_lines` 和 `y_lines` 是取色平面的像素边界，长度分别为 `columns + 1` 和 `rows + 1`。对应用了 EXIF 方向的原图点左乘 `image_to_grid`，把结果的前两个分量除以第三个分量，即得取色平面坐标。原图叠加层用该矩阵的逆变换投回四个格角。
- 前端用响应里的 `confidence_threshold` 画全量标红格，条件为 `confidence[row][column] < confidence_threshold`。默认复核区直接使用 `suspicious_cells`，清单标题可显示「共 {suspicious_total} 格，当前显示 {suspicious_cells.length} 格」。服务和 CLI 的默认值均来自 `core.recognition.DEFAULT_CONFIDENCE_THRESHOLD`。

### 图例校验和补格

- `counts` 是网格识别颗数。`color_stats` 是网格与图例中可确认色号的并集，按色号排序。三列依次显示 `recognized`、`legend`、`delta`。差值为识别减图例，负数表示少识别。图例颗数缺失时，`legend` 和 `delta` 均为 `null`。
- `legend.status` 为 `available` 时读到了可用记录。`partial` 表示部分色块未读出，或同一色号的 OCR 读数冲突，其余已确认项可用。`not_found` 表示未找到可确认的图例记录。截图中已定位但无法确认色号和颗数配对的槽位列在 `legend.unread_slots` 中，每项含从 1 开始的图例行列 `row` 和 `column`、`code`（未确认时为 `null`）及 `status: "not_found"`。存在未读槽位时才返回这个字段。
- Python 默认模式可返回 `unavailable`，表示候选图例区域存在而 OCR 或英文模型不可用。HTTP 服务遇到同类故障返回 `503 ocr_unavailable`。`inconsistent_codes` 仅列出差值非零的色号。
- 截图图例按底部色块槽位读取，支持横排的同块色号和颗数、浅底色块下方颗数及深底色块内双行。补读时分开核验字母和数字。横排检查括号与位数，浅底小字检查缩窄后的多次读数，深底双行用同张图已确认的数字字形核验颗数。颗数直接读取自图例。格内 OCR 以图例初读为辅助，低清小字还可借助补读确认的色号和颗数，须有格内印刷与格角底色佐证。通用图例在网格外搜索底部或侧栏的印刷文本，支持 `F13: 112`、`B5 × 33`、`C3 17` 等写法。解析以当前色卡为准。无图例时仍可以用置信度及候选色号完成复核。
- `cell_ocr.status` 为 `available` 时至少一格采用了印刷码。`not_found` 表示证据不足。`candidates` 是送读代表裁片覆盖的格数，`groups` 是初读的代表裁片数，`batches` 含补读在内实际提交给 Tesseract 的拼图张数。在同页字形匹配路径中，`groups` 为图例字形数，`candidates` 为参与比对的格数，格内未向 Tesseract 提交拼图时 `batches` 为 0。`accepted` 是采用印刷码的格数，包含由图例实测色块佐证的格子。`conflicts` 是其中与 RGB 首选不同的格数。Python 默认为可降级模式，OCR 故障以 `unavailable` 表示，`require_ocr=True` 时抛出 `OCRUnavailableError`。HTTP 返回 `503 ocr_unavailable`，CLI 以退出码 2 报错。
- `suspicious_cells` 优先列出 `cell_ocr_conflict`，同类按置信度升序，分数相同时按行列排序。`candidate_codes` 的首项为采用的色号，随后按 RGB 距离补齐至多 3 个候选。`reasons` 还可包含 `low_visual_confidence`、`color_shift`、`legend_mismatch`。旧 `low_confidence` 返回同一批坐标、色号及分数。`suspicious_total` 统计全部低于阈值或印刷色号冲突的格子。Python 调用方可用 `review_limit=None` 读取完整清单。
- 图例颗数大于 `0` 且网格识别颗数为 `0` 时生成 `missing_color_hints`。`candidate_cells` 根据显式空格（`blank`）或相似且过量的识别色（`color_similarity`）提供可复核位置。每色最多建议 `missing_count` 个位置，证据不足时坐标数组可为空。多个缺色提示的候选可重叠，由用户确认后编辑。

## 网格失败响应示例

```json
{
  "status": "error",
  "error": {
    "code": "grid_detection_failed",
    "message": "横向网格疑似裁切或边界漏检，请重新拍摄或校正"
  }
}
```

## 环境与验证

从项目根目录安装 Python 依赖及 Tesseract 英文模型。下列版本对应盲测报告。

```bash
python3 -m pip install --only-binary=:all: --target core/.deps -r core/requirements.txt
mkdir -p core/.tessdata
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata \
  -o core/.tessdata/eng.traineddata
export PYTHONPATH="$PWD/core/.deps${PYTHONPATH:+:$PYTHONPATH}"
export TESSDATA_PREFIX="$PWD/core/.tessdata"
python3 -B -m unittest discover -s core -v
python3 -B -m core.blind_test --include-reference --report core/盲测报告.md
```

OpenCV 提供几何矫正、格内文字预处理和图例色块去除。Python 默认降级模式在缺少 OpenCV 时仍可尝试轴对齐网格的取色。Linux 镜像使用 `tesserocr 2.9.1` wheel 内的 Tesseract 5.5.1，Docker 构建时校验 Debian 英文模型与盲测使用的 `tessdata_fast 4.1.0` 一致。依赖资料见 [OpenCV 许可证](https://opencv.org/license/)、[Tesseract 手册](https://tesseract-ocr.github.io/tessdoc/) 和 [tessdata_fast 模型](https://github.com/tesseract-ocr/tessdata_fast)。
