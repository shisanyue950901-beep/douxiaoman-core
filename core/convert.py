"""将没有网格的形象图转换为 MARD 拼豆图纸。"""

from __future__ import annotations

import re
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from .cell_ocr import CellOCR
from .legend import Legend
from .palette import Palette, _rgb_to_lab, load_palette
from .recognition import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_REVIEW_LIMIT, ColorStat, Recognition


BLANK = "BLANK"
OUTLINE = "H7"


class SubjectNotFound(ValueError):
    """指定去底但没有分离出主体，或没有足够的不透明像素。"""


def _integer(value, name: str, low: int, high: int) -> int:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,3}", value):
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} 须为 {low} 到 {high} 的整数")
    return value


def _boolean(value, name: str) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
        return value.lower() in ("true", "1")
    raise ValueError(f"{name} 须为 true 或 false")


def parse_options(params: dict) -> dict:
    """校验查询串、JSON 或表单的同一套转换参数。"""
    if params.keys() - {"size", "max_colors", "background", "outline", "denoise", "mode"}:
        raise ValueError("未知转换参数，可用 size、max_colors、background、outline、denoise、mode")
    size = params.get("size", 78)
    dimensions = size.lower().split("x") if isinstance(size, str) else [size]
    if len(dimensions) not in (1, 2):
        raise ValueError("size 须为边长或宽x高")
    columns = _integer(dimensions[0], "size", 8, 208)
    rows = _integer(dimensions[-1], "size", 8, 208)
    short = min(columns, rows)
    default_colors = 16 if short < 40 else 24 if short <= 64 else 32
    background = params.get("background", "auto")
    if background not in ("auto", "keep", "remove"):
        raise ValueError("background 须为 auto、keep 或 remove")
    mode = params.get("mode", "auto")
    if mode not in ("auto", "general", "portrait"):
        raise ValueError("mode 须为 auto、general 或 portrait")
    return dict(columns=columns, rows=rows, background=background, mode=mode,
                max_colors=_integer(params.get("max_colors", default_colors), "max_colors", 1, 221),
                outline=_boolean(params.get("outline", False), "outline"),
                denoise=_boolean(params.get("denoise", True), "denoise"))


def _border(field):
    return np.concatenate((field[0], field[-1], field[:, 0], field[:, -1]))


def _outside(candidate: np.ndarray) -> np.ndarray:
    """仅从四边连通的部分取背景，保留封闭轮廓里的同色填充。"""
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    exterior = np.zeros(count, dtype=bool)
    exterior[_border(labels)] = True
    exterior[0] = False
    return exterior[labels]


def _cutout(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    # OpenCV 的 8 位 Lab 将亮度拉伸到了 0..255。
    base = np.median(_border(lab), axis=0).astype(np.float32)
    delta = lab - base
    delta[:, :, 0] *= 100 / 255
    distance = np.linalg.norm(delta, axis=2)
    spread = np.percentile(_border(distance), 95)
    if spread <= 2:
        return ~_outside(distance <= 4), "border"

    # 渐变棚拍底色会随位置变化。平滑且连到边界的区域作为背景种子。
    kernel = np.ones((3, 3), np.uint8)
    gradient = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, kernel).max(axis=2)
    smooth = _outside((gradient <= 7) & (distance < max(22, spread + 10)))
    seeds = np.where(smooth, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    seeds[cv2.erode(smooth.astype(np.uint8), kernel, iterations=2) != 0] = cv2.GC_BGD
    if smooth.mean() < 0.05:
        # 纹理复杂的照片没有足够的平滑背景，改用外圈估计背景分布。
        h, w = smooth.shape
        y, x = max(1, h // 20), max(1, w // 20)
        seeds.fill(cv2.GC_PR_BGD)
        seeds[y:-y, x:-x] = cv2.GC_PR_FGD
        seeds[[0, -1], :] = seeds[:, [0, -1]] = cv2.GC_BGD

    foreground = np.count_nonzero(seeds == cv2.GC_PR_FGD)
    if min(foreground, seeds.size - foreground) < 5:
        return ~smooth, "border"
    # GrabCut 用 k-means 初始化。固定当前请求线程的种子以便重复转换。
    cv2.setRNGSeed(42)
    cv2.grabCut(rgb, seeds, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
    mask = (seeds & 1) != 0
    # 明亮平滑的底面上，接触阴影会被图割粘到主体上。只清理与底面
    # 色度接近、沿亮度缓变且通向背景的窄带，避免吞掉整块灰色主体。
    if base[0] > 160 and smooth.mean() > 0.2:
        neutral = np.linalg.norm(delta[:, :, 1:], axis=2) < 5.5
        shadow = (gradient < 70) & (lab[:, :, 0] > base[0] * 0.4)
        # 脚间狭缝沿竖向仍是缓变的底面，横向却可能紧靠深色鞋边。
        _, top, _, height = cv2.boundingRect(mask.astype(np.uint8))
        foot = top + round(height * 0.9)
        vertical = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_GRADIENT, kernel[:, :1])
        # 仅放宽夹在两道暗边之间的窄缝，避免削掉鞋面等反光。
        dark = (lab[:, :, 0] < base[0] * 0.33).astype(np.uint8)
        narrow = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8)) != 0
        shadow[foot:] |= narrow[foot:] & (vertical[foot:] < 82) & (lab[foot:, :, 0] > base[0] * 0.36)
        shadow &= neutral & (delta[:, :, 0] < 2)
        trimmed = mask & ~_outside(~mask | shadow)
        if trimmed.sum() > 0.9 * mask.sum():
            mask = trimmed
    return mask, "grabcut"


def _despeckle(mask: np.ndarray) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    areas[0] = 0
    return (areas > areas.max() * 0.002)[labels]


def _refine_edge(rgba: Image.Image, mask: np.ndarray) -> Image.Image:
    """在原采样分辨率上沿窄边比较局部前后景色，恢复抗锯齿并减轻底色晕边。"""
    alpha = cv2.resize(mask.astype(np.float32), rgba.size, interpolation=cv2.INTER_LINEAR)
    core = alpha >= 0.5
    kernel = np.ones((3, 3), np.uint8)
    band = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_GRADIENT, kernel, iterations=2) != 0
    rgb = np.asarray(rgba)[:, :, :3]

    def local_color(region):
        sure = cv2.erode(region.astype(np.uint8), kernel)
        count = cv2.boxFilter(sure, cv2.CV_32F, (9, 9), normalize=False)[band]
        total = cv2.boxFilter(rgb * sure[:, :, None], cv2.CV_32F, (9, 9), normalize=False)[band]
        return total / np.maximum(count[:, None], 1), count

    fg, n_fg = local_color(core)
    bg, n_bg = local_color(~core)
    # 颜色不像两侧混合时（发丝、描线、纹理），沿用原图割。
    diff = fg - bg
    strength = (diff * diff).sum(axis=1)
    point = rgb[band] - bg
    fraction = np.clip((point * diff).sum(axis=1) / np.maximum(strength, 1), 0, 1)
    residual = np.linalg.norm(point - fraction[:, None] * diff, axis=1)
    valid = (n_fg >= 4) & (n_bg >= 4) & (strength > 24**2) & (residual < 24)
    alpha[band] = np.where(valid, fraction, alpha[band])
    # 极淡的混色不应扩大包围盒。
    alpha[alpha < 0.2] = 0
    clean = np.array(rgba)
    blend = (valid * (1 - fraction))[:, None]
    clean[band, :3] = np.rint(rgb[band] + (fg - rgb[band]) * blend)
    clean[:, :, 3] = np.rint(alpha * 255)
    return Image.fromarray(clean)


def _find_face_eyes(eye_det: cv2.CascadeClassifier, eye_glass_det: cv2.CascadeClassifier,
                    plane: np.ndarray, fx: int, fy: int, fw: int, fh: int) -> list[tuple[int, int, int, int]]:
    """在检测到的人脸上半区定位左右双眼框，最多返回左右各一。"""
    uh = max(12, int(fh * 0.62))
    upper = plane[fy:fy + uh, fx:fx + fw]
    min_eye = (max(8, int(fw * 0.10)), max(8, int(fh * 0.08)))
    eyes = eye_det.detectMultiScale(upper, scaleFactor=1.08, minNeighbors=3, minSize=min_eye) if not eye_det.empty() else ()
    if len(eyes) < 2 and not eye_glass_det.empty():
        alt_eyes = eye_glass_det.detectMultiScale(upper, scaleFactor=1.08, minNeighbors=3, minSize=min_eye)
        if len(alt_eyes) > len(eyes):
            eyes = alt_eyes
    left_best = right_best = None
    for ex, ey, ew, eh in eyes:
        ecx = (ex + ew * 0.5) / fw
        ecy = (ey + eh * 0.5) / fh
        if not (0.16 <= ecy <= 0.56 and 0.10 <= ecx <= 0.90 and ew <= fw * 0.42 and eh <= fh * 0.32):
            continue
        if ecx < 0.48:
            dist = abs(ecx - 0.30) + abs(ecy - 0.36)
            if left_best is None or dist < left_best[0]:
                left_best = (dist, (fx + int(ex), fy + int(ey), int(ew), int(eh)))
        elif ecx > 0.52:
            dist = abs(ecx - 0.70) + abs(ecy - 0.36)
            if right_best is None or dist < right_best[0]:
                right_best = (dist, (fx + int(ex), fy + int(ey), int(ew), int(eh)))
    found = []
    if left_best is not None:
        found.append(left_best[1])
    if right_best is not None:
        found.append(right_best[1])
    return found


def _detect_portrait_meta(image: Image.Image, explicit: bool = False):
    """在实景人像上检测主脸包围盒、头部倾角与双眼位置，坐标对应 EXIF 校正后的原图。"""
    w, h = image.size
    if min(w, h) < 96:
        return None
    scale = min(1.0, 1024 / max(w, h))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small = image.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    arr = np.asarray(small)
    if not explicit:
        # 透明底素材、纯色底插画及平滑棚拍单色/渐变底玩偶图保持原有通用通道，避免误切入人像裁剪。
        if "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 128:
            return None
        lab_border = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        base = np.median(_border(lab_border), axis=0).astype(np.float32)
        delta = lab_border - base
        delta[:, :, 0] *= 100 / 255
        dist = np.linalg.norm(delta, axis=2)
        spread = float(np.percentile(_border(dist), 95))
        if spread <= 2:
            return None
        grad = cv2.morphologyEx(lab_border, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2)
        smooth = _outside((grad <= 7) & (dist < max(22.0, spread + 10.0)))
        if spread < 20.0 and float(smooth.mean()) > 0.35:
            return None

    haars = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if not haars:
        return None
    cascades = {}
    eye_det = cv2.CascadeClassifier(haars + "haarcascade_eye.xml")
    eye_glass_det = cv2.CascadeClassifier(haars + "haarcascade_eye_tree_eyeglasses.xml")
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # 主路径在 auto 与显式 portrait 间共用，确保两者在同一清晰人像上逐字节一致：
    # 正立灰度 -> 正立 CLAHE（暗光） -> ±16° 倾斜灰度/CLAHE（歪头/全身/镜面，须眼部二次核验防误触）。
    stages = [
        ("haarcascade_frontalface_alt2.xml", 0, "gray", 5, 0.16, 0.40, False),
        ("haarcascade_frontalface_alt2.xml", 0, "clahe", 5, 0.14, 0.40, True),
        ("haarcascade_frontalface_alt2.xml", -16, "gray", 5, 0.14, 0.40, True),
        ("haarcascade_frontalface_alt2.xml", 16, "gray", 5, 0.14, 0.40, True),
        ("haarcascade_frontalface_alt2.xml", -16, "clahe", 5, 0.14, 0.40, True),
        ("haarcascade_frontalface_alt2.xml", 16, "clahe", 5, 0.14, 0.40, True),
    ]
    if explicit:
        stages.extend([
            ("haarcascade_frontalface_alt2.xml", 0, "eq", 4, 0.10, 0.22, False),
            ("haarcascade_frontalface_alt.xml", 0, "gray", 4, 0.10, 0.22, False),
            ("haarcascade_frontalface_alt.xml", 0, "eq", 4, 0.10, 0.22, False),
            ("haarcascade_frontalface_default.xml", 0, "gray", 4, 0.10, 0.22, False),
            ("haarcascade_frontalface_alt.xml", -16, "clahe", 4, 0.10, 0.22, False),
            ("haarcascade_frontalface_alt.xml", 16, "clahe", 4, 0.10, 0.22, False),
        ])

    rotated_cache = {}
    for xml, angle, mode_plane, min_neighbors, min_ratio, min_skin, need_eye in stages:
        detector = cascades.get(xml)
        if detector is None:
            detector = cv2.CascadeClassifier(haars + xml)
            cascades[xml] = detector
        if detector.empty():
            continue
        if angle not in rotated_cache:
            if angle == 0:
                rarr, inv_m = arr, None
            else:
                mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
                rarr = cv2.warpAffine(arr, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                inv_m = cv2.invertAffineTransform(mat)
            rgray = cv2.cvtColor(rarr, cv2.COLOR_RGB2GRAY)
            rycrcb = cv2.cvtColor(rarr, cv2.COLOR_RGB2YCrCb)
            rotated_cache[angle] = {"gray": rgray, "ycrcb": rycrcb, "inv_m": inv_m}
        entry = rotated_cache[angle]
        rgray = entry["gray"]
        if mode_plane not in entry:
            if mode_plane == "clahe":
                entry["clahe"] = clahe_op.apply(rgray)
            elif mode_plane == "eq":
                entry["eq"] = cv2.equalizeHist(rgray)
        plane = entry[mode_plane]
        ycrcb = entry["ycrcb"]
        inv_m = entry["inv_m"]

        min_side = max(24, int(min(sw, sh) * min_ratio))
        faces = detector.detectMultiScale(plane, scaleFactor=1.08, minNeighbors=min_neighbors,
                                          minSize=(min_side, min_side))
        best = None
        for fx, fy, fw, fh in faces:
            roi = ycrcb[fy:fy + fh, fx:fx + fw]
            # 兼容冷光/阴天欠曝肤色的宽松 YCrCb 肤色区间，剔除纯图案误检。
            skin_ratio = float(
                ((roi[:, :, 1] >= 125) & (roi[:, :, 1] <= 178)
                 & (roi[:, :, 2] >= 75) & (roi[:, :, 2] <= 140)).mean()
            )
            if skin_ratio < min_skin:
                continue
            # 排除高对比网格/印刷图误检：真人脸部有平滑肤色而非极端单色块。
            if float(rgray[fy:fy + fh, fx:fx + fw].std()) < 10.0:
                continue
            if "clahe" not in entry:
                entry["clahe"] = clahe_op.apply(rgray)
            eyes = _find_face_eyes(eye_det, eye_glass_det, entry["clahe"], int(fx), int(fy), int(fw), int(fh))
            if need_eye and len(eyes) < 1:
                continue
            cx, cy = fx + fw * 0.5, fy + fh * 0.5
            if inv_m is not None:
                ocx = float(inv_m[0, 0] * cx + inv_m[0, 1] * cy + inv_m[0, 2])
                ocy = float(inv_m[1, 0] * cx + inv_m[1, 1] * cy + inv_m[1, 2])
            else:
                ocx, ocy = float(cx), float(cy)
            dist = float(np.hypot(ocx / sw - 0.5, ocy / sh - 0.42))
            # 居中大脸加权，镜面场景优先锁定中央主体真脸而非两侧小倒影。
            center_w = max(0.25, 1.25 - 0.8 * dist)
            eye_w = 1.0 + 0.15 * min(2, len(eyes))
            score = (fw * fh) / (sw * sh) * center_w * (0.5 + skin_ratio) * eye_w
            mapped_eyes = []
            for ex, ey, ew, eh in eyes:
                ecx, ecy = ex + ew * 0.5, ey + eh * 0.5
                if inv_m is not None:
                    oecx = float(inv_m[0, 0] * ecx + inv_m[0, 1] * ecy + inv_m[0, 2])
                    oecy = float(inv_m[1, 0] * ecx + inv_m[1, 1] * ecy + inv_m[1, 2])
                else:
                    oecx, oecy = float(ecx), float(ecy)
                mapped_eyes.append((oecx / scale, oecy / scale, ew / scale, eh / scale))
            face_box = ((ocx - fw * 0.5) / scale, (ocy - fh * 0.5) / scale, fw / scale, fh / scale)
            if best is None or score > best[0]:
                best = (score, (face_box, float(angle), mapped_eyes))
        if best is not None:
            return best[1]
    return None


def _detect_portrait_face(image: Image.Image, explicit: bool = False) -> tuple[float, float, float, float] | None:
    """在实景人像上检测主脸包围盒 (x, y, w, h)，坐标对应 EXIF 校正后的原图。"""
    meta = _detect_portrait_meta(image, explicit=explicit)
    return meta[0] if meta is not None else None


def _is_wide_portrait(size: tuple[int, int], face: tuple[float, float, float, float]) -> bool:
    """判断是否为全身或广角/镜面构图：脸宽占比小且头顶已近画面上沿，不应强行半身裁切。"""
    w, h = size
    _, fy, fw, _ = face
    return (fw / max(1, w) < 0.30) and (fy / max(1, h) < 0.18)


def _portrait_crop_box(size: tuple[int, int], face: tuple[float, float, float, float],
                       columns: int, rows: int) -> tuple[int, int, int, int]:
    """按人脸包围盒裁出半身人像主构图，保证头顶留白与肩胸比例并剔除远景杂物。"""
    w, h = size
    fx, fy, fw, fh = face
    cx = fx + fw * 0.5
    y1 = fy - 0.68 * fh
    y2 = fy + 2.55 * fh
    crop_h = min(float(h), max(y2 - y1, 2.2 * fh))
    y1 = max(0.0, min(y1, h - crop_h))
    y2 = y1 + crop_h
    aspect = float(np.clip(columns / max(1, rows), 0.65, 1.55))
    crop_w = min(float(w), max(crop_h * aspect, 2.6 * fw))
    x1 = max(0.0, min(cx - crop_w * 0.5, w - crop_w))
    x2 = x1 + crop_w
    left, top = int(round(x1)), int(round(y1))
    right, bottom = max(left + 1, min(w, int(round(x2)))), max(top + 1, min(h, int(round(y2))))
    return left, top, right, bottom


def _portrait_cutout(rgb: np.ndarray, face: tuple[float, float, float, float],
                     wide_scene: bool = False) -> tuple[np.ndarray, str]:
    """结合人脸解剖先验与 GrabCut 分离复杂背景人像，兼容半身与镜面/全身构图。"""
    wh, ww = rgb.shape[:2]
    fx, fy, fw, fh = face
    cx, cy = fx + fw * 0.5, fy + fh * 0.5
    lab8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:wh, 0:ww].astype(np.float32)

    seeds = np.full((wh, ww), cv2.GC_PR_BGD, dtype=np.uint8)
    # 1. 头顶发量与平滑肩胸轮廓作为可能前景，不设尖锐拐角。
    head_el = ((xx - cx) / (0.86 * fw)) ** 2 + ((yy - (cy - 0.14 * fh)) / (0.78 * fh)) ** 2 <= 1.0
    t_body = np.clip((yy - (cy + 0.10 * fh)) / max(1.0, wh - (cy + 0.10 * fh)), 0.0, 1.0)
    body_half_w = ((0.85 + 0.65 * (t_body ** 0.75)) if wide_scene else (0.76 + 0.45 * (t_body ** 0.75))) * fw
    body_env = (yy >= cy + 0.10 * fh) & (np.abs(xx - cx) <= body_half_w)
    seeds[head_el | body_env] = cv2.GC_PR_FGD

    # 2. 确定背景约束：半身人像用头肩外包络；镜面/全身构图放宽下半身避免误裁肢体，同时压制两侧镜面与底角杂景。
    outer_head = ((xx - cx) / (1.14 * fw)) ** 2 + ((yy - (cy - 0.12 * fh)) / (0.94 * fh)) ** 2 <= 1.0
    top_strip = yy < max(3.0, fy - 0.62 * fh)
    if wide_scene:
        upper_bg = (yy < fy + 1.05 * fh) & (~outer_head)
        mid_side_bg = (yy < fy + 1.95 * fh) & (np.abs(xx - cx) > 1.28 * fw)
        bot_corner = (yy >= wh * 0.86) & ((xx < ww * 0.13) | (xx >= ww * 0.87)) & (lab8[:, :, 0] < 78)
        above_wall = (yy < fy - 0.28 * fh) & (lab8[:, :, 0] > 42) & (lab8[:, :, 2] > 134)
        seeds[upper_bg | mid_side_bg | bot_corner | above_wall | top_strip] = cv2.GC_BGD
    else:
        outer_body_half_w = (1.06 + 0.36 * (t_body ** 0.75)) * fw
        outer_body = (yy >= cy + 0.10 * fh) & (np.abs(xx - cx) <= outer_body_half_w)
        seeds[~(outer_head | outer_body) | top_strip] = cv2.GC_BGD

    # 高饱和上方杂物（如头顶红灯笼）仅限下颌以上区域，避免误伤颈部红围巾/领饰。
    inner_head = ((xx - cx) / (0.62 * fw)) ** 2 + ((yy - (cy - 0.12 * fh)) / (0.64 * fh)) ** 2 <= 1.0
    sat_upper = (yy < fy + 0.35 * fh) & (~inner_head) & (lab8[:, :, 1] > 144) & (lab8[:, :, 2] > 130)
    sat_upper = (cv2.dilate(sat_upper.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0) & (yy < fy + 0.35 * fh) & (~inner_head)
    seeds[sat_upper] = cv2.GC_BGD

    edge_w = max(8, int(ww * 0.05))
    side_margin = (xx < edge_w) | (xx >= ww - edge_w)
    seeds[side_margin & (yy >= fy + 0.9 * fh) & (yy < wh - 16) & (seeds == cv2.GC_PR_FGD)] = cv2.GC_PR_BGD

    # 识别手机截图底部的纯黑工具栏并排除出前景。
    row_l_med = np.median(lab8[:, :, 0], axis=1)
    row_c_med = np.median(np.hypot(lab8[:, :, 1] - 128.0, lab8[:, :, 2] - 128.0), axis=1)
    ui_bottom = wh
    for r in range(wh - 1, max(int(wh * 0.80), int(fy + fh)), -1):
        if row_l_med[r] < 22.0 and row_c_med[r] < 4.0:
            ui_bottom = r
        else:
            break
    if ui_bottom <= wh - max(8, int(wh * 0.04)):
        seeds[ui_bottom:, :] = cv2.GC_BGD

    # 3. 脸芯、颈胸中轴与额前发际作为确定前景锚点，确保暗发与暗背景区分。
    face_fg = ((xx - cx) / (0.35 * fw)) ** 2 + ((yy - (cy + 0.04 * fh)) / (0.42 * fh)) ** 2 <= 1.0
    neck_fg = (yy >= fy + 0.85 * fh) & (yy <= fy + 1.35 * fh) & (np.abs(xx - cx) <= 0.24 * fw)
    chest_end = min(ui_bottom - 4, int(fy + 3.2 * fh)) if wide_scene else min(ui_bottom - 4, wh - 4)
    chest_fg = (yy >= fy + 1.30 * fh) & (yy <= chest_end) & (np.abs(xx - cx) <= (0.45 if wide_scene else 0.52) * fw)
    crown_zone = ((xx - cx) / (0.38 * fw)) ** 2 + ((yy - (fy - 0.18 * fh)) / (0.16 * fh)) ** 2 <= 1.0
    crown_fg = crown_zone & (lab8[:, :, 0] < 115) & (lab8[:, :, 1] < 138) & (lab8[:, :, 2] <= 135) & (~sat_upper)
    seeds[face_fg | neck_fg | chest_fg | crown_fg] = cv2.GC_FGD

    fg_cnt = np.count_nonzero((seeds == cv2.GC_FGD) | (seeds == cv2.GC_PR_FGD))
    bg_cnt = np.count_nonzero((seeds == cv2.GC_BGD) | (seeds == cv2.GC_PR_BGD))
    if min(fg_cnt, bg_cnt) < 5:
        return _cutout(rgb)

    cv2.setRNGSeed(42)
    cv2.grabCut(rgb, seeds, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_MASK)
    mask = (seeds & 1) != 0

    # 仅保留覆盖脸部中心的单一主连通块，剔除孤立背景残片。
    _, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    cy_i, cx_i = int(np.clip(round(cy), 0, wh - 1)), int(np.clip(round(cx), 0, ww - 1))
    if labels[cy_i, cx_i] > 0:
        mask = labels == labels[cy_i, cx_i]

    # 填补内部封闭孔洞并轻微平滑轮廓毛刺。
    n_h, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    border_lbls = set(_border(h_lbl).tolist())
    hole_limit = mask.sum() * 0.05
    for idx in range(1, n_h):
        if idx not in border_lbls and h_stats[idx, cv2.CC_STAT_AREA] < hole_limit:
            mask[h_lbl == idx] = True

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k5) != 0
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k5) != 0
    _, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if labels[cy_i, cx_i] > 0:
        mask = labels == labels[cy_i, cx_i]
    return mask, "grabcut"


def _subject(image: Image.Image, background: str, denoise: bool,
             portrait_mode: str = "general", columns: int = 78, rows: int = 78):
    oriented = ImageOps.exif_transpose(image)
    original_size = oriented.size
    face = None
    roll_deg = 0.0
    eyes: list[tuple[float, float, float, float]] = []
    if portrait_mode in ("auto", "portrait"):
        meta = _detect_portrait_meta(oriented, explicit=(portrait_mode == "portrait"))
        if meta is not None:
            face, roll_deg, eyes = meta
    portrait_active = (portrait_mode == "portrait") or (face is not None)

    crop_box = None
    wide_scene = False
    work_source = oriented
    if portrait_active and face is not None:
        wide_scene = _is_wide_portrait(original_size, face)
        if not wide_scene:
            crop_box = _portrait_crop_box(original_size, face, columns, rows)
            work_source = oriented.crop(crop_box)
            face = (face[0] - crop_box[0], face[1] - crop_box[1], face[2], face[3])
            eyes = [(ex - crop_box[0], ey - crop_box[1], ew, eh) for ex, ey, ew, eh in eyes]

    source_size = work_source.size
    rgba = work_source.convert("RGBA")
    rgba.thumbnail((1024, 1024), Image.Resampling.BOX)
    if face is not None:
        rsx, rsy = rgba.width / source_size[0], rgba.height / source_size[1]
        face = (face[0] * rsx, face[1] * rsy, face[2] * rsx, face[3] * rsy)
        eyes = [(ex * rsx, ey * rsy, ew * rsx, eh * rsy) for ex, ey, ew, eh in eyes]
    portrait_meta = (face, roll_deg, eyes, wide_scene) if face is not None else None

    alpha = rgba.getchannel("A")
    if background == "keep":
        return rgba, source_size, "keep", portrait_active, portrait_meta, crop_box
    if alpha.getextrema()[0] < 128:
        method = "alpha"
        mask = np.asarray(alpha) >= 128
    else:
        # 限制图割内存和运行时间，不对原图大小的像素图运行 GrabCut。
        small = rgba.convert("RGB")
        small.thumbnail((512, 512), Image.Resampling.LANCZOS if portrait_active else Image.Resampling.BICUBIC)
        if portrait_active and face is not None:
            sx, sy = small.width / rgba.width, small.height / rgba.height
            small_face = (face[0] * sx, face[1] * sy, face[2] * sx, face[3] * sy)
            mask, method = _portrait_cutout(np.asarray(small), small_face, wide_scene=wide_scene)
        else:
            mask, method = _cutout(np.asarray(small))
        if not mask.any() or mask.all():
            if background == "remove":
                raise SubjectNotFound("无法区分主体和背景，请换图、上传透明底图或使用 keep")
            return rgba, source_size, "fallback_keep", portrait_active, portrait_meta, crop_box
    if denoise:
        mask = _despeckle(mask)
        if method == "grabcut":
            # 只填图割产生的封闭针孔，保留透明底原图的全部镂空。
            _, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8))
            tiny = stats[:, cv2.CC_STAT_AREA] < max(3, mask.sum() * 0.0003)
            tiny[_border(labels)] = False
            mask |= tiny[labels]
    if not mask.any():
        raise SubjectNotFound("没有可用的不透明主体")
    if method == "alpha":
        # 仅以实心部分取框，保留紧贴边缘的半透明覆盖率。
        fringe = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
        rgba.putalpha(Image.fromarray(np.where(fringe, np.asarray(alpha), 0).astype(np.uint8)))
    else:
        rgba = _refine_edge(rgba, mask)
    return rgba, source_size, method, portrait_active, portrait_meta, crop_box


def _pixelate(image: Image.Image, options: dict):
    columns, rows = options["columns"], options["rows"]
    canvas, (source_w, source_h), method, portrait_active, portrait_meta, crop_box = _subject(
        image, options["background"], options["denoise"], options["mode"], columns, rows
    )
    if method.endswith("keep"):
        x, y, right, bottom = 0, 0, *canvas.size
    else:
        bounds = canvas.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
        if bounds is None:
            raise SubjectNotFound("没有可用的不透明主体")
        x, y, right, bottom = bounds
    margin = int(options["outline"])
    scale = min((columns - 2 * margin) / (right - x), (rows - 2 * margin) / (bottom - y))
    w = max(1, round((right - x) * scale))
    h = max(1, round((bottom - y) * scale))
    left, top = (columns - w) // 2, (rows - h) // 2

    sub_portrait = None
    grid_portrait = None
    if portrait_active and portrait_meta is not None:
        face, roll_deg, eyes, wide_scene = portrait_meta
        sub_face = (
            (face[0] - x) * w / (right - x),
            (face[1] - y) * h / (bottom - y),
            face[2] * w / (right - x),
            face[3] * h / (bottom - y),
        )
        sub_eyes = [
            ((ex - x) * w / (right - x), (ey - y) * h / (bottom - y),
             ew * w / (right - x), eh * h / (bottom - y))
            for ex, ey, ew, eh in eyes
        ]
        sub_portrait = (sub_face, roll_deg, sub_eyes)
        grid_face = (left + sub_face[0], top + sub_face[1], sub_face[2], sub_face[3])
        grid_eyes = [(left + ex, top + ey, ew, eh) for ex, ey, ew, eh in sub_eyes]
        grid_portrait = (grid_face, roll_deg, grid_eyes, wide_scene)

    lab, coverage = _sample(canvas.crop((x, y, right, bottom)), w, h, portrait_meta=sub_portrait)
    pixels = np.zeros((rows, columns, 3), np.float32)
    pixels[top:top + h, left:left + w] = lab
    visible = np.zeros((rows, columns), bool)
    # 图割的软边对绒毛略放宽。其余输入仍按半格覆盖率处理。
    solid = coverage >= (0.42 if method == "grabcut" else 0.5)
    if method in ("alpha", "border") and (right - x) >= 4 * w and (bottom - y) >= 4 * h:
        # 只接回两侧透空、沿轴向连续且连到实心部分的细笔画。
        adjacent = _neighbors(coverage).reshape(h, w, 2, 2)
        ridge = adjacent.max(axis=3).min(axis=2) < 0.1
        stroke = (coverage >= 0.25) & ridge
        _, labels = cv2.connectedComponents((solid | stroke).astype(np.uint8), connectivity=4)
        solid |= stroke & np.isin(labels, labels[solid])
    visible[top:top + h, left:left + w] = solid
    if not visible.any():
        raise SubjectNotFound("当前尺寸下没有可拼的主体，请增大尺寸或检查透明度")

    # 让校对页仍可回到 EXIF 校正后的原图取色。留白格的边界可以在原图外。
    crop_x0, crop_y0 = (crop_box[0], crop_box[1]) if crop_box is not None else (0, 0)
    x_lines = crop_x0 + (x + (np.arange(columns + 1) - left) * (right - x) / w) * source_w / canvas.width
    y_lines = crop_y0 + (y + (np.arange(rows + 1) - top) * (bottom - y) / h) * source_h / canvas.height
    return pixels, visible, x_lines.tolist(), y_lines.tolist(), method, portrait_active, grid_portrait, crop_box


def _portrait_face_rois(rows: int, cols: int, grid_face: tuple[float, float, float, float],
                        roll_deg: float, grid_eyes: list[tuple[float, float, float, float]]):
    """按人脸框、倾角及检测双眼生成网格坐标下的脸部、眼眉、眼仁、唇部与鼻翼 ROI。"""
    gfx, gfy, gfw, gfh = grid_face
    gcx, gcy = gfx + gfw * 0.5, gfy + gfh * 0.5
    gy, gx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    dx, dy = gx - gcx, gy - gcy
    if roll_deg:
        rad = np.radians(roll_deg)
        ca, sa = float(np.cos(rad)), float(np.sin(rad))
        u = (ca * dx + sa * dy) / max(1.0, gfw)
        v = (-sa * dx + ca * dy) / max(1.0, gfh)
    else:
        u = dx / max(1.0, gfw)
        v = dy / max(1.0, gfh)

    in_face = (u / 0.48) ** 2 + ((v - 0.03) / 0.55) ** 2 <= 1.0
    eye_roi = (np.abs(u) <= 0.42) & (v >= -0.32) & (v <= 0.04)
    eye_strict = (np.abs(u) <= 0.39) & (np.abs(u) >= 0.08) & (v >= -0.20) & (v <= -0.01)
    if grid_eyes:
        det_eye = np.zeros((rows, cols), bool)
        det_strict = np.zeros((rows, cols), bool)
        for ecx, ecy, ew, eh in grid_eyes:
            det_eye |= ((gx - ecx) / max(1.6, 0.48 * ew)) ** 2 + ((gy - ecy) / max(1.3, 0.42 * eh)) ** 2 <= 1.0
            det_strict |= ((gx - ecx) / max(1.3, 0.38 * ew)) ** 2 + ((gy - ecy) / max(1.0, 0.30 * eh)) ** 2 <= 1.0
        eye_strict |= det_strict & in_face & (v <= 0.02) & (np.abs(u) >= 0.08)
        eye_roi |= det_eye & in_face & (v <= 0.08)
    lip_roi = (np.abs(u) <= 0.27) & (v >= 0.14) & (v <= 0.44)
    nose_roi = (np.abs(u) <= 0.14) & (v >= 0.00) & (v <= 0.20)
    return in_face, eye_roi & in_face, eye_strict & in_face, lip_roi & in_face, nose_roi & in_face


def _emphasize_portrait_face(mean: np.ndarray, weight: np.ndarray, lab: np.ndarray,
                             alpha: np.ndarray, portrait_meta):
    """脸部区域加权子格采样：保留眼线/瞳仁/眉毛/唇线与鼻孔细描边，平滑脸颊保持均值。"""
    h, w = weight.shape
    grid_face, roll_deg, grid_eyes = portrait_meta
    in_face, eye_roi, eye_strict, lip_roi, nose_roi = _portrait_face_rois(h, w, grid_face, roll_deg, grid_eyes)
    valid = weight >= 0.42
    face_cells = in_face & valid
    if not face_cells.any():
        return

    ref = cv2.medianBlur(mean.astype(np.float32), 5)
    skin_ref = face_cells & (~eye_roi) & (~lip_roi)
    if int(skin_ref.sum()) >= 8:
        skin_l = float(np.percentile(mean[skin_ref, 0], 60))
        skin_l_p20 = float(np.percentile(mean[skin_ref, 0], 20))
        skin_a = float(np.median(mean[skin_ref, 1]))
    else:
        skin_l, skin_l_p20, skin_a = 60.0, 48.0, 10.0

    # 按当前脸部肤色明度自适应暗部与反差阈值，兼容暗光室内与正常亮光人像。
    dark_abs_cut = min(32.0, max(12.0, skin_l_p20 - 9.0))
    drop_thr = max(5.0, min(8.0, skin_l * 0.14))

    parts = lab.reshape(h, 4, w, 4, 3).swapaxes(1, 2)[face_cells].reshape(-1, 16, 3)
    opaque = alpha.reshape(h, 4, w, 4).swapaxes(1, 2)[face_cells].reshape(-1, 16)
    ok = opaque >= 0.25
    cur = mean[face_cells].copy()
    ref_c = ref[face_cells]

    l_lo = np.where(ok, parts[:, :, 0], 1e4)
    dark_idx = np.argsort(l_lo, axis=1)[:, :4]
    dark4 = np.take_along_axis(parts, dark_idx[:, :, None], axis=1).mean(axis=1)

    l_hi = np.where(ok, parts[:, :, 0], -1e4)
    bright_idx = np.argsort(l_hi, axis=1)[:, -4:]
    bright4 = np.take_along_axis(parts, bright_idx[:, :, None], axis=1).mean(axis=1)

    a_hi = np.where(ok, parts[:, :, 1], -1e4)
    red_idx = np.argsort(a_hi, axis=1)[:, -5:]
    red5 = np.take_along_axis(parts, red_idx[:, :, None], axis=1).mean(axis=1)

    is_eye = eye_roi[face_cells]
    is_eye_strict = eye_strict[face_cells]
    is_lip = lip_roi[face_cells]
    is_nose = nose_roi[face_cells]

    # 1. 眼眉深色描边与瞳仁保留（向格内最暗 4 子格加权偏移）
    dark_drop = ref_c[:, 0] - dark4[:, 0]
    eye_dark = is_eye & ((dark_drop >= drop_thr) | (dark4[:, 0] <= dark_abs_cut))
    if eye_dark.any():
        strength = np.clip((dark_drop[eye_dark] - drop_thr * 0.4) / max(10.0, drop_thr * 2.2), 0.35, 0.78)
        strength = np.where(is_eye_strict[eye_dark], np.maximum(strength, 0.55), strength)
        cur[eye_dark] = cur[eye_dark] + (dark4[eye_dark] - cur[eye_dark]) * strength[:, None]

    # 眼白/高光仅限紧贴瞳仁的眼裂内，避免拉灰冷光下眼睑肤色。
    eye_bright = is_eye_strict & (~eye_dark) & (bright4[:, 0] - cur[:, 0] >= 5.5) & (bright4[:, 0] >= skin_l + 4.0)
    if eye_bright.any():
        cur[eye_bright] = cur[eye_bright] + (bright4[eye_bright] - cur[eye_bright]) * 0.45

    # 2. 唇部描边与唇缝保留（唇缘向红润子格偏移，唇缝保留清晰暗线）
    lip_dark = is_lip & (dark_drop >= max(6.5, drop_thr * 1.1)) & (dark4[:, 0] < skin_l - 8.0)
    lip_red = is_lip & (~lip_dark) & ((red5[:, 1] >= skin_a + 3.0) | (red5[:, 1] - ref_c[:, 1] >= 3.0))
    if lip_red.any():
        r_str = np.clip((red5[lip_red, 1] - skin_a) / 14.0, 0.42, 0.74)
        cur[lip_red] = cur[lip_red] + (red5[lip_red] - cur[lip_red]) * r_str[:, None]
    if lip_dark.any():
        d_str = np.clip((dark_drop[lip_dark] - 4.0) / 16.0, 0.42, 0.70)
        cur[lip_dark] = cur[lip_dark] + (dark4[lip_dark] - cur[lip_dark]) * d_str[:, None]

    # 3. 鼻孔/鼻翼细节保留
    nose_dark = is_nose & (~is_eye) & (~is_lip) & (dark_drop >= max(6.5, drop_thr * 1.1)) & (dark4[:, 0] < skin_l - 8.0)
    if nose_dark.any():
        cur[nose_dark] = cur[nose_dark] + (dark4[nose_dark] - cur[nose_dark]) * 0.45

    mean[face_cells] = cur


def _sample(image: Image.Image, w: int, h: int, portrait_meta=None) -> tuple[np.ndarray, np.ndarray]:
    """每格按 4×4 子格采样。先预乘透明度，再在 Lab 中求面积均值。"""
    data = np.array(image, np.float32) / 255
    data[:, :, :3] *= data[:, :, 3:]
    n = 4 if min(image.width / w, image.height / h) >= 4 else 1
    tile = cv2.resize(data, (w * n, h * n), interpolation=cv2.INTER_AREA)
    alpha = tile[:, :, 3:]
    rgb = tile[:, :, :3] / np.maximum(alpha, 1e-6)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    if n == 1:
        return lab, alpha[:, :, 0]
    weight = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    mean = cv2.resize(lab * alpha, (w, h), interpolation=cv2.INTER_AREA)
    mean /= np.maximum(weight[:, :, None], 1e-6)

    _emphasize(mean, weight, lab, alpha)
    if portrait_meta is not None:
        _emphasize_portrait_face(mean, weight, lab, alpha, portrait_meta)
    return mean, weight


def _emphasize(mean, weight, lab, alpha):
    """局部极值和细暗线向格内最有代表性的四个子格偏移，平滑区域保留均值。"""
    h, w = weight.shape
    center = cv2.medianBlur(mean, 3)
    delta = mean - center
    delta[weight < 0.5] = 0
    strength = np.linalg.norm(delta, axis=2)
    chroma = np.linalg.norm(delta[:, :, 1:], axis=2)
    kernel = np.ones((3, 3), np.uint8)
    peak = (strength == cv2.dilate(strength, kernel)) & (strength > 12)
    # 狭窄色点以局部色度极值定位，不让相邻的强明暗边吞掉它。
    color_score = chroma + 0.4 * strength + 0.25 * np.linalg.norm(mean[:, :, 1:], axis=2)
    color_score[weight < 0.5] = 0
    colored = (color_score == cv2.dilate(color_score, kernel)) & (chroma > 7)
    # 比左右或上下两侧都暗的窄线，包括紧靠透明区的外轮廓。
    light = mean[:, :, 0]
    edges = _neighbors(np.where(weight >= 0.5, light, 100))
    thin = (edges.reshape(h, w, 2, 2).min(axis=3).max(axis=2) - light) > 10
    strong = (peak | colored | thin) & (weight >= 0.5)
    parts = lab.reshape(h, 4, w, 4, 3).swapaxes(1, 2)[strong].reshape(-1, 16, 3)
    opaque = alpha.reshape(h, 4, w, 4).swapaxes(1, 2)[strong].reshape(-1, 16)
    projection = (parts - mean[strong, None]) * delta[strong, None]
    # 色度突出的点优先保留颜色，避免在金属反光处只选到白色高光。
    chromatic = colored[strong]
    projection[chromatic, :, 0] *= 0.22
    score = projection.sum(axis=2)
    lines = thin[strong] & ~chromatic
    score[lines] = -parts[lines, :, 0]
    score[opaque < 0.25] = -np.inf
    best = np.argsort(score, axis=1)[:, -4:]
    accent = np.take_along_axis(parts, best[:, :, None], axis=1).mean(axis=1)
    shift = accent - mean[strong]
    vivid = chromatic & (np.linalg.norm(accent[:, 1:], axis=1) >= 32)
    vivid &= (center[strong, 0] < 50) & (np.linalg.norm(mean[strong, 1:], axis=1) < 48)
    # 暗底明亮色点用本格高光提亮，同时保留彩色子格的色度。
    shine = vivid & (delta[strong, 0] > 5)
    bright = np.where(opaque > 0.5, parts[:, :, 0], 0)
    shift[shine, 0] += 0.85 * (bright[shine].max(axis=1) - accent[shine, 0])
    boost = np.where(vivid, 0.95, np.where(lines, 0.32, 0.1))
    # 避免大面积的亮色边缘也被当作小色点。
    boost[(mean[strong, 0] > 58) & vivid] = 0.25
    mean[strong] += shift * np.minimum(boost, 60 / np.maximum(np.linalg.norm(shift, axis=1), 1))[:, None]


def _select(lab, card, nearest, limit, outline, weights):
    """按加权 ΔE 的 1.5 次方贪心选色，再逐色尝试替换。描边不可替换。"""
    used, inverse = np.unique(nearest, return_inverse=True)
    candidates = np.union1d(used, [outline]) if outline is not None else used
    if len(candidates) <= limit:
        return candidates

    counts = np.bincount(inverse, weights)
    centers = np.column_stack([np.bincount(inverse, c * weights) / counts for c in lab.T])
    costs = np.linalg.norm(centers[:, None] - card[candidates], axis=2) ** 1.5 * counts[:, None]
    first = np.searchsorted(candidates, outline) if outline is not None else costs.sum(axis=0).argmin()
    chosen = [first]
    best = costs[:, first]
    while len(chosen) < limit:
        gains = np.maximum(best[:, None] - costs, 0).sum(axis=0)
        if gains.max() <= 0:
            break
        index = gains.argmax()
        chosen.append(index)
        best = np.minimum(best, costs[:, index])
    for i in range(int(outline is not None), len(chosen)):
        others = chosen[:i] + chosen[i + 1:]
        fallback = costs[:, others].min(axis=1, initial=np.inf)
        chosen[i] = np.minimum(fallback[:, None], costs).sum(axis=0).argmin()
    return np.sort(candidates[chosen])


def _neighbors(grid: np.ndarray) -> np.ndarray:
    padded = np.pad(grid, 1, constant_values=-1)
    return np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]], axis=2)


def _smooth(indices, costs, visible, penalty):
    """仅合并低损失的孤立格，以源图色差的增量决定是否保留。"""
    ids = np.full(indices.shape, -1, np.int32)
    ids[visible] = np.arange(len(costs))
    costs -= costs.min(axis=1, keepdims=True)
    costs *= penalty[:, None]
    for _ in range(2):
        single = visible & (_neighbors(indices) != indices[:, :, None]).all(axis=2)
        adjacent = _neighbors(np.where(single, -1, indices))[single]
        rows = ids[single]
        loss = costs[rows[:, None], adjacent]
        loss[adjacent < 0] = np.inf
        best = adjacent[np.arange(len(rows)), loss.argmin(axis=1)]
        indices[single] = np.where(loss.min(axis=1) <= 7, best, indices[single])

        # 两颗相邻的零散格可以选共同的第三色，避免互换或把细线并入底色。
        single = visible & (_neighbors(indices) != indices[:, :, None]).all(axis=2)
        pairs = []
        for dy, dx in ((1, 0), (0, 1)):
            y, x = np.nonzero(single[:-1] & single[1:] if dy else single[:, :-1] & single[:, 1:])
            for start in range(0, len(y), 2048):
                a, b = y[start:start + 2048], x[start:start + 2048]
                combined = costs[ids[a, b]] + costs[ids[a + dy, b + dx]]
                loss = combined.min(axis=1)
                keep = loss <= 12
                pairs.extend(zip(loss[keep], a[keep], b[keep], a[keep] + dy, b[keep] + dx,
                                 combined[keep].argmin(axis=1)))
        for loss, y1, x1, y2, x2, color in sorted(pairs):
            if single[y1, x1] and single[y2, x2]:
                indices[y1, x1] = indices[y2, x2] = color
                single[y1, x1] = single[y2, x2] = False


def _select_from_costs(costs, nearest, limit, outline, weights):
    """基于含肤色禁灰紫惩罚的代价矩阵选色，确保不选入灰紫偏色豆。"""
    used, inverse = np.unique(nearest, return_inverse=True)
    candidates = np.union1d(used, [outline]) if outline is not None else used
    if len(candidates) <= limit:
        return candidates

    sub = costs[:, candidates].astype(np.float64)
    w_costs = (sub ** 1.5) * weights[:, None]
    cluster_costs = np.empty((len(used), len(candidates)), np.float64)
    for idx in range(len(used)):
        cluster_costs[idx] = w_costs[inverse == idx].sum(axis=0)
    first = int(np.searchsorted(candidates, outline)) if outline is not None else int(cluster_costs.sum(axis=0).argmin())
    chosen = [first]
    best = cluster_costs[:, first]
    while len(chosen) < limit:
        gains = np.maximum(best[:, None] - cluster_costs, 0).sum(axis=0)
        if gains.max() <= 0:
            break
        pick = int(gains.argmax())
        chosen.append(pick)
        best = np.minimum(best, cluster_costs[:, pick])
    for i in range(int(outline is not None), len(chosen)):
        others = chosen[:i] + chosen[i + 1:]
        fallback = cluster_costs[:, others].min(axis=1, initial=np.inf)
        chosen[i] = int(np.minimum(fallback[:, None], cluster_costs).sum(axis=0).argmin())
    return np.sort(candidates[chosen])


def _skin_safe_mask(card: np.ndarray) -> np.ndarray:
    """MARD 中自然暖肤色色号集合，严格排除纯灰、绿灰与冷紫/薰衣草灰。"""
    light, a, b = card.T
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360
    return (
        (light >= 36.0) & (light <= 94.0)
        & (a >= 3.0) & (b >= 4.5)
        & (hue >= 15.0) & (hue <= 80.0)
        & (chroma >= 8.0) & (chroma <= 34.0)
    )


def _portrait_skin_regions(lab: np.ndarray, visible: np.ndarray, grid_portrait):
    """在网格坐标系定位人像肤色、脸部主体、眼眉与唇部区域。"""
    rows, cols = visible.shape
    l0, a0, b0 = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    empty = np.zeros_like(visible)
    if grid_portrait is None:
        # 显式 portrait 但未检出人脸时，用保守的 Lab 肤色区间兜底。
        skin = visible & (l0 >= 38.0) & (l0 <= 92.0) & (a0 >= 2.0) & (a0 <= 18.0) & (b0 >= -4.0) & (b0 <= 28.0)
        return skin, skin, empty, empty, empty, empty, empty, empty

    grid_face, roll_deg, grid_eyes, wide_scene = grid_portrait
    in_face, eye_roi, eye_strict, lip_roi, _ = _portrait_face_rois(rows, cols, grid_face, roll_deg, grid_eyes)
    face_seed_raw = (
        visible & in_face & (~eye_strict) & (~lip_roi)
        & (l0 >= 18.0) & (l0 <= 95.0)
        & (a0 >= 1.0) & (a0 <= 24.0)
        & (b0 >= -6.0) & (b0 <= 32.0)
    )
    if int(face_seed_raw.sum()) >= 12:
        l_cut = float(np.percentile(l0[face_seed_raw], 20))
        face_seed = face_seed_raw & (l0 >= l_cut)
    else:
        face_seed = face_seed_raw

    if int(face_seed.sum()) < 8:
        skin = visible & (l0 >= 38.0) & (l0 <= 92.0) & (a0 >= 2.0) & (a0 <= 18.0) & (b0 >= -4.0) & (b0 <= 28.0)
        return skin, face_seed, in_face & visible, empty, empty, empty, empty, empty

    l_p15, l_med, l_p85 = np.percentile(l0[face_seed], [15, 50, 85])
    a_med = float(np.median(a0[face_seed]))
    b_med = float(np.median(b0[face_seed]))

    # 相对肤色明度定位眼眉暗描边与眼白高光，避免暗光室内把整块上脸误判为暗部。
    ref5 = cv2.medianBlur(lab.astype(np.float32), 5)
    eye_dark_cut = min(36.0, max(12.0, float(l_p15) - 6.0))
    eye_drop_thr = max(5.5, min(9.0, float(l_med) * 0.16))
    eye_dark_mask = visible & eye_roi & (
        (l0 <= eye_dark_cut) | ((ref5[:, :, 0] - l0 >= eye_drop_thr) & (l0 <= float(l_med) - 4.0))
    )
    eye_bright_mask = (
        visible & eye_strict & (~eye_dark_mask)
        & (l0 >= max(72.0, float(l_med) + 8.0))
        & (np.hypot(a0, b0) <= np.hypot(a_med, b_med) + 1.5)
    )
    eye_mask = eye_dark_mask | eye_bright_mask

    lip_red_mask = visible & lip_roi & ((a0 >= a_med + 3.2) | ((a0 - ref5[:, :, 1] >= 3.2) & (a0 >= 8.0)))
    lip_line_cut = min(38.0, max(14.0, float(l_p15) - 4.0))
    lip_line_mask = visible & lip_roi & (l0 <= lip_line_cut) & (ref5[:, :, 0] - l0 >= max(5.0, eye_drop_thr * 0.85))
    lip_mask = lip_red_mask | lip_line_mask

    dark_feature = visible & ((l0 < min(30.0, max(12.0, float(l_p15) - 8.0))) | eye_mask)

    gfx, gfy, gfw, gfh = grid_face
    gcx, gcy = gfx + gfw * 0.5, gfy + gfh * 0.5
    gy, gx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    ab_dist = np.hypot(a0 - a_med, b0 - b_med)
    body_skin_zone = (
        (gy >= gfy + 0.65 * gfh)
        & (gy <= (rows if wide_scene else gfy + 2.35 * gfh))
        & (np.abs(gx - gcx) <= (2.4 if wide_scene else 1.25) * gfw)
    )
    skin_zone = (
        ((gx - gcx) / max(1.0, 0.58 * gfw)) ** 2 + ((gy - (gcy + 0.05 * gfh)) / max(1.0, 0.62 * gfh)) ** 2 <= 1.0
    ) | body_skin_zone
    skin_mask = (
        visible & skin_zone & (~lip_mask) & (~eye_mask) & (~dark_feature)
        & (l0 >= max(16.0, float(l_p15) - 10.0)) & (l0 <= min(96.0, float(l_p85) + 24.0))
        & (ab_dist <= 12.5) & (a0 >= -1.0) & (a0 <= 25.0) & (b0 >= -6.0) & (b0 <= 32.0)
    )
    skin_mask |= (
        visible & in_face & (~lip_mask) & (~eye_mask) & (~dark_feature)
        & (l0 >= max(16.0, float(l_p15) - 8.0)) & (a0 <= 24.0)
    )
    return skin_mask, face_seed, in_face & visible, eye_mask, eye_dark_mask, lip_mask, lip_red_mask, lip_line_mask


def _harmonize_portrait_lab(lab: np.ndarray, skin_mask: np.ndarray, face_seed: np.ndarray,
                            eye_mask: np.ndarray, eye_dark_mask: np.ndarray,
                            lip_red_mask: np.ndarray, lip_line_mask: np.ndarray) -> np.ndarray:
    """校正阴天/暗光欠曝人像的肤色明度与暖白平衡，同时保护眼眉与唇线反差。"""
    if int(face_seed.sum()) < 8:
        return lab
    out = lab.copy()
    l_p15, l_med, l_p85 = np.percentile(out[face_seed, 0], [15, 50, 85])
    a_med = float(np.median(out[face_seed, 1]))
    b_med = float(np.median(out[face_seed, 2]))

    # 1. 分段保对比提亮：兼容暗光室内与阴天冷光，压住暗发与眼部深色描边防止泛灰。
    if l_med < 73.0 or (l_p85 - l_p15) < 16.0:
        if l_med < 45.0:
            t_low = max(float(l_p15), 58.0)
            t_mid = max(float(l_med), 71.0)
            t_high = max(float(l_p85), 82.0)
            dark_anchor = min(13.0, float(l_p15) * 0.50)
            mid_anchor = min(19.0, float(l_p15) * 0.78)
        else:
            t_low = max(float(l_p15), 63.0) if l_med < 73.0 else float(l_p15)
            t_mid = max(float(l_med), 76.5) if l_med < 73.0 else float(l_med)
            t_high = max(float(l_p85), 86.0) if l_med < 73.0 else float(l_p85)
            dark_anchor = min(24.0, float(l_p15) * 0.55)
            mid_anchor = min(36.0, float(l_p15) - 4.0)
        src_pts = [0.0, dark_anchor, mid_anchor, float(l_p15), float(l_med), float(l_p85),
                   min(99.0, float(l_p85) + 20.0), 100.0]
        dst_pts = [0.0, dark_anchor * 0.85, max(dark_anchor + 1.0, mid_anchor - 1.0),
                   t_low, t_mid, t_high, min(96.5, t_high + 7.5), 100.0]
        for i in range(1, len(src_pts)):
            if src_pts[i] <= src_pts[i - 1] + 0.5:
                src_pts[i] = src_pts[i - 1] + 0.5
            if dst_pts[i] <= dst_pts[i - 1] + 0.5:
                dst_pts[i] = dst_pts[i - 1] + 0.5
        l_mapped = np.interp(out[:, :, 0], src_pts, dst_pts).astype(np.float32)
        hair_cut = 14.0 if l_med < 45.0 else 28.0
        hair_protect = np.clip((out[:, :, 0] - hair_cut) / 14.0, 0.0, 1.0)
        blend = np.where(skin_mask, 1.0, hair_protect * 0.85)
        blend = np.where(eye_dark_mask, 0.15, blend)
        out[:, :, 0] = out[:, :, 0] + (l_mapped - out[:, :, 0]) * blend

    if eye_dark_mask.any():
        out[eye_dark_mask, 0] = np.clip(out[eye_dark_mask, 0] - 4.0, 4.0, 48.0)

    # 2. 冷光偏紫肤色回暖：仅补偿负/偏低 b* 与偏低 a*，已偏暖人像不叠加。
    delta_b = max(0.0, min(15.0, 12.0 - b_med))
    delta_a = max(0.0, min(4.0, 8.5 - a_med))
    if delta_b > 0.0 or delta_a > 0.0:
        l_cur = out[:, :, 0]
        c_cur = np.hypot(out[:, :, 1], out[:, :, 2])
        mid_w = np.clip((l_cur - 30.0) / 22.0, 0.0, 1.0) * np.clip((98.0 - l_cur) / 8.0, 0.0, 1.0)
        wb_w = mid_w * np.where(skin_mask, 1.0, 0.35 * np.clip(1.0 - c_cur / 35.0, 0.15, 1.0))
        wb_w = np.where(eye_mask, 0.0, wb_w)
        out[:, :, 2] += delta_b * wb_w
        out[:, :, 1] += delta_a * np.where(skin_mask, mid_w, 0.2 * mid_w)

    # 3. 唇部提亮增润与唇缝反差保持。
    if lip_red_mask.any():
        l_lift = 14.0 if l_med < 45.0 else (6.0 if l_med < 73.0 else 0.0)
        out[lip_red_mask, 0] = np.clip(out[lip_red_mask, 0] + l_lift, 32.0, 78.0)
        out[lip_red_mask, 1] = np.clip(out[lip_red_mask, 1] + 4.5, 12.0, 44.0)
        out[lip_red_mask, 2] = np.clip(out[lip_red_mask, 2] + (4.0 if b_med < 10.0 else 1.5), 2.0, 26.0)
    if lip_line_mask.any():
        out[lip_line_mask, 0] = np.clip(out[lip_line_mask, 0] - 3.0, 12.0, 48.0)
    return out


def _quantize(lab: np.ndarray, visible: np.ndarray, palette: Palette, limit: int,
              outline: int | None, denoise: bool, portrait_active: bool = False,
              grid_portrait=None) -> np.ndarray:
    card = _rgb_to_lab([c.rgb for c in palette.colors]).astype(np.float32)
    skin_mask = face_mask = eye_mask = eye_dark_mask = lip_mask = lip_red_mask = None
    if portrait_active:
        (skin_mask, face_seed, face_mask, eye_mask, eye_dark_mask,
         lip_mask, lip_red_mask, lip_line_mask) = _portrait_skin_regions(lab, visible, grid_portrait)
        lab = _harmonize_portrait_lab(lab, skin_mask, face_seed, eye_mask, eye_dark_mask, lip_red_mask, lip_line_mask)

    pixels = lab[visible]
    # 分块算全卡色差，最大板也无需一次构造 208² × 220 × 3 的差值数组。
    costs = np.empty((len(pixels), len(card)), np.float32)
    for start in range(0, len(pixels), 2048):
        batch = slice(start, start + 2048)
        costs[batch] = np.linalg.norm(pixels[batch, None] - card, axis=2)
    # 浅暖色渐变与高对比细节提高选色权重，并收紧后续去噪的改色预算。
    light, a, b = pixels.T
    warm = (light > 55) & (a > 3) & (a < 28) & (b > 3) & (b < 30)
    contrast = np.linalg.norm((lab - cv2.medianBlur(lab, 3))[visible], axis=1)
    weights = 1 + 2.5 * warm + np.clip((contrast - 12) / 16, 0, 2)

    if portrait_active and skin_mask is not None:
        vis_skin = skin_mask[visible]
        vis_face = face_mask[visible]
        vis_eye = eye_mask[visible]
        vis_eye_dark = eye_dark_mask[visible]
        vis_lip = lip_mask[visible]
        vis_lip_red = lip_red_mask[visible]
        weights = weights + 2.5 * vis_skin + 3.5 * vis_face + 6.5 * vis_eye + 5.5 * vis_lip
        skin_safe = _skin_safe_mask(card)
        if skin_safe.any():
            costs[vis_skin[:, None] & (~skin_safe)[None, :]] += 70.0
        card_l, card_a, card_b = card.T
        lip_bad = (card_a < 9.0) | (card_b < 0.0) | (card_l > 84.0)
        if (~lip_bad).any():
            costs[vis_lip_red[:, None] & lip_bad[None, :]] += 60.0
        eye_bad = (
            (card_l > 44.0)
            | ((card_l > 34.0) & (np.hypot(card_a, card_b) < 6.0))
            | (np.hypot(card_a, card_b) > 22.0)
            | (card_a < -3.0)
            | (card_b < -6.0)
        )
        if (~eye_bad).any():
            costs[vis_eye_dark[:, None] & eye_bad[None, :]] += 45.0
        soft_warm_cloth = (~vis_skin) & (~vis_eye) & (light > 48.0) & (a > 2.5) & (b > 2.0)
        cool_gray = (card_a < 0.5) & (card_l > 40.0) & (card_l < 92.0)
        costs[soft_warm_cloth[:, None] & cool_gray[None, :]] += 14.0
        selected = _select_from_costs(costs, costs.argmin(axis=1), limit, outline, weights)
    else:
        selected = _select(pixels, card, costs.argmin(axis=1), limit, outline, weights)

    if len(selected) < len(card):
        costs = costs[:, selected]
    indices = np.full(visible.shape, -1, dtype=np.int32)
    indices[visible] = costs.argmin(axis=1)
    if denoise:
        penalty = np.where(contrast > 23, 2.5, np.where(warm, 1.9, 1.0))
        if portrait_active and face_mask is not None:
            penalty = np.where(face_mask[visible], np.maximum(penalty, 2.2), penalty)
            penalty = np.where(eye_mask[visible] | lip_mask[visible], 10.0, penalty)
        _smooth(indices, costs, visible, penalty)
    indices[visible] = selected[indices[visible]]
    return indices


def convert_image(image: Image.Image, /, **params) -> dict:
    """返回校对页可用的 JSON 对象。转换固定用内置 MARD 色卡。"""
    options = parse_options(params)
    lab, visible, x_lines, y_lines, method, portrait_active, grid_portrait, crop_box = _pixelate(image, options)
    palette = load_palette("mard-221")
    names = [color.code for color in palette.colors]
    outline = names.index(OUTLINE) if options["outline"] else None
    indices = _quantize(lab, visible, palette, options["max_colors"], outline, options["denoise"],
                        portrait_active=portrait_active, grid_portrait=grid_portrait)
    if outline is not None:
        expanded = cv2.dilate(visible.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        indices[(expanded != 0) & ~visible] = outline

    codes = np.asarray(names + [BLANK])[indices].tolist()
    counts = dict(sorted(Counter(c for row in codes for c in row if c != BLANK).items()))
    result = Recognition(
        codes=codes, counts=counts, blank_code=BLANK, x_lines=x_lines, y_lines=y_lines,
        image_to_grid=np.eye(3).tolist(), model_version="core-convert-v1",
        legend=Legend("available", counts, []),
        color_stats=[ColorStat(code, n, n, 0) for code, n in counts.items()],
        confidence=np.ones(visible.shape).tolist(), confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        review_limit=DEFAULT_REVIEW_LIMIT, low_confidence=[], suspicious_cells=[], suspicious_total=0,
        missing_color_hints=[], cell_ocr=CellOCR("not_run"),
    ).to_payload(palette)
    result["legend"]["source"] = "generated"
    hex_map = {color.code: "#%02X%02X%02X" % color.rgb for color in palette.colors if color.code in counts}
    conversion = {k: v for k, v in options.items() if k != "mode"}
    conversion["background_method"] = method
    if portrait_active or "mode" in params:
        conversion["mode"] = "portrait" if portrait_active else options["mode"]
    if crop_box is not None:
        conversion["crop_box"] = list(crop_box)
    result.update(hex_map={**hex_map, BLANK: "#FFFFFF"}, total_beads=sum(counts.values()),
                  color_count=len(counts), conversion=conversion)
    return result
