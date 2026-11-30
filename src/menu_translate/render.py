# -*- coding: utf-8 -*-
"""图片渲染模块：擦除原文 + 绘制中文

v1.7 渲染改进：
  - P0: 文字颜色从原文采样（保持原色，不再一律黑白）
  - P1: 字号跨框统一（quantize 聚类，菜单排版更整齐）
  - P4: LaMa/bgfill 背景修复（替代纯色块擦除）

控制：
  - INPAINT_METHOD=lama|bgfill|none  (默认 bgfill)
  - RENDER_NEW=1  开启新渲染管线（默认 1，设 0 回退旧行为）

输出必须是 RGB JPG。
"""
import os
import io
import statistics
import cv2
import numpy as np
import logging
from typing import List, Dict, Tuple
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# 字体搜索路径（优先中文字体 — 本地/Docker自适应）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_SEARCH_PATHS = [
    # Docker 镜像内路径（优先，避免 Ceph IO）
    "/app/assets/NotoSansCJK-Regular.ttc",
    # 项目本地（开发机）
    os.path.join(_PROJECT_ROOT, "NotoSansCJK-Regular.ttc"),
    # 竞赛环境挂载点（MODELS_ROOT=/models，兜底）
    os.path.join(os.environ.get('MODELS_ROOT', '/models'), "NotoSansCJK-Regular.ttc"),
    "/models/NotoSansCJK-Regular.ttc",
    # 开发机绝对路径（兜底）
    # 系统安装的 Noto CJK
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    # 文泉驿
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    # DejaVu fallback
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
]

# 字体缓存
_font_cache = {}           # {size: ImageFont.FreeTypeFont}  按字号缓存 font 对象
_font_bytes = None         # 字体文件二进制内容（一次性从磁盘/Ceph 读入内存，仅一次）


def _load_font_bytes():
    """将字体文件一次性读入内存（~15MB），后续所有字号从内存 BytesIO 加载。

    好处：
      - 绕过 Ceph 网络 IO：除首次加载外，后续 get_font(size) 均为内存操作（<1ms）
      - 无需预热：任意字号按需即时生成
      - 无临时文件：不依赖 /tmp 可写性
    """
    global _font_bytes
    for path in FONT_SEARCH_PATHS:
        try:
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    _font_bytes = f.read()
                logger.info(f"字体文件已加载到内存: {path} ({len(_font_bytes) / 1024 / 1024:.1f}MB)")
                return
        except Exception:
            continue
    raise FileNotFoundError(f"找不到任何可用字体文件，搜索路径: {FONT_SEARCH_PATHS}")


def get_font(size: int) -> ImageFont.FreeTypeFont:
    """获取指定字号的字体对象（内存加载，<1ms）"""
    global _font_bytes

    # 1. 命中缓存
    if size in _font_cache:
        return _font_cache[size]

    # 2. 首次调用：从磁盘/Ceph 读入内存（仅一次）
    if _font_bytes is None:
        _load_font_bytes()

    # 3. 从内存 BytesIO 创建字体（亚毫秒级）
    font = ImageFont.truetype(io.BytesIO(_font_bytes), size)
    _font_cache[size] = font
    return font


def _bbox_to_xywh(bbox: List[List[float]]) -> Tuple[int, int, int, int]:
    """将 4 点 bbox 转为 x, y, width, height"""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))
    return x1, y1, x2 - x1, y2 - y1


# v1.9: 文本测量缓存 —— 线上 CPU 环境下渲染 4-10s/图的主因是
# draw.textbbox（逐次栅格化字形）在字号搜索循环里被调用 ~27 次/块。
# 对策：① 宽度改用 textlength（只查字体度量不栅格化，快 5-10x）；
# ② 按 (size, token) 全局缓存，CJK 单字跨块/跨图高复用；
# ③ 字号改解析估算（宽度≈线性于字号），消除逐号收缩循环。
_WIDTH_CACHE: dict = {}
_LINEH_CACHE: dict = {}


def _text_w(draw, text: str, font, size: int) -> float:
    """文本宽（textlength + 缓存）"""
    key = (size, text)
    w = _WIDTH_CACHE.get(key)
    if w is None:
        w = draw.textlength(text, font=font)
        _WIDTH_CACHE[key] = w
    return w


def _line_h(font, size: int) -> int:
    """行高（每字号缓存一次，CJK+拉丁混排代表样本）"""
    h = _LINEH_CACHE.get(size)
    if h is None:
        bb = font.getbbox("国Ag")
        h = bb[3] - bb[1]
        _LINEH_CACHE[size] = h
    return h


def _estimate_fit_size(text_w_at_size: float, size0: int,
                       w: int, h: int, min_size: int = 8) -> int:
    """解析估算能放下的最大字号（v1.9）：宽度≈线性于字号。

    对行数 L=1..9，字号上限取 min(w*0.95*L 容纳, h/(1.3L) 容纳, size0)，
    选使字号最大的 L（同字号取行数少）。返回估算字号（调用方需验证）。
    """
    ratio = text_w_at_size / max(1, size0)  # 该文本每字号单位的宽度
    best_s, best_l = min_size, 99
    for L in range(1, 10):
        s_w = int(w * 0.95 * L / max(ratio, 1e-6))
        s_h = int(h / (1.3 * L))
        s = min(size0, s_w, s_h)
        if s < min_size:
            continue
        if s > best_s or (s == best_s and L < best_l):
            best_s, best_l = s, L
    return best_s


def _bbox_angle_and_true_size(bbox: List[List[float]]) -> Tuple[float, float, float]:
    """计算倾斜 bbox 的角度和真实宽高（使用 cv2.minAreaRect 精确计算）

    返回 (angle_deg, true_width, true_height)
      - angle_deg: PIL 旋转角度（负值=顺时针），可直接传给 Image.rotate()
      - true_width: 文字方向的宽度（长边）
      - true_height: 垂直于文字方向的高度（短边）
    """
    pts = np.array(bbox, dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), cv_angle = rect

    # OpenCV minAreaRect: angle ∈ [-90, 0)，是长边与水平轴的夹角（顺时针为负）
    # width 始终是长边（文字方向），height 是短边（文字行高）
    # 确保 w >= h（文字行宽 >= 行高）
    if w < h:
        w, h = h, w
        cv_angle = cv_angle + 90  # 短边变长边，角度+90

    # cv_angle 已经是 PIL rotate 可直接使用的角度（负值=顺时针）
    return float(cv_angle), float(w), float(h)


def erase_text_region(image: np.ndarray, bbox: List[List[float]], pad: int = 3,
                      bg_color: Tuple[int, int, int] = None) -> np.ndarray:
    """
    擦除 bbox 内的文字。
    倾斜框（角度≥3°）：用多边形 mask 精确擦除
    正面框：用轴对齐矩形擦除
    如果提供 bg_color，用该颜色填充；否则自动采样周围背景色。
    """
    angle, _, _ = _bbox_angle_and_true_size(bbox)

    if abs(angle) >= 3.0:
        # 倾斜框：多边形 mask 精确填充
        return _erase_polygon(image, bbox, pad, bg_color)

    # 正面框：轴对齐矩形填充
    x, y, w, h = _bbox_to_xywh(bbox)
    h_img, w_img = image.shape[:2]

    # 外扩 pad
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w_img, x + w + pad)
    y1 = min(h_img, y + h + pad)

    # 如果没有指定背景色，采样周围区域
    if bg_color is None:
        bg_color = _sample_background_color(image, x, y, w, h)

    image[y0:y1, x0:x1] = bg_color
    return image


def _erase_polygon(image: np.ndarray, bbox: List[List[float]], pad: int = 2,
                   bg_color: Tuple[int, int, int] = None) -> np.ndarray:
    """用多边形 mask 精确擦除倾斜 bbox 内的文字"""
    pts = np.array(bbox, dtype=np.float32)

    # 多边形中心
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()

    # 向外扩展多边形（沿中心到顶点的方向扩展 pad 像素）
    if pad > 0:
        directions = pts - np.array([[cx, cy]])
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # 避免除零
        expanded = pts + (directions / norms) * pad
    else:
        expanded = pts

    expanded = expanded.astype(np.int32)

    # 用 cv2.fillPoly 填充
    if bg_color is None:
        # 从多边形中心采样背景色
        x_int, y_int = int(cx), int(cy)
        h_img, w_img = image.shape[:2]
        r = 5
        region = image[max(0, y_int - r):min(h_img, y_int + r),
                       max(0, x_int - r):min(w_img, x_int + r)]
        if region.size > 0:
            bg_color = tuple(int(c) for c in np.median(region.reshape(-1, 3), axis=0))
        else:
            bg_color = (255, 255, 255)

    cv2.fillPoly(image, [expanded], bg_color)
    return image


def _sample_background_color(image: np.ndarray, x: int, y: int, w: int, h: int,
                              margin: int = 4) -> Tuple[int, int, int]:
    """从 bbox 内部边缘采样背景色（中位数，抗噪）。

    采样 bbox 四条内边（上下左右各 margin 像素宽），
    这样做的好处是取到的是本区域的真实底色，不会被相邻格子的高亮色带偏。
    文字通常集中在格子中央，边缘像素大概率是纯背景。
    """
    h_img, w_img = image.shape[:2]

    # bbox 内部边界（clamp 到图像范围）
    inner_top = min(y + margin, y + h)
    inner_bottom = max(y + h - margin, y)
    inner_left = min(x + margin, x + w)
    inner_right = max(x + w - margin, x)

    # 中位数对少量重复不敏感，直接用 numpy 切片高效采集
    strips = []

    # 上边（内部）
    if inner_top > y:
        strips.append(image[y:inner_top, x:x + w].reshape(-1, 3))
    # 下边（内部）
    if inner_bottom < y + h:
        strips.append(image[inner_bottom:y + h, x:x + w].reshape(-1, 3))
    # 左边（内部，不含上下已覆盖区域）
    if inner_left > x:
        strips.append(image[inner_top:inner_bottom, x:inner_left].reshape(-1, 3))
    # 右边（内部）
    if inner_right < x + w:
        strips.append(image[inner_top:inner_bottom, inner_right:x + w].reshape(-1, 3))

    if not strips:
        # bbox 太小，直接取整个区域
        strips.append(image[y:y + h, x:x + w].reshape(-1, 3))

    all_samples = np.concatenate(strips, axis=0)
    if len(all_samples) == 0:
        return (255, 255, 255)

    median_color = tuple(int(c) for c in np.median(all_samples, axis=0))
    return median_color


def _quantize_font_size(size: int, step: int = 2) -> int:
    """字号量化到偶数，减少缓存条目。

    21/22/23 → 22，肉眼无差别，缓存命中率翻倍。
    """
    return max(8, ((size + step // 2) // step) * step)


def _is_cjk(text: str) -> bool:
    """文本是否主要含 CJK 字符（竖排仅对中文/日文有意义）"""
    if not text:
        return False
    cjk = sum(1 for ch in text if '一' <= ch <= '鿿' or '぀' <= ch <= 'ヿ')
    return cjk > len(text) * 0.3


def _choose_text_color(bg_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """根据背景色亮度选择黑色或白色文字，确保最大对比度。

    逻辑很简单：深色背景用白字，浅色背景用黑字。
    OCR 会丢失字的原始颜色信息（是否是标题、彩色字等），
    所以不应该试图恢复原色，而是直接用最高对比度的黑白。
    """
    # 感知亮度（人眼对绿色最敏感）
    bg_lum = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]

    # 阈值 128：中性灰为分界线
    if bg_lum > 128:
        # 亮底 → 黑字
        return (15, 15, 15)
    else:
        # 暗底 → 白字
        return (245, 245, 245)


# ============================================================================
# P0: 文字颜色采样（从原文提取真实颜色）
# ============================================================================

def _sample_text_colors(orig_bgr: np.ndarray, boxes: list) -> list:
    """从原始图像采样每个 bbox 内文字的原始颜色。

    用 Otsu 二值化找到文字像素核心（erode 去掉反锯齿边缘），
    取中位数作为文字色。返回 [(fg_rgb, bg_rgb), ...] 列表。

    低对比度回退：取最暗 25% 像素作为文字色估算。
    """
    h, w = orig_bgr.shape[:2]
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    results = []

    for bbox in boxes:
        # 兼容两种格式：纯 bbox 列表 或 带 bbox key 的 dict
        if isinstance(bbox, dict):
            bbox = bbox.get('bbox', bbox)
        pts = np.array(bbox)
        x1 = max(0, int(np.min(pts[:, 0])))
        y1 = max(0, int(np.min(pts[:, 1])))
        x2 = min(w, int(np.max(pts[:, 0])))
        y2 = min(h, int(np.max(pts[:, 1])))

        if x2 <= x1 + 1 or y2 <= y1 + 1:
            results.append(((30, 30, 30), (255, 255, 255)))
            continue

        roi_gray = gray[y1:y2, x1:x2]
        roi_bgr = orig_bgr[y1:y2, x1:x2]

        # Otsu 分离前/背景
        try:
            _, binimg = cv2.threshold(
                roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except cv2.error:
            results.append(((30, 30, 30), _sample_background_color(
                orig_bgr, x1, y1, x2 - x1, y2 - y1)))
            continue

        white = int((binimg == 255).sum())
        black = int(binimg.size - white)

        if min(white, black) < 0.02 * binimg.size:
            # 无清晰分割 → 回退黑白
            bg = _sample_background_color(orig_bgr, x1, y1, x2 - x1, y2 - y1)
            fg = _choose_text_color(bg)
            results.append((fg, bg))
            continue

        # 文字 = 少数类
        text_val = 255 if white <= black else 0
        m = (binimg == text_val)

        # Erode 取文字核心像素（去掉反锯齿边缘混合色）
        core = cv2.erode(m.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        sel = core if core.sum() >= 4 else m

        if sel.sum() >= 4:
            fg_bgr = np.median(roi_bgr[sel], axis=0)
        else:
            # 低对比度：取最暗 25% 为文字
            g = roi_gray
            thr = np.percentile(g, 25)
            sel2 = g <= thr
            fg_bgr = np.median(roi_bgr[sel2], axis=0) if sel2.sum() else np.array([0, 0, 0])

        # 背景色从非文字区域采样
        bg_sel = ~m
        if bg_sel.sum() >= 4:
            bg_bgr = np.median(roi_bgr[bg_sel], axis=0)
        else:
            bg_bgr = np.median(roi_bgr.reshape(-1, 3), axis=0)

        fg_rgb = tuple(int(c) for c in fg_bgr[::-1])  # BGR → RGB
        bg_rgb = tuple(int(c) for c in bg_bgr[::-1])
        results.append((fg_rgb, bg_rgb))

    return results


# ============================================================================
# P1: 字号跨框统一（quantize）
# ============================================================================

def _quantize_font_sizes(blocks_to_draw: list, rel: float = 0.16) -> dict:
    """将相似高度的框的字号聚类统一。

    同一菜单里 21/22/23px 的行高 → 统一为 22px，
    让整张菜单有标题/正文的层级感。

    返回 {block_index: unified_size} 字典。
    """
    if not blocks_to_draw:
        return {}

    # 基准字号（每个 block 的理想字号）
    def _base(item):
        pts = np.array(item['bbox'])
        h = max(1, int(np.max(pts[:, 1]) - np.min(pts[:, 1])))
        return int(round(h * 0.78))

    vals = [_base(item) for item in blocks_to_draw]
    if not vals:
        return {}

    # 聚类
    uniq = sorted(set(vals))
    clusters = [[uniq[0]]]
    for v in uniq[1:]:
        if v <= clusters[-1][-1] * (1 + rel):
            clusters[-1].append(v)
        else:
            clusters.append([v])

    # 每个聚类取中位数
    rep = {}
    for c in clusters:
        r = int(round(statistics.median(c)))
        for v in c:
            rep[v] = r

    # 映射回 block index
    result = {}
    for i, item in enumerate(blocks_to_draw):
        result[i] = rep.get(_base(item), _base(item))

    return result


# ============================================================================
# 描边检测（照片/纹理背景自动加描边）
# ============================================================================

def _needs_stroke(plate_bgr: np.ndarray, bbox) -> bool:
    """检测背景是否复杂（需要描边提升可读性）。"""
    if not os.environ.get("DRAW_STROKE", "1").strip().lower() in ("1", "true", "yes", "on"):
        return False
    pts = np.array(bbox)
    x1 = max(0, int(np.min(pts[:, 0])))
    y1 = max(0, int(np.min(pts[:, 1])))
    x2 = min(plate_bgr.shape[1], int(np.max(pts[:, 0])))
    y2 = min(plate_bgr.shape[0], int(np.max(pts[:, 1])))
    roi = plate_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(g.std()) > 24.0


def _luma(rgb: Tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def draw_chinese_text(
    pil_image: Image.Image,
    text: str,
    bbox: List[List[float]],
    color: Tuple[int, int, int] = (50, 50, 50)
) -> Image.Image:
    """
    在 bbox 内绘制中文文本，自动换行、字号缩放。
    """
    draw = ImageDraw.Draw(pil_img := pil_image)
    x, y, w, h = _bbox_to_xywh(bbox)
    if w <= 0 or h <= 0:
        return pil_image

    font_size = _quantize_font_size(max(int(h * 0.65), 10))
    min_font_size = max(8, min(10, h // 4))

    # Pre-cache fonts for all sizes we'll try
    fonts = {}
    for fsize in range(min_font_size, font_size + 1):
        fonts[fsize] = get_font(fsize)

    best_result = None

    for fsize in range(font_size, min_font_size - 1, -1):
        font = fonts[fsize]

        # Fast path: measure full text first
        bb = draw.textbbox((0, 0), text, font=font)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]

        if tw <= w and th <= h:
            # Single line fits perfectly
            best_result = (font, [text], [th], max(1, fsize // 10), fsize)
            break

        # Slow path: character-level wrapping
        lines = []
        current_line = ""
        for ch in text:
            test_line = current_line + ch
            bt = draw.textbbox((0, 0), test_line, font=font)
            cw = bt[2] - bt[0]
            if cw > w and current_line:
                lines.append(current_line)
                current_line = ch
            else:
                current_line = test_line
        if current_line:
            lines.append(current_line)

        if not lines:
            continue

        line_heights = []
        for line in lines:
            lb = draw.textbbox((0, 0), line, font=font)
            line_heights.append(lb[3] - lb[1])
        spacing = max(1, fsize // 10)
        total_h = sum(line_heights) + (len(lines) - 1) * spacing

        if total_h <= h:
            best_result = (font, lines, line_heights, spacing, fsize)
            break

    if best_result is None:
        font = fonts[min_font_size]
        char_w = draw.textbbox((0, 0), "中", font=font)[2]
        max_chars = max(1, w // max(1, char_w))
        lines = [text[:max_chars]]
        lb = draw.textbbox((0, 0), lines[0], font=font)
        line_heights = [lb[3] - lb[1]]
        spacing = 0
        best_result = (font, lines, line_heights, spacing, min_font_size)

    font, lines, line_heights, spacing, _used_size = best_result

    # Vertical center
    total_text_h = sum(line_heights) + (len(lines) - 1) * spacing
    start_y = y + max(0, (h - total_text_h) // 2)
    # CJK 字体 em-box 内部 leading 使字形偏下，向上微调
    start_y -= max(1, _used_size // 10)

    current_y = start_y
    for line, lh in zip(lines, line_heights):
        lb = draw.textbbox((0, 0), line, font=font)
        tw = lb[2] - lb[0]
        line_x = x + 3  # 居左，留 3px 内边距
        draw.text((line_x, current_y), line, fill=color, font=font)
        current_y += lh + spacing

    return pil_image


def render_translated_image(
    input_path: str,
    output_path: str,
    blocks: List[Dict],
    translated_texts: List[str]
) -> str:
    """
    主渲染函数：背景修复 + 绘制中文 → 保存 JPG。

    v1.7 改进管线：
      1. 构建文字 mask（Otsu 精确提取笔画）
      2. 采样原文颜色（P0）
      3. 背景修复（P4: LaMa/bgfill 替代纯色块）
      4. 字号跨框统一（P1）
      5. 复杂背景自动描边
      6. 绘制翻译文字

    回退：设 RENDER_NEW=0 仍用旧管线。
    """
    use_new = os.environ.get("RENDER_NEW", "1").strip().lower() in (
        "1", "true", "yes", "on")
    if not use_new:
        return _render_legacy(input_path, output_path, blocks, translated_texts)

    # ---- 1. 读取原图 ----
    pil_img = Image.open(input_path)
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
    orig_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    H, W = orig_bgr.shape[:2]

    # ---- 2. 构建需要绘制的 block 列表 ----
    trans_idx = 0
    blocks_to_draw = []
    for block in blocks:
        if block.get('should_translate', True):
            if trans_idx < len(translated_texts):
                blocks_to_draw.append({
                    'bbox': block.get('render_bbox', block['bbox']),
                    'text': translated_texts[trans_idx],
                    'vertical': block.get('vertical', False),
                    'preserve_bboxes': block.get('preserve_bboxes', []),
                })
                trans_idx += 1
            else:
                break

    if not blocks_to_draw:
        logger.info("没有需要渲染的翻译文本，直接保存原图")
        pil_img.save(output_path, 'JPEG', quality=85)
        return output_path

    logger.info(f"渲染 {len(blocks_to_draw)} 个翻译文本块（新管线）")

    # ---- 3. 构建文字 mask + 采样原文颜色（P0） ----
    boxes = []
    for item in blocks_to_draw:
        pts = np.array(item['bbox'])
        boxes.append([np.min(pts[:, 0]), np.min(pts[:, 1]),
                      np.max(pts[:, 0]), np.max(pts[:, 1])])

    color_info = _sample_text_colors(orig_bgr, blocks_to_draw)

    # ---- 4. 背景修复（P4） ----
    from menu_translate.inpaint import build_text_mask, dilate_mask, inpaint

    tight_mask = build_text_mask(orig_bgr, boxes)
    dilate_px = int(os.environ.get("MASK_DILATION", "5"))
    erase_mask = dilate_mask(tight_mask, dilate_px)

    # v3.0: 价格区域必须在膨胀后清零，避免反锯齿 halo 擦到相邻价格。
    for item in blocks_to_draw:
        for preserve_bbox in item.get('preserve_bboxes', []):
            pts = np.array(preserve_bbox)
            x1 = max(0, int(np.floor(np.min(pts[:, 0]))))
            y1 = max(0, int(np.floor(np.min(pts[:, 1]))))
            x2 = min(W, int(np.ceil(np.max(pts[:, 0]))))
            y2 = min(H, int(np.ceil(np.max(pts[:, 1]))))
            if x2 > x1 and y2 > y1:
                erase_mask[y1:y2, x1:x2] = 0

    plate_bgr = inpaint(orig_bgr, erase_mask, boxes=boxes)
    del tight_mask, erase_mask  # v1.9: 尽早释放全尺寸 mask（大图各 ~50MB）

    # ---- 5. 字号统一（P1） ----
    font_sizes = _quantize_font_sizes(blocks_to_draw)

    # ---- 6. 绘制翻译文字 ----
    pil_img = Image.fromarray(cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB))

    # 检查是否有倾斜框
    has_rotated = any(
        abs(_bbox_angle_and_true_size(item['bbox'])[0]) >= 3.0
        for item in blocks_to_draw
    )
    if has_rotated:
        pil_img = pil_img.convert('RGBA')

    draw = ImageDraw.Draw(pil_img)

    for i, (item, (fg_rgb, bg_rgb)) in enumerate(zip(blocks_to_draw, color_info)):
        # 描边检测
        stroke_w = 0
        stroke_color = None
        if _needs_stroke(plate_bgr, item['bbox']):
            size = font_sizes.get(i, 14)
            stroke_w = max(1, size // 14)
            stroke_color = (255, 255, 255) if _luma(fg_rgb) < 140 else (0, 0, 0)

        _draw_text_fast(
            draw, item['text'], item['bbox'],
            color=fg_rgb,           # P0: 原文颜色
            pil_image=pil_img if has_rotated else None,
            vertical=item.get('vertical', False),
            size=font_sizes.get(i),  # P1: 统一字号
            stroke_width=stroke_w,
            stroke_fill=stroke_color,
        )

    # ---- 7. 保存 JPG ----
    if pil_img.mode != 'RGB':
        bg = Image.new('RGB', pil_img.size, (255, 255, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        pil_img = bg
    pil_img.save(output_path, 'JPEG', quality=85)
    logger.info(f"翻译图片已保存: {output_path}")
    return output_path


def _render_legacy(
    input_path: str,
    output_path: str,
    blocks: List[Dict],
    translated_texts: List[str]
) -> str:
    """旧渲染管线（RENDER_NEW=0 时使用）"""
    # 1. 读取原图
    pil_img = Image.open(input_path)
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
    image = np.array(pil_img)

    # 2. 构建需要翻译的 block 与翻译文本的映射
    trans_idx = 0
    blocks_to_draw = []
    for block in blocks:
        if block.get('should_translate', True):
            if trans_idx < len(translated_texts):
                blocks_to_draw.append({
                    'bbox': block.get('render_bbox', block['bbox']),
                    'text': translated_texts[trans_idx],
                    'vertical': block.get('vertical', False),
                })
                trans_idx += 1
            else:
                break

    if not blocks_to_draw:
        logger.info("没有需要渲染的翻译文本，直接保存原图")
        pil_img.save(output_path, 'JPEG', quality=85)
        return output_path

    n_draw = len(blocks_to_draw)
    logger.info(f"渲染 {n_draw} 个翻译文本块（旧管线）")

    # 3. 为每个 block 提取颜色信息（在擦除之前）
    color_info = []
    for item in blocks_to_draw:
        angle, _, _ = _bbox_angle_and_true_size(item['bbox'])
        if abs(angle) >= 3.0:
            pts = np.array(item['bbox'])
            cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
            h_img, w_img = image.shape[:2]
            r = 5
            region = image[max(0, cy - r):min(h_img, cy + r),
                           max(0, cx - r):min(w_img, cx + r)]
            if region.size > 0:
                bg_color = tuple(int(c) for c in np.median(region.reshape(-1, 3), axis=0))
            else:
                bg_color = (255, 255, 255)
        else:
            x, y, w, h = _bbox_to_xywh(item['bbox'])
            if w <= 0 or h <= 0:
                color_info.append({'bg': (255, 255, 255), 'text': (30, 30, 30)})
                continue
            bg_color = _sample_background_color(image, x, y, w, h)
        text_color = _choose_text_color(bg_color)
        color_info.append({'bg': bg_color, 'text': text_color})

    # 4. 擦除所有需要翻译的区域（纯色块）
    for item, ci in zip(blocks_to_draw, color_info):
        image = erase_text_region(image, item['bbox'], pad=3, bg_color=ci['bg'])

    # 5. 检测倾斜框
    has_rotated = any(
        abs(_bbox_angle_and_true_size(item['bbox'])[0]) >= 3.0
        for item in blocks_to_draw
    )

    pil_img = Image.fromarray(image)
    if has_rotated:
        pil_img = pil_img.convert('RGBA')
    draw = ImageDraw.Draw(pil_img)

    for item, ci in zip(blocks_to_draw, color_info):
        _draw_text_fast(draw, item['text'], item['bbox'], color=ci['text'],
                        pil_image=pil_img if has_rotated else None,
                        vertical=item.get('vertical', False))

    # 6. 保存为 RGB JPG
    if pil_img.mode != 'RGB':
        bg = Image.new('RGB', pil_img.size, (255, 255, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        pil_img = bg
    pil_img.save(output_path, 'JPEG', quality=85)
    logger.info(f"翻译图片已保存: {output_path}")
    return output_path


def _draw_text_fast(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: List[List[float]],
    color: Tuple[int, int, int] = (30, 30, 30),
    pil_image: Image.Image = None,
    vertical: bool = False,
    size: int = None,           # P1: 预计算的字号（跳过搜索）
    stroke_width: int = 0,      # P4: 描边宽度
    stroke_fill: tuple = None,  # P4: 描边颜色
):
    """在已有 draw context 上绘制文本（支持倾斜框旋转文字 + 竖排文字）"""
    # 竖排文字：OCR 检测到原文为竖排（h > 1.5w），翻译中文也竖排
    if vertical and _is_cjk(text):
        _draw_vertical_text(draw, text, bbox, color)
        return

    # 检测倾斜角度
    angle, true_w, true_h = _bbox_angle_and_true_size(bbox)

    if abs(angle) >= 3.0:
        # 倾斜框：用旋转方式绘制
        if pil_image is not None:
            _draw_rotated_text(pil_image, text, bbox, color, angle, true_w, true_h)
        else:
            _draw_rotated_text_legacy(draw, text, bbox, color, angle, true_w, true_h)
        return

    # 正面框：直接水平绘制
    x, y, w, h = _bbox_to_xywh(bbox)
    if w <= 0 or h <= 0:
        return

    # P1: 使用预计算字号或执行字号搜索
    if size is not None:
        font_size = _quantize_font_size(size)
        font = get_font(font_size)

        # 尝试单行（v1.9: textlength 缓存测量，不栅格化）
        tw = _text_w(draw, text, font, font_size)
        th = _line_h(font, font_size)

        if tw <= w and th <= h:
            best_font = font
            best_font_size = font_size
            best_lines = [text]
            best_line_heights = [th]
            best_spacing = max(1, font_size // 10)
        else:
            # 需要换行：v1.9 解析估算目标字号 + 有界验证（≤3 次），
            # 取代逐号 -1 收缩 + 每号逐字重排（线上 CPU 渲染主瓶颈，
            # 4-10s/图 → ~1s）
            _size = _estimate_fit_size(tw, font_size, w, h)
            for _attempt in range(3):
                _font = get_font(_size)
                _lines = _wrap_cjk(draw, text, _font, w)
                _sp = max(1, _size // 10)
                if (_lines
                        and all(_text_w(draw, ln, _font, _size) <= w
                                for ln in _lines)
                        and _line_h(_font, _size) * len(_lines)
                            + _sp * (len(_lines) - 1) <= h):
                    break
                _size = max(8, _size - 2)
            else:
                _font = get_font(_size)
                _lines = _wrap_cjk(draw, text, _font, w)
            best_font = _font
            best_font_size = _size
            best_lines = _lines
            best_line_heights = [_line_h(_font, _size)] * len(_lines)
            best_spacing = max(1, _size // 10)
    else:
        # 无预计算字号（回退路径）—— v1.9 同样走解析估算 + 有界验证
        font_size = _quantize_font_size(max(int(h * 0.65), 10))
        min_font_size = max(8, min(10, h // 4))

        font = get_font(font_size)
        tw = _text_w(draw, text, font, font_size)
        th = _line_h(font, font_size)

        if tw <= w and th <= h:
            best_font = font
            best_font_size = font_size
            best_lines = [text]
            best_line_heights = [th]
            best_spacing = max(1, font_size // 10)
        else:
            _size = _estimate_fit_size(tw, font_size, w, h, min_font_size)
            for _attempt in range(3):
                _font = get_font(_size)
                _lines = _wrap_cjk(draw, text, _font, w)
                _sp = max(1, _size // 10)
                if (_lines
                        and all(_text_w(draw, ln, _font, _size) <= w
                                for ln in _lines)
                        and _line_h(_font, _size) * len(_lines)
                            + _sp * (len(_lines) - 1) <= h):
                    break
                _size = max(min_font_size, _size - 2)
            else:
                _font = get_font(_size)
                _lines = _wrap_cjk(draw, text, _font, w)
            best_font = _font
            best_font_size = _size
            best_lines = _lines
            best_line_heights = [_line_h(_font, _size)] * len(_lines)
            best_spacing = max(1, _size // 10)

    total_text_h = sum(best_line_heights) + (len(best_lines) - 1) * best_spacing
    start_y = y + max(0, (h - total_text_h) // 2)
    start_y -= max(1, best_font_size // 10)

    current_y = start_y
    for line, lh in zip(best_lines, best_line_heights):
        line_x = x + 3
        draw.text((line_x, current_y), line, fill=color, font=best_font,
                  stroke_width=stroke_width, stroke_fill=stroke_fill)
        current_y += lh + best_spacing


def _wrap_cjk(draw, text: str, font, max_w: int) -> list:
    """CJK 逐字 + 拉丁单词完整的断行。

    CJK 逐字 + 拉丁单词完整的断行策略，避免英文单词中间被截断。
    """
    # Tokenize: CJK 逐字，拉丁词完整，空格独立
    tokens = []
    buf = []
    for ch in text:
        if ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(" ")
        elif _is_cjk(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))

    # Wrap（v1.9: 宽度走 textlength 缓存，不再逐 token textbbox 栅格化；
    # CJK/拉丁 advance 宽度可加性足够，配合 _estimate_fit_size 的 0.95 余量）
    size = font.size
    lines = []
    cur = ""
    cur_w = 0.0
    for tk in tokens:
        tk_w = _text_w(draw, tk, font, size)
        if cur and cur_w + tk_w > max_w:
            lines.append(cur.rstrip())
            cur = "" if tk == " " else tk
            cur_w = 0.0 if tk == " " else tk_w
        else:
            cur += tk
            cur_w += tk_w
    if cur.strip():
        lines.append(cur.rstrip())
    return lines or [text]


def _draw_rotated_text(
    pil_image: Image.Image,
    text: str,
    bbox: List[List[float]],
    color: Tuple[int, int, int],
    angle: float,
    true_w: float,
    true_h: float
):
    """在倾斜框内绘制旋转文字

    将中文渲染在透明画布上，旋转匹配原文字角度，居中贴回 bbox 中心。
    pil_image: RGBA 模式的 PIL Image 对象
    """
    if true_w <= 0 or true_h <= 0:
        return

    w_int = max(1, int(true_w))
    h_int = max(1, int(true_h))

    # 字号基于真实行高
    font_size = _quantize_font_size(max(int(h_int * 0.65), 10))
    min_font_size = max(8, min(10, h_int // 4))

    best_font = None
    best_font_size = min_font_size
    best_lines = None
    best_line_heights = None
    best_spacing = 0
    best_total_h = 0

    tmp_img = Image.new('RGBA', (max(w_int * 2, 100), max(h_int * 2, 100)), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)

    # v1.9: 解析估算 + 有界验证，取代逐号收缩 + 逐字重排
    font = get_font(font_size)
    tw = _text_w(tmp_draw, text, font, font_size)
    th = _line_h(font, font_size)

    if tw <= w_int and th <= h_int:
        best_font = font
        best_font_size = font_size
        best_lines = [text]
        best_line_heights = [th]
        best_spacing = max(1, font_size // 10)
        best_total_h = th
    else:
        _size = _estimate_fit_size(tw, font_size, w_int, h_int, min_font_size)
        for _attempt in range(3):
            _font = get_font(_size)
            _lines = _wrap_cjk(tmp_draw, text, _font, w_int)
            _sp = max(1, _size // 10)
            if (_lines
                    and all(_text_w(tmp_draw, ln, _font, _size) <= w_int
                            for ln in _lines)
                    and _line_h(_font, _size) * len(_lines)
                        + _sp * (len(_lines) - 1) <= h_int):
                break
            _size = max(min_font_size, _size - 2)
        else:
            _font = get_font(_size)
            _lines = _wrap_cjk(tmp_draw, text, _font, w_int)
        best_font = _font
        best_font_size = _size
        best_lines = _lines
        best_line_heights = [_line_h(_font, _size)] * len(_lines)
        best_spacing = max(1, _size // 10)
        best_total_h = (sum(best_line_heights)
                        + best_spacing * (len(best_lines) - 1))

    # 在透明画布上渲染文字
    pad = 4
    canvas_w = w_int + pad * 2
    canvas_h = max(1, best_total_h) + pad * 2
    text_img = Image.new('RGBA', (canvas_w, canvas_h), (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_img)

    start_y = (canvas_h - best_total_h) // 2
    start_y -= max(1, best_font_size // 10)

    current_y = max(0, start_y)
    for line, lh in zip(best_lines, best_line_heights):
        text_draw.text((pad, current_y), line, fill=(*color, 255), font=best_font)
        current_y += lh + best_spacing

    # 旋转文字匹配 bbox 角度
    # cv2.minAreaRect angle ∈ [-90, 0)，负值=长边顺时针倾斜
    # PIL rotate(+) = 逆时针，所以取 -angle 使文字顺时针倾斜匹配 bbox
    rotated = text_img.rotate(-angle, expand=True, resample=Image.BICUBIC,
                              fillcolor=(0, 0, 0, 0))

    # 计算 bbox 中心点坐标
    pts = np.array(bbox)
    cx = pts[:, 0].mean()
    cy = pts[:, 1].mean()

    # 粘贴位置：使旋转后图片中心对齐 bbox 中心
    rw, rh = rotated.size
    paste_x = int(cx - rw / 2)
    paste_y = int(cy - rh / 2)

    # 确保主图是 RGBA
    if pil_image.mode != 'RGBA':
        pil_image = pil_image.convert('RGBA')
    pil_image.paste(rotated, (paste_x, paste_y), rotated)


def _draw_rotated_text_legacy(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: List[List[float]],
    color: Tuple[int, int, int],
    angle: float,
    true_w: float,
    true_h: float
):
    """（回退）通过 draw 对象绘制旋转文字"""
    _draw_rotated_text(draw._image if hasattr(draw, '_image') else Image.new('RGBA', (1, 1)),
                       text, bbox, color, angle, true_w, true_h)


def _draw_vertical_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: List[List[float]],
    color: Tuple[int, int, int],
):
    """在竖排 bbox 内从上到下、从右到左绘制中文翻译。

    传统日/中竖排：文字从上到下排列，多列时从右向左填充。
    字号从 bbox 宽度推算（竖排下 width 是列宽，height 是行高方向）。
    """
    x, y, w, h = _bbox_to_xywh(bbox)
    if w <= 0 or h <= 0:
        return

    # 去掉空格 + 纯 CJK 字符列表
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return

    # 字号基于列宽（竖排下每个字符占一列）
    font_size = _quantize_font_size(max(int(w * 0.72), 8))
    min_font_size = max(8, min(10, w // 2))

    best = None
    for fsize in range(font_size, min_font_size - 1, -1):
        font = get_font(fsize)
        cell_w = fsize  # 字符宽度 ≈ 字号
        cell_h = fsize  # 字符高度 ≈ 字号（含行间距）
        per_column = max(1, int(h // cell_h))  # 每列能放几个字
        n_cols = (len(chars) + per_column - 1) // per_column
        # 所有列总宽 + 列间距
        total_w = n_cols * cell_w + max(0, n_cols - 1) * 1
        if total_w <= w:
            best = (font, cell_h, per_column, n_cols, fsize)
            break
        # 保留最小字号作为回退
        if best is None:
            best = (font, cell_h, per_column, n_cols, fsize)

    if best is None:
        font = get_font(min_font_size)
        cell_h = min_font_size
        per_column = max(1, int(h // cell_h))
        n_cols = (len(chars) + per_column - 1) // per_column
        best = (font, cell_h, per_column, n_cols, min_font_size)

    font, cell_h, per_column, n_cols, fsize = best

    # 从右向左排列各列
    columns = [chars[i:i + per_column] for i in range(0, len(chars), per_column)]
    total_h = min(cell_h * per_column, cell_h * max(len(c) for c in columns))
    start_y = y + max(0, (h - total_h) // 2)

    for col_idx, column in enumerate(columns):
        # 右列先（传统竖排方向）
        x_col = x + w - (col_idx + 1) * (fsize + 1)
        col_h = cell_h * len(column)
        y_offset = start_y + max(0, (total_h - col_h) // 2)
        for char_idx, ch in enumerate(column):
            char_w = draw.textbbox((0, 0), ch, font=font)[2]
            char_x = x_col + max(0, (fsize - char_w) / 2.0)
            draw.text((char_x, y_offset + char_idx * cell_h), ch,
                      fill=color, font=font)
