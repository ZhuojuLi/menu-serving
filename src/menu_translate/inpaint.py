# -*- coding: utf-8 -*-
"""图像修复模块：背景重建（LaMa）+ 纯色填充回退。

背景修复策略：LaMa 深度学习修复（照片/纹理背景）+ bgfill 逐框中位数填充（纯色菜单）。

策略链：
  1. LaMa (big-lama) — 深度学习修复，照片/纹理背景最佳
  2. bgfill — 逐框中位数背景色填充，纯色菜单效果完美
  3. 纯色填充 — 最终回退（等同于原 erase_text_region）

控制：INPAINT_METHOD 环境变量 (lama | bgfill | adaptive | none)
      LAMA_MODEL_PATH 环境变量指定模型路径
"""

import os
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_lama_model = None      # (model, torch, device) 单例
_lama_load_failed = False

# 默认 LaMa 模型路径（多路径 fallback：环境变量 > Docker 镜像内 > Ceph 挂载 > 项目本地）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LAMA_PATH = os.environ.get("LAMA_MODEL_PATH", "")
if not DEFAULT_LAMA_PATH:
    _candidates = [
        os.path.join(_PROJECT_ROOT, "models", "lama", "big-lama.pth"),
        os.path.join(os.environ.get("MODELS_ROOT", "/models"), "lama", "big-lama.pth"),
    ]
    for _c in _candidates:
        if os.path.exists(_c):
            DEFAULT_LAMA_PATH = _c
            break
    else:
        DEFAULT_LAMA_PATH = _candidates[0]  # fallback: 加载时再报错

# 修复方法
INPAINT_METHOD = os.environ.get("INPAINT_METHOD", "bgfill").lower()
INPAINT_DEVICE = os.environ.get("INPAINT_DEVICE", "cuda")
INPAINT_MAX_SIZE = int(os.environ.get("INPAINT_MAX_SIZE", "1600"))
INPAINT_BG_STD_THRESHOLD = float(os.environ.get("INPAINT_BG_STD_THRESHOLD", "18"))
INPAINT_CONTEXT_PAD = int(os.environ.get("INPAINT_CONTEXT_PAD", "24"))
TELEA_RADIUS = float(os.environ.get("TELEA_RADIUS", "3"))


# ============================================================================
# Mask 构建
# ============================================================================

def build_text_mask(img_bgr, boxes):
    """构建精确的文字笔画 mask（Otsu 二值化提取每个 bbox 内的文字像素）。

    DBNet 检测框通常比实际文字大，用 Otsu 找到墨水像素，
    返回的 mask 仅标记文字笔画，背景区域为 0。

    返回 uint8 mask (0/255)。
    """
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    for (x1, y1, x2, y2) in boxes:
        x1 = max(0, min(w - 1, int(x1)))
        x2 = max(0, min(w, int(x2)))
        y1 = max(0, min(h - 1, int(y1)))
        y2 = max(0, min(h, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue

        roi = gray[y1:y2, x1:x2]

        # Otsu 分离前景（文字）和背景
        try:
            _, binimg = cv2.threshold(
                roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except cv2.error:
            mask[y1:y2, x1:x2] = 255
            continue

        white = int((binimg == 255).sum())
        black = int(binimg.size - white)
        # 文字 = 少数类
        text_val = 255 if white <= black else 0
        roi_mask = np.where(binimg == text_val, 255, 0).astype(np.uint8)

        # 低对比、渐变或近乎纯色区域可能令 Otsu 的少数类非常小。旧逻辑在
        # 此处把整个 OCR 框设为 mask，随后 bgfill 就会产生醒目的矩形色块。
        # 保留能够证明是文字的少数类像素；证据不足时宁可跳过，避免毁掉背景。
        min_ratio = min(white, black) / float(binimg.size)
        min_evidence = max(4, int(roi_mask.size * 0.0005))
        if min_ratio < 0.02 and cv2.countNonZero(roi_mask) < min_evidence:
            continue
        mask[y1:y2, x1:x2] = roi_mask

    return mask


def dilate_mask(mask, px):
    """膨胀 mask 覆盖反锯齿光晕。"""
    if not px or px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
    return cv2.dilate(mask, k)


# ============================================================================
# bgfill — 逐框背景色填充
# ============================================================================

def _bgfill_inpaint(img_bgr, mask, boxes, pad=7):
    """逐框用中位数背景色填充文字区域。

    优于单色块填充：每个框用自身的背景色，不同颜色的框不会互相影响。
    v1.9: 原地修改（调用方在取色之后调用，不再需要原图），
    省一份全尺寸拷贝（大图 ~150MB，线上 RAM OOM SIGKILL 的帮凶之一）。
    """
    out = img_bgr  # 原地修改，不复制
    H, W = img_bgr.shape[:2]
    if not boxes:
        return out

    for (x1, y1, x2, y2) in boxes:
        x1b = max(0, int(x1) - pad)
        y1b = max(0, int(y1) - pad)
        x2b = min(W, int(x2) + pad)
        y2b = min(H, int(y2) + pad)
        if x2b <= x1b or y2b <= y1b:
            continue

        m = mask[y1b:y2b, x1b:x2b] > 0
        if not m.any():
            continue

        reg = out[y1b:y2b, x1b:x2b]
        bg = reg[~m]
        if bg.shape[0] < 3:
            continue

        reg[m] = np.median(bg, axis=0)

    return out


def _box_to_rect(box, width, height):
    """Return a clipped axis-aligned rectangle for either rect or quad input."""
    arr = np.asarray(box, dtype=np.float32)
    if arr.size == 4:
        x1, y1, x2, y2 = arr.reshape(-1).tolist()
    else:
        pts = arr.reshape(-1, 2)
        x1, y1 = pts.min(axis=0).tolist()
        x2, y2 = pts.max(axis=0).tolist()
    x1 = max(0, min(width, int(np.floor(x1))))
    y1 = max(0, min(height, int(np.floor(y1))))
    x2 = max(0, min(width, int(np.ceil(x2))))
    y2 = max(0, min(height, int(np.ceil(y2))))
    return x1, y1, x2, y2


def _adaptive_inpaint(img_bgr, mask, boxes):
    """Use median fill on flat areas and local Telea repair on complex backgrounds.

    Only pixels selected by ``mask`` are written back. This invariant prevents a
    local repair from softening or recolouring surrounding menu content.
    """
    # render.py no longer needs the pristine BGR buffer after colour sampling.
    # Reuse it in place, matching v3.3's memory profile on very large menus.
    # Delay writes until all repairs have been computed so overlapping/context
    # boxes always sample the same pristine source pixels.
    out = img_bgr
    height, width = img_bgr.shape[:2]
    pending = mask.astype(bool).copy()
    updates = []

    for box in boxes or []:
        x1, y1, x2, y2 = _box_to_rect(box, width, height)
        if x2 <= x1 or y2 <= y1:
            continue

        pending_view = pending[y1:y2, x1:x2]
        processed = pending_view.copy()
        if not processed.any():
            continue

        pad = max(1, INPAINT_CONTEXT_PAD)
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(width, x2 + pad), min(height, y2 + pad)
        roi = img_bgr[ry1:ry2, rx1:rx2]
        roi_mask = mask[ry1:ry2, rx1:rx2]

        background = roi[roi_mask == 0]
        if background.size == 0:
            background = img_bgr[mask == 0]

        if background.size:
            luminance = cv2.cvtColor(
                background.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY
            ).reshape(-1)
            bg_std = float(luminance.std())
        else:
            bg_std = float("inf")

        if bg_std <= INPAINT_BG_STD_THRESHOLD and background.size:
            fill = np.median(background, axis=0).astype(np.uint8)
            updates.append((x1, y1, x2, y2, processed, fill))
        else:
            repaired = cv2.inpaint(
                roi, roi_mask.astype(np.uint8), TELEA_RADIUS, cv2.INPAINT_TELEA
            )
            repaired_core = repaired[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1]
            updates.append((
                x1, y1, x2, y2, processed, repaired_core[processed].copy()
            ))

        pending_view[processed] = False

    # Boxes can disagree with a clipped mask. Repair leftovers globally while
    # still preserving every pixel outside the selected mask byte-for-byte.
    if pending.any():
        repaired = cv2.inpaint(
            img_bgr, pending.astype(np.uint8) * 255, TELEA_RADIUS, cv2.INPAINT_TELEA
        )
        out[pending] = repaired[pending]

    for x1, y1, x2, y2, selected, replacement in updates:
        core = out[y1:y2, x1:x2]
        core[selected] = replacement

    return out


# ============================================================================
# 纯色填充回退
# ============================================================================

def _solid_fill_inpaint(img_bgr, mask, boxes):
    """纯色填充回退：对每个 bbox 用边缘采样色填充。"""
    out = img_bgr.copy()
    H, W = img_bgr.shape[:2]

    for (x1, y1, x2, y2) in (boxes or []):
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(W, int(x2)), min(H, int(y2))
        if x2i <= x1i or y2i <= y1i:
            continue

        roi = out[y1i:y2i, x1i:x2i]
        # 从 bbox 边缘采样背景色
        strips = []
        margin = 3
        ih, iw = roi.shape[:2]
        if ih > margin * 2:
            strips.append(roi[:margin, :].reshape(-1, 3))
            strips.append(roi[-margin:, :].reshape(-1, 3))
        if iw > margin * 2:
            strips.append(roi[:, :margin].reshape(-1, 3))
            strips.append(roi[:, -margin:].reshape(-1, 3))
        if strips:
            bg = np.median(np.concatenate(strips, axis=0), axis=0)
        else:
            bg = np.array([255, 255, 255])
        roi[:] = bg.astype(np.uint8)

    return out


# ============================================================================
# LaMa 推理
# ============================================================================

def _load_lama():
    """加载 big-lama 模型（单例，惰性加载）。"""
    global _lama_model, _lama_load_failed

    if _lama_model is not None or _lama_load_failed:
        return _lama_model

    ckpt_path = DEFAULT_LAMA_PATH
    if not os.path.exists(ckpt_path):
        # 尝试 .pth → .ckpt → .pt 各种扩展名
        for ext in ('.pth', '.ckpt', '.pt'):
            alt = ckpt_path.replace('.pth', ext).replace('.ckpt', ext).replace('.pt', ext)
            if os.path.exists(alt):
                ckpt_path = alt
                break
        else:
            logger.warning("LaMa 模型未找到: %s", DEFAULT_LAMA_PATH)
            _lama_load_failed = True
            return None

    try:
        import torch
        from menu_translate.lama_ffc import make_big_lama

        device = INPAINT_DEVICE
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"

        logger.info("加载 LaMa 模型: %s (device=%s)", ckpt_path, device)

        model = make_big_lama()

        # 加载权重（支持 .pth 纯 state_dict 和 .ckpt Lightning checkpoint）
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

        if 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
            # PyTorch Lightning checkpoint：提取 generator 权重
            state = {}
            for k, v in checkpoint['state_dict'].items():
                # Lightning 包装: model.model.X → model.X
                if k.startswith('model.'):
                    k = k[6:]  # 去掉 'model.' 前缀
                # 有些 checkpoint 有 'generator.' 前缀
                if k.startswith('generator.'):
                    k = k[10:]
                state[k] = v
        elif 'model' in checkpoint:
            state = checkpoint['model']
        else:
            state = checkpoint

        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()

        _lama_model = (model, torch, device)
        logger.info("LaMa 加载完成 (device=%s)", device)

    except Exception as e:
        logger.warning("LaMa 加载失败 (%s)，将回退到 bgfill", e)
        _lama_load_failed = True
        _lama_model = None

    return _lama_model


def _pad_to_mod(x, mod=8):
    """Padding 到 mod 的倍数（LaMa 卷积步长要求）。"""
    _, _, h, w = x.shape
    ph = (mod - h % mod) % mod
    pw = (mod - w % mod) % mod
    if ph or pw:
        x = __import__('torch').nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def _lama_inpaint(img_bgr, mask):
    """LaMa 深度学习修复。返回修复后的 BGR 图像，失败返回 None。"""
    loaded = _load_lama()
    if loaded is None:
        return None

    model, torch, device = loaded

    H, W = img_bgr.shape[:2]
    scale = 1.0

    # 大图缩放（节省显存/时间）
    long_side = max(H, W)
    if INPAINT_MAX_SIZE and long_side > INPAINT_MAX_SIZE:
        scale = INPAINT_MAX_SIZE / float(long_side)

    if scale != 1.0:
        small = cv2.resize(img_bgr,
                           (int(round(W * scale)), int(round(H * scale))),
                           interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask,
                                (small.shape[1], small.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
    else:
        small, small_mask = img_bgr, mask

    # 预处理：RGB [0,1] 范围
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m = (small_mask > 0).astype(np.float32)

    with torch.no_grad():
        # 拼接 image + mask 作为 4 通道输入
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)
        inp = torch.cat([img_t, mask_t], dim=1)

        inp, h0, w0 = _pad_to_mod(inp, 8)
        out = model(inp)
        out = out[:, :, :h0, :w0]
        out_np = out[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()

    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

    if scale != 1.0:
        out_bgr = cv2.resize(out_bgr, (W, H), interpolation=cv2.INTER_LINEAR)

    return out_bgr


# ============================================================================
# 公开 API
# ============================================================================

def inpaint(img_bgr, mask, boxes=None, method=None):
    """修复被 mask 标记的文字区域为背景。

    Args:
        img_bgr: 原始 BGR 图像 (H, W, 3)
        mask: 文字 mask (H, W) uint8，255=文字区域
        boxes: [[x1,y1,x2,y2], ...] bbox 列表（bgfill 模式需要）
        method: 'lama' | 'bgfill' | 'adaptive' | 'none'，默认取环境变量 INPAINT_METHOD

    Returns:
        修复后的 BGR 图像
    """
    if mask is None or int((mask > 0).sum()) == 0:
        return img_bgr.copy()

    method = method or INPAINT_METHOD

    if method == "none":
        return img_bgr.copy()

    if method == "adaptive":
        return _adaptive_inpaint(img_bgr, mask, boxes)

    # LaMa 优先
    if method == "lama":
        result = _lama_inpaint(img_bgr, mask)
        if result is not None:
            # 只替换 mask 区域，其余保持原像素（byte-identical blend）
            m3 = (mask > 0)[:, :, None]
            return np.where(m3, result, img_bgr)
        logger.info("LaMa 失败，回退到 bgfill")

    # bgfill 回退
    return _bgfill_inpaint(img_bgr, mask, boxes)


def warmup_lama():
    """预热 LaMa 模型（启动时调用，让首次请求不等待加载）。"""
    if INPAINT_METHOD == "lama":
        _load_lama()
