# -*- coding: utf-8 -*-
"""OCR 模块 — PP-OCRv6 优先方案（RapidOCR 加速）

策略（v4.2 修复 — 2026-06-26）：
  检测: PP-OCRv6_small_det（ImageNet 归一化）
  识别: PP-OCRv6_medium_rec 作为主引擎（拉丁/CJK/日文全支持，~18708 字符）
       + 主动探测泰文/阿拉伯文回退引擎（v6 字典不含这两种文字，不能依赖 v6 输出检测）

  引擎选择: v6 优先，非跨引擎取 max confidence（v5/v4 引擎的 score 不与 v6 可比）
          → 主动探测 v6 无法处理的脚本（泰/阿），用回退引擎覆盖对应文本块

8 语种：英/西/德/意/葡/日（v6 统一模型）+ 泰（v5 探针）+ 阿（v5 探针）
"""
import os
import re
import time
import logging
from typing import List, Dict, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_initialized = False
_master = None         # 提供 det+cls+第一个 rec（v6）
_rec_engines: Dict[str, object] = {}

# 水印倾斜角阈值：检测框上边倾斜超过此角度的视为水印碎片，直接丢弃
WATERMARK_ANGLE_THRESHOLD = 5.0  # 度（v7.3 验证值；勿用自适应高阈值，会放水水印碎片）

# 模型目录: 优先用环境变量 MODELS_ROOT，其次挂载点 /models，最后本地
_MODELS_ROOT = os.environ.get('MODELS_ROOT', '/models')
_MODELS_DIR = os.path.join(_MODELS_ROOT, "rapidocr_multilang")
if not os.path.isdir(_MODELS_DIR):
    _MODELS_DIR = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "models", "rapidocr_multilang"
    )
_V6_DIR = os.path.join(_MODELS_DIR, "v6")

# 识别模型
# v6 统一模型：支持拉丁（含变音符）、CJK、日文假名、符号/emoji（~18708 字符）
# 拉丁和日文不再需要 v5/v4 辅助引擎（跨引擎 score 不可比，反而引入错误）
# 仅保留 v6 字典不支持的泰文/阿拉伯文作为按需回退引擎
REC_MODELS = {
    "v6":     os.path.join(_V6_DIR, "PP-OCRv6_medium_rec.onnx"),
}

# 按需回退引擎：仅当检测到对应脚本时才加载和运行
FALLBACK_REC_MODELS = {
    "thai":   os.path.join(_MODELS_DIR, "th_PP-OCRv5_rec_mobile.onnx"),
    "arabic": os.path.join(_MODELS_DIR, "arabic_PP-OCRv5_rec_mobile.onnx"),
}

# 保留路径引用（向后兼容），但不再主动加载
_LEGACY_REC_MODELS = {
    "latin":  os.path.join(_MODELS_DIR, "latin_PP-OCRv5_rec_mobile.onnx"),
    "japan":  os.path.join(_MODELS_DIR, "japan_PP-OCRv4_rec_mobile.onnx"),
}

# v6 识别字符字典（从 inference.yml 提取）
REC_KEYS = {
    "v6": os.path.join(_V6_DIR, "ppocr_keys_v6.txt"),
}

# 识别宽度分桶阈值：crop 宽高比超过此值归入更窄 batch 的桶，
# 避免一个超宽行把同 batch 正常行全部 pad 到同等宽度浪费计算。
# 设 0 可关闭分桶，恢复原始单 batch 行为。
OCR_REC_WIDE_RATIO = float(os.environ.get("OCR_REC_WIDE_RATIO", "32"))
OCR_REC_ULTRAWIDE_RATIO = float(os.environ.get("OCR_REC_ULTRAWIDE_RATIO", "48"))

# v1.7: det 输入尺寸收敛 —— ORT BFCArena 对每种输入尺寸缓存专属中间块、
# 只进不出。v1.5（det 2560 + 放大重试双趟）在线上混合尺寸连跑 20-30 张后
# arena 楔死（"Available memory of 0"，v1.5/v1.6 两轮提交实爆）。
# 收敛规则：长边 ≤2048 走原生尺寸（v1.4 全量验证稳定的尺寸域）；
# 长边 >2048 一律 pad 到 2560×2560 固定尺寸（右下黑边，零坐标偏移）——
# det 行为与 v1.5 完全一致（等比缩放到长边 2560 的数学不变），
# 只是输入张量形状统一为 1×3×2560×2560，arena 只有一个大尺寸类。
DET_FIXED_SIZE = 2560   # 固定 det 尺寸（= det limit_side_len）
DET_NATIVE_MAX = 2048   # 长边 ≤ 此值保持原生尺寸路径


def _preload_cudnn9():
    """用 ctypes 预加载 cuDNN 9，不修改 LD_LIBRARY_PATH（避免干扰 torch）"""
    import ctypes
    try:
        import nvidia.cudnn
        cudnn_lib = os.path.join(nvidia.cudnn.__path__[0], "lib", "libcudnn.so.9")
        if os.path.exists(cudnn_lib):
            ctypes.CDLL(cudnn_lib, mode=ctypes.RTLD_GLOBAL)
            logger.debug(f"cuDNN 9 已预加载: {cudnn_lib}")
    except Exception:
        logger.warning("cuDNN 9 预加载失败，OCR 将回退到 CPU")


def _crop_img_list(img: np.ndarray, boxes) -> List[np.ndarray]:
    """从检测框裁剪图像列表"""
    h, w = img.shape[:2]
    crops = []
    for box in boxes:
        pts = np.array(box)
        x_min = max(0, int(pts[:, 0].min()))
        x_max = min(w, int(pts[:, 0].max()))
        y_min = max(0, int(pts[:, 1].min()))
        y_max = min(h, int(pts[:, 1].max()))
        if x_min >= x_max or y_min >= y_max:
            crops.append(np.full((48, 48, 3), 255, dtype=np.uint8))
        else:
            crops.append(img[y_min:y_max, x_min:x_max, :])
    return crops


def _init_engines():
    """初始化 v6 主引擎（检测 + 分类 + 识别）。

    回退引擎（thai/arabic）不在启动时加载，而是在首次遇到对应语言时按需加载，
    避免不必要的显存占用和初始化耗时。
    """
    global _initialized, _master, _rec_engines
    if _initialized:
        return

    # 预加载 cuDNN 9：调 ctypes 使动态链接器在 onnxruntime import 前解析符号
    _preload_cudnn9()

    from rapidocr import RapidOCR

    logger.info("初始化 PP-OCRv6 OCR（v6 主引擎，泰/阿按需回退）...")
    t0 = time.time()

    # === 模型路径 ===
    # v6 检测模型（PP-OCRv6_medium_det，~12M 参数，+4.6% 精度，ImageNet 归一化）
    det_path = os.path.join(_V6_DIR, "PP-OCRv6_medium_det.onnx")
    # 分类模型（沿用 v5，v6 无单独 cls 模型）
    cls_path = os.path.join(_MODELS_DIR, "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx")

    # 主引擎：v6 检测 + v5 分类 + v6 识别
    first_rec_path = REC_MODELS["v6"]

    _master = RapidOCR(params={
        # === 检测模型配置 ===
        "Det.model_path": det_path,
        # 检测分辨率上限 2560（v1.5 起，原 2048）：
        # 历史：v2.2 生产事故（Qwen3-14B 占 14G 显存池）把上限压到 2048 防 OOM；
        # v1.5 翻译模型已回退 Hy-MT2-7B-INT4（gpu_mem 0.35 ≈ 7G 池），
        # 显存宽裕（总账: vLLM 7G + ORT ≤3G + 瞬时 ~2G ≈ 12G < 20G）。
        # 提上限的收益：小字场景（屏幕菜单/密集折页/远景拍照）det 召回大幅提升
        # （badcase 1_22: 30→101 块，3_6: 28→202 块），配合 run_ocr 自适应放大。
        "Det.limit_side_len": 2560,
        "Det.limit_type": "max",
        # v6 检测使用 ImageNet 归一化（与 v5 的 mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5] 不同）
        "Det.mean": [0.485, 0.456, 0.406],
        "Det.std": [0.229, 0.224, 0.225],
        # v6 DB 后处理参数（来自 inference.yml）
        "Det.thresh": 0.2,
        "Det.box_thresh": 0.45,
        "Det.max_candidates": 3000,
        "Det.unclip_ratio": 1.4,

        # === 分类模型配置 ===
        "Cls.model_path": cls_path,

        # === 识别模型配置 ===
        "Rec.model_path": first_rec_path,
        # v6 字符字典（18708 字符，支持拉丁/CJK/日文）
        "Rec.rec_keys_path": REC_KEYS["v6"],
        # 识别批大小：默认 6 在 200+ 块的密集菜单上要串行跑 40+ 批（rec ~2.7s），
        # 16 可把 rec 压到 ~1.8s（batch32 峰值 ~2.3G 在 10G vGPU 切片上与 vLLM 争抢显存，
        # 容易触发 vGPU cudaMalloc 阻塞 → 队列挂死）；回退引擎保持 6。
        "Rec.rec_batch_num": 16,

        # === GPU 加速配置 ===
        "EngineConfig.onnxruntime.use_cuda": True,
        # cuDNN HEURISTIC vs EXHAUSTIVE: HEURISTIC 直接选最优算法（微秒级），
        # 默认 EXHAUSTIVE 每遇新尺寸就穷举（5-7s），菜单场景 HEURISTIC 足够
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
        # 显存护栏（与 vLLM 共享 20G vGPU 配额）：
        # - arena 策略保持默认 kNextPowerOfTwo：块尺寸种类少、跨图复用率高。
        #   教训：v2.2 曾改 kSameAsRequested 想省圆整浪费，但菜单图尺寸各异，
        #   每种尺寸的缓存块都复用不上，arena 只进不出被塞满（3G 上限下
        #   "Available 349MB < requested 481MB"）→ 整图 OCR 失败。勿改。
        # - gpu_mem_limit 5G（v1.7 起，原 3G；OCR_DET_ARENA_GB 可调）：v1.5 把
        #   det 上限抬到 2560 后，单个 Conv 中间张量 ~480MB（2048 时 ~300MB），
        #   2560 工作集 + 尺寸多样性在 3G 上限下连跑 20-30 张必楔死
        #   （"Available memory of 0"，v1.5/v1.6 两轮提交实爆）。
        #   总账: vLLM 0.35(7G) + ORT ≤5G + vLLM 瞬时 ~2G ≈ 14G < 20G。
        #   配合 v1.7 固定尺寸 det（>2048 一律 pad 2560×2560），arena warmup
        #   即达稳态，运行期零新增分配，5G 有充足余量。
        "EngineConfig.onnxruntime.cuda_ep_cfg.gpu_mem_limit":
            int(float(os.environ.get("OCR_DET_ARENA_GB", "5")) * 1024**3),
    })

    # v6 已覆盖拉丁/CJK/日文，回退引擎（泰/阿）按需加载，不在启动时初始化
    _rec_engines = {}  # 按需填充

    # v1.4: 记录 ORT 实际 provider —— CUDA EP 初始化失败会静默回退 CPU，
    # det 从 ~800ms 跌到 ~13s（v1.3 提交疑似踩中），启动时打日志便于确认
    try:
        import onnxruntime as _ort
        logger.info(f"ORT device={_ort.get_device()}, "
                    f"providers={_ort.get_available_providers()}")
    except Exception as e:
        logger.warning(f"ORT provider 探测失败: {e}")

    # === 多宽度 warmup：提前触发 CUDA kernel 编译 ===
    _warmup_multi_width()

    # v1.7: det 大图预热改为 2560×2560 固定尺寸 —— 与 _pad_det_input 的
    # 唯一大尺寸类对齐，warmup 即把 arena 推到稳态高水位，运行期零新增分配
    try:
        dummy_big = np.full((DET_FIXED_SIZE, DET_FIXED_SIZE, 3), 128, dtype=np.uint8)
        _master.text_det(dummy_big)
        logger.info("det 2560x2560 固定尺寸 warmup 完成")
    except Exception as e:
        logger.debug(f"det 大图 warmup 异常: {e}")

    # 用真实图片端到端预热
    warmup_paths = [
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "menu.png"),
        "/app/assets/warmup_test.jpg",
    ]
    _initialized = True  # 防止递归
    for wp in warmup_paths:
        if os.path.exists(wp):
            try:
                _ = run_ocr(wp)
                break
            except Exception as e:
                logger.debug(f"预热异常: {e}")

    logger.info(f"PP-OCRv6 OCR 就绪 ({time.time()-t0:.1f}s)")


def _warmup_multi_width():
    """用覆盖常用尺寸的假数据预热，提前编译所有 CUDA kernel"""
    if _master is None:
        return
    try:
        # 覆盖 64~1400px 宽度的假图片（PP-OCR 输入高固定 48px）
        batch_size = _master.cfg.Rec.get("rec_batch_num", 6)
        for w in [64, 160, 320, 640, 960, 1400]:
            dummy = [np.full((48, w, 3), 128, dtype=np.uint8) for _ in range(min(batch_size, 2))]
            from rapidocr.ch_ppocr_rec import TextRecInput
            try:
                _master.text_rec(TextRecInput(img=dummy, return_word_box=False))
            except Exception:
                pass
        logger.info(f"多宽度 warmup 完成 ({batch_size} crops × 6 widths)")
    except Exception as e:
        logger.debug(f"warmup 异常: {e}")


def _get_fallback_engine(name: str):
    """按需加载回退识别引擎（thai/arabic），已加载则直接返回"""
    global _rec_engines
    if name in _rec_engines:
        return _rec_engines[name]

    if name not in FALLBACK_REC_MODELS:
        return None
    rec_path = FALLBACK_REC_MODELS[name]
    if not os.path.exists(rec_path):
        logger.warning(f"回退模型缺失: {name} ({rec_path})")
        return None

    from rapidocr.ch_ppocr_rec import TextRecognizer
    from omegaconf import OmegaConf

    rec_cfg = _master.cfg.Rec
    new_cfg = OmegaConf.create(OmegaConf.to_container(rec_cfg))
    new_cfg.model_path = rec_path
    new_cfg.rec_keys_path = None  # 用各引擎自带默认字典
    # 回退引擎保持 batch 6：mobile 模型开销小，且大批次 padding 会给泰/阿识别
    # 引入数值抖动（实测 6_17 泰文 CER 0.434→0.444）；主引擎 batch 32 仅为
    # 解决拉丁密集菜单超时
    new_cfg.rec_batch_num = 6
    engine = TextRecognizer(new_cfg)
    _rec_engines[name] = engine
    logger.info(f"回退引擎已加载: {name}")
    return engine


def _script_ratio(text: str, lo: int, hi: int) -> float:
    """文本中属于 [lo, hi] Unicode 区间的字符占比"""
    if not text:
        return 0.0
    n = sum(1 for ch in text if lo <= ord(ch) <= hi)
    return n / len(text)


def _thai_ratio(text: str) -> float:
    return _script_ratio(text, 0x0E00, 0x0E7F)


def _arabic_ratio(text: str) -> float:
    return _script_ratio(text, 0x0600, 0x06FF)


def _detect_fallback_scripts(v6_txts: List[str], v6_scores: List[float],
                             crops: List[np.ndarray],
                             thai_crops: List[np.ndarray] = None) -> set:
    """检测是否需要加载泰语/阿拉伯语回退引擎。

    v6 字典不含泰语和阿拉伯语字符（0/18708），因此 v6 无法输出这些文字。
    不能依赖 v6 输出来检测泰语/阿语 — 必须主动探测回退引擎。

    策略：
      1. 先检查 v6 输出是否已含目标字符（罕见但保留）
      2. 如果 v6 结果可疑（高空输出率/低置信度/乱码特征块），用最可疑的
         crop 试跑泰语/阿语回退引擎（泰语引擎在黑底菜单上用原图 crop）
      3. 仲裁：两个引擎都会在对方文字的 crop 上幻觉出自己的字符，
         按"脚本字符占比 × 置信度"累计证据，赢家通吃（真实泰阿双语
         菜单极罕见），避免阿语引擎在泰文菜单上投毒
    """
    import re
    scripts = set()

    # 策略1：v6 输出中直接检测（v6 不含泰/阿字符，通常无效，但保留兼容性）
    combined = ' '.join(v6_txts)
    if re.search(r'[؀-ۿ]', combined):
        scripts.add('arabic')
    if re.search(r'[฀-๿]', combined):
        scripts.add('thai')
    if scripts:
        return scripts

    # 策略2：v6 结果可疑 → 主动探测回退引擎
    if not _should_probe_fallback(v6_txts, v6_scores):
        return scripts

    # 用最可疑的 crop 试跑回退引擎（低置信 + 乱码特征优先），
    # 而不是前几个 — 菜单开头往往是英文标题，采样会漏掉泰/阿文块
    n_sample = min(10, len(crops))
    if n_sample == 0:
        return scripts

    order = sorted(
        range(len(crops)),
        key=lambda i: (
            not _is_suspicious_gibberish(v6_txts[i] if i < len(v6_txts) else ""),
            v6_scores[i] if i < len(v6_scores) else 0.0,
        ),
    )
    sample_idx = order[:n_sample]
    from rapidocr.ch_ppocr_rec import TextRecInput

    # 策略3：双引擎试跑 + 证据仲裁，赢家通吃
    evidence: Dict[str, float] = {}
    for name in ['thai', 'arabic']:
        engine = _get_fallback_engine(name)
        if engine is None:
            continue
        try:
            pool = crops
            if name == 'thai' and thai_crops is not None:
                pool = thai_crops
            sample_crops = [pool[i] for i in sample_idx]
            result = engine(TextRecInput(img=sample_crops, return_word_box=False))
            sample_txts, sample_scores = _extract_txts_scores(result)[0]
            ratio_fn = _thai_ratio if name == 'thai' else _arabic_ratio
            evidence[name] = sum(
                ratio_fn(t) * s for t, s in zip(sample_txts, sample_scores)
            )
        except Exception as e:
            logger.debug(f"探针 {name}: {e}")

    if not evidence:
        return scripts
    winner = max(evidence, key=evidence.get)
    if evidence[winner] < 0.5:
        # 证据不足：两个引擎都没读出自己的文字 → 确认是拉丁菜单，不启用回退
        logger.debug(f"探针证据不足 {evidence}，不启用回退引擎")
        return scripts
    scripts.add(winner)
    logger.info(f"探针脚本仲裁: {evidence} → 启用 {winner}")
    return scripts


# 菜单中常见的拉丁重音字符（法/德/西/葡/意语），不算乱码特征
_COMMON_ACCENTS = set(
    "éèêëàâäùûüôöîïçñáíóúýâêôãõåäö"
    "ÉÈÊËÀÂÄÙÛÜÔÖÎÏÇÑÁÍÓÚÝÂÊÔÃÕÅÄÖ"
    "ßøØæÆœŒ"
)


# v6 字典支持的脚本（拉丁/CJK/日文/韩文）：这些字符是合法输出，不是乱码特征。
# 此前日文菜单被整块误判为乱码（'居酒屋' conf=1.00 也被标记），导致每张
# CJK 菜单都白白触发双引擎探针（仲裁虽兜底，但浪费 0.5~2s 且有投毒风险）
_V6_SUPPORTED_RANGES = (
    (0x4E00, 0x9FFF),   # CJK 统一表意文字
    (0x3400, 0x4DBF),   # CJK 扩展 A
    (0x3040, 0x30FF),   # 平假名 + 片假名
    (0x31F0, 0x31FF),   # 片假名语音扩展
    (0xFF66, 0xFF9D),   # 半角片假名
    (0xAC00, 0xD7AF),   # 谚文音节
)


def _is_suspicious_gibberish(text: str) -> bool:
    """检测 v6 对不支持脚本（泰/阿）的幻觉乱码特征

    v6 字典不含泰/阿字符，对这类文字会输出拉丁字母混杂拉丁扩展/
    希腊/数学符号的乱码（如 "Janιəu"、"5šm"、"cuçtnnidune"）。
    正常菜单文字只含 ASCII + 常见重音字符 + v6 支持的 CJK/假名/谚文。
    """
    if not text or len(text.strip()) < 2:
        return False
    alpha = 0
    weird = 0
    for ch in text:
        if ch.isalpha():
            alpha += 1
            cp = ord(ch)
            if cp > 0x7F and ch not in _COMMON_ACCENTS and not any(
                    lo <= cp <= hi for lo, hi in _V6_SUPPORTED_RANGES):
                weird += 1
    return alpha >= 2 and weird >= 1


def _should_probe_fallback(v6_txts: List[str], v6_scores: List[float]) -> bool:
    """判断 v6 结果是否可疑，需要主动探测回退引擎。

    v6 字典不含泰语/阿拉伯语字符，对这些脚本会输出拉丁近似乱码（如
    "SLUUHLLGUUS"），置信度中等（0.4-0.7）。需要从以下信号判断：

      0. 逐块检查（最强信号，不会被英文高置信块掩盖）：
         任一块是乱码特征 或 置信度 < 0.70 → 探测
      1. 高比率的非空块全为 ASCII 字符（v6 乱码输出特征）
      2. 低平均置信度（<0.55）
      3. 高空输出率（≥25%）
      4. 所有块都是空字符串
    """
    import re
    n = len(v6_txts)
    if n == 0:
        return True
    non_empty = [(t, s) for t, s in zip(v6_txts, v6_scores) if t.strip()]
    if not non_empty:
        return True  # 全部为空 → 极可能是 v6 无法处理的脚本

    # 信号0：逐块检查 — 全局均值会被英文高置信块拉高从而掩盖泰/阿乱码
    # （实测 6_4.jpg: avg_conf=0.84，但泰文行全是 v6 乱码）
    # 阈值 0.60：泰文小字 v6 乱码 conf 常达 0.6~0.8（如 'Gin 1 ooudašo' 0.76），
    # 干净的拉丁菜单极少有 <0.6 的块，避免无谓探测
    for t, s in non_empty:
        if _is_suspicious_gibberish(t):
            return True
        if s < 0.60:
            return True

    avg_conf = sum(s for _, s in non_empty) / len(non_empty)
    empty_rate = 1.0 - len(non_empty) / n

    # 信号1：ASCII 乱码比率 — v6 对非拉丁脚本输出拉丁字母乱码
    ascii_only = sum(1 for t, _ in non_empty
                     if re.match(r'^[\x00-\x7F\s]+$', t))
    ascii_ratio = ascii_only / len(non_empty) if non_empty else 0

    # 信号2 + 信号3：低置信度或空输出率高
    if avg_conf < 0.55 or empty_rate >= 0.25:
        return True

    # 信号4：如果绝大多数块是纯 ASCII 且置信度不高 → 探测
    if ascii_ratio > 0.6 and avg_conf < 0.70:
        return True

    # 信号5：混合菜单低置信度检测
    # 即使英文块把均值拉高，如果有 ≥25% 的块置信度 < 0.65，
    # 说明存在 v6 无法处理的脚本（如泰文/阿拉伯文混在英文中）
    low_conf_blocks = sum(1 for _, s in non_empty if s < 0.65)
    if low_conf_blocks >= 3 and low_conf_blocks / len(non_empty) >= 0.25:
        return True

    return False


def _deskew_crop(img: np.ndarray, bbox, rec_engine) -> tuple:
    """对倾斜文字块做透视变换校正后重新识别

    将 bbox 四个角点直接映射到水平矩形（透视变换），比简单旋转更精确
    地恢复倾斜文字的正视图。只对拉丁/CJK 文字有效（v6 引擎），阿拉伯语/泰语跳过。

    Args:
        img: 原始图像
        bbox: 检测框 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
              顺序: 0=左上, 1=右上, 2=右下, 3=左下
        rec_engine: v6 识别引擎 callable（接受 TextRecInput）

    Returns:
        (text, confidence) 或 None（校正后无改善）
    """
    if bbox is None or len(bbox) < 4:
        return None

    src_pts = np.array(bbox, dtype=np.float32)

    # 跳过近乎水平的框（节省推理）
    top_edge = src_pts[1] - src_pts[0]
    angle = np.arctan2(top_edge[1], top_edge[0]) * 180 / np.pi
    if abs(angle) < 1.5:
        return None

    # 目标矩形尺寸：取对边最大长度
    width_top = np.linalg.norm(src_pts[1] - src_pts[0])
    width_bottom = np.linalg.norm(src_pts[2] - src_pts[3])
    max_width = max(1, int(max(width_top, width_bottom)))

    height_left = np.linalg.norm(src_pts[3] - src_pts[0])
    height_right = np.linalg.norm(src_pts[2] - src_pts[1])
    max_height = max(1, int(max(height_left, height_right)))

    dst_pts = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    deskewed = cv2.warpPerspective(img, M, (max_width, max_height),
                                    borderMode=cv2.BORDER_REPLICATE)

    # 重新识别
    from rapidocr.ch_ppocr_rec import TextRecInput

    try:
        rec_input = TextRecInput(img=[deskewed], return_word_box=False)
        result = rec_engine(rec_input)
        txts, scores = _extract_txts_scores(result)[0]
        new_text = txts[0].strip() if txts else ""
        new_conf = float(scores[0]) if scores else 0.0
        if new_text:
            return (new_text, new_conf)
    except Exception:
        pass

    return None


def _calc_box_angle(bbox) -> float:
    """计算检测框上边的倾斜角度（度），正值=顺时针，负值=逆时针

    水印文字通常对角放置，倾斜角远大于正常文本（~0°）。
    返回绝对值方便阈值比较。
    """
    if bbox is None or len(bbox) < 2:
        return 0.0
    pts = np.array(bbox)
    top_edge = pts[1] - pts[0]
    angle = np.arctan2(top_edge[1], top_edge[0]) * 180 / np.pi
    return abs(angle)


def run_ocr(image_path: str) -> List[Dict]:
    """PP-OCRv6 优先 OCR

    策略（v8.3 — 2026-07-17）：
      0. 主通道无全局预处理（v8 的反色/CLAHE/双边滤波致全线退化 52<54.28）；
         水印过滤用 v7.3 验证过的固定 5° 阈值
      1. v6 检测 + v6 识别（主引擎，覆盖拉丁/CJK/日文，rec batch 32 防大菜单超时）
      2. 主动探测泰语/阿语回退引擎：
         - v6 字典不含泰/阿字符（0/18708），不能依赖 v6 输出来检测
         - 逐块检查乱码特征（拉丁混杂希腊/符号）或低置信块，任一存在即探测
         - 用最可疑的 10 个 crop 试跑双引擎，按"脚本字符占比×置信度"仲裁赢家通吃
      3. 逐块决策：回退输出含泰/阿字符且 conf≥0.5 → 采用；拉丁/数字块保留 v6
      4. 弱结果增强重试：主通道识别不出任何字母（零块或纯数字/标点）时，
         才用增强链（黑底反色/CLAHE/双边滤波/小图放大）+ 自适应水印阈值
         再跑一趟，且仅在恢复出更多字母内容时采用——只救 v7 盲区图
         （黑底/倾斜拍照菜单），不影响正常图
    """
    global _initialized
    if not _initialized:
        _init_engines()
    if _master is None:
        return []

    img = cv2.imread(image_path)
    if img is None:
        return []

    # 主通道：原图直接 OCR
    # v1.7 降级链：主通道 OOM/异常（引擎自愈后仍败）→ 降 2048 长边兜底一趟
    # → 仍败返回空结果（pipeline 复制原图，单图 0 分但服务不崩、后续图不受累）
    try:
        blocks = _ocr_pass(img, scale_x=1.0, scale_y=1.0, start=time.time())
    except Exception as e:
        logger.error(f"主通道 OCR 异常（{str(e)[:200]}），降 2048 兜底重试")
        try:
            h, w = img.shape[:2]
            f = min(1.0, 2048.0 / max(h, w))
            img_s = (cv2.resize(img, None, fx=f, fy=f,
                                interpolation=cv2.INTER_AREA) if f < 1.0 else img)
            blocks = _ocr_pass(img_s, scale_x=1.0 / f, scale_y=1.0 / f,
                               start=time.time())
        except Exception as e2:
            logger.error(f"2048 兜底仍失败: {str(e2)[:200]}，返回空结果保服务")
            blocks = []

    # v1.5 自适应放大重试：小字图（屏幕菜单/密集折页/远景拍照菜单）在原生
    # 分辨率下 det 大量漏检（badcase 1_22: 30→101 块，3_6: 28→202 块，实测
    # 2x+clamp2560 与 3x 无钳制效果持平）。显存账：Hy-MT2 只占 7G 池，ORT
    # 有充足余量跑 2560 det。仅在判定为小字/漏检图时触发，且放大结果必须
    # 字母内容提升 ≥20% 才采用 —— 不影响正常菜单的行为与耗时。
    long_side = max(img.shape[0], img.shape[1])
    if (640 <= long_side < 2560 and not _upscale_retry_disabled
            and _needs_upscale_retry(blocks, long_side)):
        factor = min(2560.0 / long_side, 2.5)
        if factor > 1.15:
            img2 = cv2.resize(img, None, fx=factor, fy=factor,
                              interpolation=cv2.INTER_CUBIC)
            logger.info(f"OCR 小字/漏检图自适应放大 {factor:.2f}x 重试（{len(blocks)}块）")
            try:
                blocks2 = _ocr_pass(img2, scale_x=1.0 / factor, scale_y=1.0 / factor,
                                    start=time.time(), adaptive_wm=True)
                if _content_score(blocks2) > _content_score(blocks) * 1.2:
                    logger.info(f"放大重试恢复内容: {len(blocks)}→{len(blocks2)}块")
                    blocks = blocks2
            except Exception as e:
                # v1.7: 重试趟失败降级保留主通道结果，不炸整图
                logger.warning(f"放大重试趟失败（{str(e)[:160]}），保留主通道结果")

    # 弱结果增强重试：仅当主通道"没内容"时触发，且增强结果必须更丰富才采用。
    # 重试同时放宽水印阈值（倾斜拍照菜单所有框 5°~20°，固定 5° 会误杀全部
    # 文字——pt_01 58框 p50=11.8° 被杀 57 个；正常图 p50≈0 时自适应≈30°
    # 与固定 5° 行为一致，故只在重试趟启用，不影响主通道）
    if _is_weak_result(blocks):
        img2, sx, sy = _enhance_weak_image(img)
        logger.info(f"OCR 弱结果（{len(blocks)}块/{_content_score(blocks)}字母），启用增强重试")
        try:
            blocks2 = _ocr_pass(img2, scale_x=sx, scale_y=sy, start=time.time(),
                                adaptive_wm=True)
            if _content_score(blocks2) > _content_score(blocks):
                logger.info(f"增强重试恢复内容: {len(blocks)}→{len(blocks2)}块")
                blocks = blocks2
        except Exception as e:
            # v1.7: 重试趟失败降级保留主通道结果，不炸整图
            logger.warning(f"增强重试趟失败（{str(e)[:160]}），保留主通道结果")

    return blocks


# 各语言字母（拉丁含重音/CJK/假名/谚文/泰文/阿文），数字与标点不算"内容"
_LETTER_RE = re.compile(r'[A-Za-zÀ-ɏ一-鿿぀-ヿ가-힯฀-๿؀-ۿ]')


def _is_weak_result(blocks: List[Dict]) -> bool:
    """主通道结果是否"没内容"：没有任何含字母的块（纯数字/标点/零块）"""
    return not any(_LETTER_RE.search(b['text']) for b in blocks)


def _content_score(blocks: List[Dict]) -> int:
    """内容丰富度：全部块的字母总数（用于增强重试是否采用的判定）"""
    return sum(len(_LETTER_RE.findall(b['text'])) for b in blocks)


def _needs_upscale_retry(blocks: List[Dict], long_side: int) -> bool:
    """是否小字/漏检图，需要放大重试（v1.5）

    两个触发信号（任一）：
      1. 含字母块的 bbox 中位高度 < 24px —— 字太小，rec 读不准、det 也漏
         （1_22 场景照菜单屏文字 ~10-15px；正常纸菜单照片文字 ≥25px）
      2. 含字母块 < 40 个且图长边 ≥1000 —— 大图检出太少，典型漏检
         （3_6 密集折页 91 主体只检出 28 块）
    正常稀疏菜单（菜品少、字大）可能误触发，但采用条件（内容提升 ≥20%）
    会兜底，代价只是多跑一趟 det（~1s）。
    """
    letter_blocks = [b for b in blocks if _LETTER_RE.search(b['text'])]
    heights = []
    for b in letter_blocks:
        pts = np.array(b['bbox'])
        h = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
        heights.append(h)
    if heights and float(np.median(heights)) < 24.0:
        return True
    if len(letter_blocks) < 40 and long_side >= 1000:
        return True
    return False


def _enhance_weak_image(img: np.ndarray):
    """弱结果图的增强链：黑底反色+CLAHE（暗图）或 CLAHE（其他），小图 2x 放大。

    返回 (增强图, scale_x, scale_y)；scale 用于把检测框映射回原图坐标。
    仅用于主通道识别失败的盲区图（v8 的教训：不能对正常图全局应用）。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    if (gray < 60).mean() >= 0.6 and gray.mean() < 90:
        # 黑底白字：反色成白底黑字再增强
        out = clahe.apply(cv2.bitwise_not(gray))
    else:
        out = clahe.apply(gray)
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # 双边滤波（保边去噪）：v8 实测对拍摄噪声/摩尔纹的盲区图是恢复关键
    # （pt_01 1100px 亮图，CLAHE 单独只恢复 1 字母，+双边滤波后恢复整页 54 块）
    out = cv2.bilateralFilter(out, d=5, sigmaColor=30, sigmaSpace=30)

    if min(h, w) < 800:
        out = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]], dtype=np.float32)
        out = cv2.filter2D(out, -1, kernel)

    eh, ew = out.shape[:2]
    return out, w / ew, h / eh


def _adaptive_watermark_threshold(det_boxes) -> float:
    """按检测框角度分布自适应水印阈值（仅增强重试趟使用）

    倾斜拍照菜单（p50 5°~20°）所有框都有角度，固定 5° 会误杀全部文字；
    正面菜单 p50≈0 时阈值≈30°，与固定阈值行为一致（都只杀极端角度碎片）。
    """
    if det_boxes is None or len(det_boxes) == 0:
        return 30.0
    angles = np.array([_calc_box_angle(b) for b in det_boxes])
    p50 = np.median(angles)
    if p50 < 5.0:
        return 30.0  # 正面菜单：只过滤极端角度
    p75 = np.percentile(angles, 75)
    if p50 < 15.0:
        return max(30.0, p75 + 15.0)  # 轻度倾斜：主体角度之上放宽
    p90 = np.percentile(angles, 90)
    return max(35.0, p90 + 15.0)  # 中度倾斜：只杀离群碎片


def _bucket_crops_by_width(crops):
    """按宽高比将 crop 分组，同组 crop 宽度相近以减少 batch 内 padding 浪费。

    DBNet 检测框宽度差异巨大（单字母 ~16px vs 长菜名 ~800px），混在一起送入 rec
    模型时，每个 batch 内所有 crop 会 pad 到该 batch 最宽的尺寸，超宽行拖累大量
    正常行做无效计算。分桶后同类宽度各自成 batch，padding 浪费仅限桶内。
    """
    buckets = {"regular": [], "wide": [], "ultrawide": []}
    for i, crop in enumerate(crops):
        h, w = crop.shape[:2]
        ratio = w / max(1.0, float(h))
        if OCR_REC_WIDE_RATIO <= 0:  # 关闭分桶
            buckets["regular"].append((i, crop))
        elif ratio <= OCR_REC_WIDE_RATIO:
            buckets["regular"].append((i, crop))
        elif ratio <= OCR_REC_ULTRAWIDE_RATIO:
            buckets["wide"].append((i, crop))
        else:
            buckets["ultrawide"].append((i, crop))
    return buckets


def _is_price_block(block):
    """块是否看起来像价格（短文本 + 含数字/货币符号 + 不含实质字母内容）。

    用于去重叠判断，比 should_skip_translation 更窄：只检出价格/数字块，
    不包含纯标点/单字母/噪声等 skip 类别。
    """
    text = block.get("text", "").strip()
    if not text or len(text) > 12:
        return False
    has_digit = any(ch.isdigit() for ch in text)
    has_currency = any(ch in text for ch in "$€£¥円.")
    if not (has_digit or has_currency):
        return False
    # 有字母但字母占比不高 → 很可能是 "13 EGP" / "40 baht" 这类价格
    letters = sum(1 for ch in text if ch.isalpha())
    return letters == 0 or letters / max(1, len(text)) <= 0.5


def _deoverlap_blocks(blocks):
    """消除相邻 block 的重叠区域，防止渲染时翻译文字与保留原文互相覆盖。

    两类修正：
    1. 价格-文本水平重叠：同一行内，价格框与文本框水平重叠 → 文本框裁到价格框边缘
    2. 同列垂直重叠：上下两框在垂直方向重叠 → 取中线切开，各保留一半
    """
    if not os.environ.get("OCR_DEOVERLAP", "1").strip().lower() in ("1", "true", "yes", "on"):
        return blocks
    if len(blocks) <= 1:
        return blocks

    n = len(blocks)

    # 提取 axis-aligned bbox（min/max），保留原始 4 点框用于最终写回
    def _to_rect(b):
        pts = np.array(b["bbox"])
        return [float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max())]

    rects = [_to_rect(b) for b in blocks]
    price_flags = [_is_price_block(b) for b in blocks]

    # ---- 第一类：价格-文本水平重叠 ----
    for i in range(n):
        for j in range(i + 1, n):
            if price_flags[i] == price_flags[j]:
                continue  # 同为价格或同为文本 → 不做水平裁切
            p_idx, t_idx = (i, j) if price_flags[i] else (j, i)
            pr, tr = rects[p_idx], rects[t_idx]
            # 垂直重叠需足够（同一行）
            v_overlap = min(pr[3], tr[3]) - max(pr[1], tr[1])
            min_h = min(pr[3] - pr[1], tr[3] - tr[1])
            if v_overlap <= 0.2 * max(1.0, min_h):
                continue
            p_center = (pr[0] + pr[2]) / 2.0
            t_center = (tr[0] + tr[2]) / 2.0
            # 价格在文本右侧 → 裁文本框右边界
            if p_center > t_center and tr[0] + 2 < pr[0] < tr[2]:
                tr[2] = pr[0]
            # 价格在文本左侧 → 裁文本框左边界
            elif p_center < t_center and tr[0] < pr[2] < tr[2] - 2:
                tr[0] = pr[2]

    # ---- 第二类：同列垂直重叠 ----
    for _ in range(2):  # 两轮迭代处理连锁（A 切完影响 B, B 再影响 C）
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                A, B = rects[i], rects[j]
                if A[1] >= B[1]:  # 只处理 A 严格在 B 上方
                    continue
                # 水平重叠足够 → 同一列
                x_ov = min(A[2], B[2]) - max(A[0], B[0])
                if x_ov <= 0.2 * min(A[2] - A[0], B[2] - B[0]):
                    continue
                # 垂直重叠
                if A[3] > B[1]:
                    mid = (A[3] + B[1]) / 2.0
                    if A[1] + 2 < mid < B[3] - 2:  # 切开后每框至少剩 2px
                        A[3] = mid
                        B[1] = mid

    # 写回 axis-aligned 4 点格式
    for b, (x1, y1, x2, y2) in zip(blocks, rects):
        b["bbox"] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    return blocks


def _pad_det_input(img: np.ndarray) -> np.ndarray:
    """det 输入尺寸收敛（v1.7）：长边 >2048 的图 pad 成固定 2560×2560。

    右下黑边 pad 零坐标偏移，det 返回的框直接是原图坐标（>2560 的图由
    rapidocr 内部 max=2560 缩放后映射回 pad 图坐标，与原图同样只差零偏移）。
    ≤2048 的图原样返回，走 v1.4 验证过的原生尺寸路径。
    """
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= DET_NATIVE_MAX:
        return img
    L = max(DET_FIXED_SIZE, long_side)
    return cv2.copyMakeBorder(img, 0, L - h, 0, L - w,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _is_ort_oom(exc: Exception) -> bool:
    """是否 ORT arena/显存耗尽类异常（可自愈），区别于代码 bug"""
    s = str(exc)
    return ("Available memory" in s or "out of memory" in s.lower()
            or "RUNTIME_EXCEPTION" in s)


def _rebuild_engines():
    """ORT 引擎重建（v1.7 arena 自愈）：session 销毁即 cudaFree arena，
    重建后 arena 清零回 warmup 稳态。本地 ONNX 重载仅几秒。
    v1.9 熔断：累计重建 ≥5 次说明处于异常节点，永久关闭 2560 放大重试
    （_upscale_retry_disabled），避免反复重建顶显存。"""
    global _initialized, _master, _rec_engines, _rebuilding
    global _rebuild_count, _upscale_retry_disabled
    _rebuild_count += 1
    if _rebuild_count >= 5 and not _upscale_retry_disabled:
        _upscale_retry_disabled = True
        logger.error(f"OCR 引擎重建已达 {_rebuild_count} 次，熔断："
                     "后续禁用 2560 放大重试（只走 ≤2048 路径）")
    logger.warning("ORT arena OOM，重建 OCR 引擎自愈（arena 清零）...")
    _master = None
    _rec_engines = {}
    _initialized = False
    import gc
    gc.collect()
    _rebuilding = True   # 重建期间 warmup 的 OOM 不再触发二次重建（防递归活锁）
    try:
        _init_engines()
    finally:
        _rebuilding = False


_rebuilding = False
_rebuild_count = 0               # v1.9 熔断计数
_upscale_retry_disabled = False  # 熔断后禁用 2560 放大重试


def _text_det_guarded(img: np.ndarray):
    """det 自愈包装（v1.7）：arena OOM → 重建引擎重试一次；
    再败则抛给上层降级链（主通道 2048 兜底 / 重试趟放弃）。"""
    try:
        return _master.text_det(img)
    except Exception as e:
        if not _is_ort_oom(e) or _rebuilding:
            raise
        logger.warning(f"det OOM 触发自愈: {str(e)[:160]}")
        _rebuild_engines()
        return _master.text_det(img)


def _ocr_pass(img: np.ndarray, scale_x: float, scale_y: float, start: float,
              adaptive_wm: bool = False) -> List[Dict]:
    """单趟 OCR：det → cls → v6 rec → 泰/阿回退决策 → 过滤 → deskew

    scale_x/scale_y：检测图→原图的坐标映射（主通道原图为 1.0；增强重试可能放大）。
    adaptive_wm：True 时水印阈值按角度分布自适应（仅弱结果增强重试用）。
    """
    # 1. 检测（v6 det，ImageNet 归一化）
    # v1.7: 输入先经 _pad_det_input 收敛尺寸（>2048 → 固定 2560×2560），
    # det 调用经 _text_det_guarded 自愈（arena OOM → 重建引擎重试一次）
    t1 = time.time()
    det_output = _text_det_guarded(_pad_det_input(img))
    det_boxes = det_output.boxes if det_output.boxes is not None else []
    det_ms = int((time.time() - t1) * 1000)

    if len(det_boxes) == 0:
        return []

    crops = _crop_img_list(img, det_boxes)

    # v8.2 起泰语引擎用主 crop 池（无预处理，crop 即原图）。
    # 历史经验备查：黑底菜单上反色+CLAHE+锐化会破坏泰文细笔画，若未来
    # 恢复黑底预处理，泰语引擎须改用原图 crop + 2x INTER_CUBIC 放大，
    # 实测泰文 CER 0.68→0.42。
    thai_orig_crops = None

    # 方向分类（沿用 v5 cls 模型）
    t1 = time.time()
    if _master.use_cls:
        try:
            _master.text_cls(crops)
        except Exception:
            pass
    cls_ms = int((time.time() - t1) * 1000)

    # 2. v6 识别（主引擎，覆盖拉丁/CJK/日文）
    from rapidocr.ch_ppocr_rec import TextRecInput

    # 竖排文字处理：cls 只纠 0/180°，竖排（h>w）原方向喂 rec 会输出乱码
    # （ja_badcase_01 竖列全灭："201"/"AT"）。A/B 实测：竖长 crop 旋转 90°
    # 后 v6 识别即正常（8 个竖列修复 7 个；与 PP-OCRv5_server_rec 对比
    # v6 不落下风，无需换模型）。日语竖排是 CCW 方向，CW 兜底（西文竖排），
    # 按 conf 择优。
    vertical_idx = [i for i, c in enumerate(crops)
                    if c.shape[0] > 1.5 * c.shape[1]]
    vertical_cw = None
    if vertical_idx:
        vertical_cw = [cv2.rotate(crops[i], cv2.ROTATE_90_CLOCKWISE)
                       for i in vertical_idx]
        for i in vertical_idx:
            crops[i] = cv2.rotate(crops[i], cv2.ROTATE_90_COUNTERCLOCKWISE)
    vertical_idx_set = set(vertical_idx)  # 用于 block 传递竖排标记到 render

    t1 = time.time()
    n_boxes = len(det_boxes)

    # 按宽度分桶识别：超宽 crop 单独成桶，避免拖累同 batch 正常 crop 的 padding 量
    v6_txts = [""] * n_boxes
    v6_scores = [0.0] * n_boxes
    buckets = _bucket_crops_by_width(crops)
    for bucket_name in ("regular", "wide", "ultrawide"):
        bucket_items = buckets.get(bucket_name, [])
        if not bucket_items:
            continue
        indices = [idx for idx, _ in bucket_items]
        imgs = [c for _, c in bucket_items]
        try:
            bucket_result = _master.text_rec(
                TextRecInput(img=imgs, return_word_box=False))
            txts, scores = _extract_txts_scores(bucket_result)[0]
            for j, idx in enumerate(indices):
                if j < len(txts):
                    v6_txts[idx] = txts[j] or ""
                    v6_scores[idx] = float(scores[j]) if j < len(scores) else 0.0
        except Exception as e:
            logger.warning(f"v6 rec {bucket_name} 桶失败: {e}")
            for idx in indices:
                v6_txts[idx] = ""
                v6_scores[idx] = 0.0

    # 竖排 CW 方向择优（日语竖排 CCW 为正，西文竖排多为 CW）
    if vertical_idx:
        try:
            cw_result = _master.text_rec(
                TextRecInput(img=vertical_cw, return_word_box=False))
            cw_txts, cw_scores = _extract_txts_scores(cw_result)[0]
            for j, i in enumerate(vertical_idx):
                if (j < len(cw_scores) and i < len(v6_scores)
                        and cw_scores[j] > v6_scores[i]):
                    v6_txts[i], v6_scores[i] = cw_txts[j], cw_scores[j]
        except Exception as e:
            logger.debug(f"竖排 CW 兜底失败: {e}")
    rec_ms = int((time.time() - t1) * 1000)

    # 3. 脚本检测 → 按需加载回退引擎（主动探测，不依赖 v6 输出）
    scripts = _detect_fallback_scripts(v6_txts, v6_scores, crops, thai_orig_crops)
    fallback_used = []

    if scripts:
        logger.info(f"OCR 检测到特殊脚本: {scripts}，加载回退引擎...")
        from concurrent.futures import ThreadPoolExecutor, as_completed

        fallback_results = {}  # name → (txts, scores)

        def _run_fallback(name):
            engine = _get_fallback_engine(name)
            if engine is None:
                return name, ([], [])
            try:
                # 泰语引擎在黑底菜单上用原图 crop（预处理会破坏泰文笔画）
                pool = crops
                if name == 'thai' and thai_orig_crops is not None:
                    pool = thai_orig_crops
                result = engine(TextRecInput(img=pool, return_word_box=False))
                res = _extract_txts_scores(result)
                return name, (res[0][0], res[0][1])
            except Exception as e:
                logger.debug(f"回退引擎 {name}: {e}")
                return name, ([], [])

        # 并行运行需要的回退引擎
        with ThreadPoolExecutor(max_workers=len(scripts)) as executor:
            futures = {executor.submit(_run_fallback, s): s for s in scripts}
            for future in as_completed(futures):
                name, (txts, scores) = future.result()
                fallback_results[name] = (txts, scores)
                fallback_used.append(name)

        # 4. 逐块决策：按文字脚本归属选择（不是跨引擎比分 — 分数不可比）
        # v6 字典不含泰/阿字符，回退引擎输出含目标脚本字符时无条件采用
        final_txts = []
        final_scores = []
        for i in range(n_boxes):
            v6_text = v6_txts[i] if i < len(v6_txts) else ""
            v6_score = v6_scores[i] if i < len(v6_scores) else 0.0
            best_text = v6_text
            best_score = v6_score

            for fb_name in scripts:
                if fb_name not in fallback_results:
                    continue
                fb_txts, fb_scores = fallback_results[fb_name]
                fb_text = fb_txts[i] if i < len(fb_txts) else ""
                fb_score = fb_scores[i] if i < len(fb_scores) else 0.0

                # 用回退引擎输出检测脚本字符（不是 v6 输出）
                # v6 字典没有泰/阿字符，_is_arabic(v6_text) 永远为 False
                if fb_name == 'arabic' and not _is_arabic(fb_text):
                    continue
                if fb_name == 'thai' and not _is_thai(fb_text):
                    continue
                if _use_fallback(fb_text, fb_score):
                    best_text = fb_text
                    best_score = fb_score

            final_txts.append(best_text)
            final_scores.append(best_score)
    else:
        # 无特殊脚本 → 直接使用 v6 结果
        final_txts = v6_txts
        final_scores = v6_scores

    # 水印阈值：主通道固定 5°（v7.3 验证）；增强重试趟自适应（救倾斜拍照菜单）
    wm_threshold = (_adaptive_watermark_threshold(det_boxes)
                    if adaptive_wm else WATERMARK_ANGLE_THRESHOLD)

    # 5. 构建结果（含后处理清洗 + 置信度过滤）
    blocks = []
    for i in range(n_boxes):
        text = final_txts[i]
        conf = float(final_scores[i])

        if not text.strip():
            continue

        text = text.strip()
        text = _fix_merged_words(text)

        # 过滤低置信度噪声块
        if _is_likely_noise(text, conf):
            continue

        # 过滤水印碎片：检测框倾斜角过大的块（水印对角放置，裸片段倾斜明显）
        # 主通道固定 5°（v7.3 的 54.28 分验证值）；增强重试趟用自适应阈值
        box_angle = _calc_box_angle(det_boxes[i])
        if box_angle >= wm_threshold:
            logger.debug(f"水印过滤: angle={box_angle:.1f}° text={text!r}")
            continue

        # 阿拉伯文 RTL 重排：OCR 输出为 LTR 顺序，需要反转
        if _is_arabic(text):
            # v1.5 阿语数字审计：阿语 mobile rec 对括号内数字系统性误读
            # （badcase 5_8: (20 سعرة)→٥٢、(170)→٥١、(290)→٩٢）。
            # v6 数字准确但需 2x 分辨率（1x 下 v6 也会读错），故可疑块
            # 用 2x 放大的 crop 重跑 v6 rec 取数字（只花可疑块的成本）
            v6_line = v6_txts[i] if i < len(v6_txts) else ""
            if _arabic_digit_suspicion(text, v6_line) and i < len(crops):
                better = _v6_read_on_upscaled_crop(crops[i])
                if better:
                    v6_line = better
            text = _audit_arabic_digits(text, v6_line)
            text = _reorder_arabic(text)

        box = np.array(det_boxes[i], dtype=np.float64).copy()
        # 坐标映射回原图尺寸（预处理可能放大图像）
        box[:, 0] *= scale_x
        box[:, 1] *= scale_y
        blocks.append({
            "text": text,
            "bbox": [[float(p[0]), float(p[1])] for p in box],
            "confidence": conf,
            "_di": i,  # det_boxes 索引（deskew 用本趟图像坐标，勿用映射后 bbox）
            "vertical": (i in vertical_idx_set),  # 竖排文字标记（render 用）
            })

    # 5.5 去重叠：消除价格-文本水平重叠和同列垂直重叠，防止渲染互相覆盖
    if blocks:
        blocks = _deoverlap_blocks(blocks)

    # 6. 低置信度块倾斜校正重识别（不影响高置信度块）
    # 尝试次数设上限：病态图（上千低置信块）逐个单发 rec 可达分钟级，
    # 单 worker 串行队列会因此堵死后续所有任务
    deskew_count = 0
    deskew_attempts = 0
    DESKEW_MAX_ATTEMPTS = 40
    for i, block in enumerate(blocks):
        if block["confidence"] >= 0.75:
            continue
        # 跳过阿拉伯语/泰语（回退引擎处理，v6 无法识别）
        if _is_arabic(block["text"]) or _is_thai(block["text"]):
            continue
        if deskew_attempts >= DESKEW_MAX_ATTEMPTS:
            logger.info(f"deskew 达尝试上限({DESKEW_MAX_ATTEMPTS})，跳过剩余低置信块")
            break
        deskew_attempts += 1

        # 用本趟检测坐标（未映射）在 img 上裁剪；映射后的 bbox 是原图坐标，
        # 在放大趟（增强/自适应放大）里会裁到错误区域（v1.5 修复的潜伏 bug）
        bbox = np.array(det_boxes[block["_di"]])
        try:
            result = _deskew_crop(img, bbox, _master.text_rec)
        except Exception as e:
            # v1.7: rec OOM/异常不再炸整趟，跳过该块保留原文
            logger.debug(f"deskew 块#{i} 异常跳过: {str(e)[:120]}")
            continue
        if result is None:
            continue

        new_text, new_conf = result
        if new_conf > block["confidence"]:
            logger.debug(
                f"deskew #{i}: conf {block['confidence']:.2f}→{new_conf:.2f} "
                f"| {block['text'][:30]} → {new_text[:30]}"
            )
            block["text"] = new_text
            block["confidence"] = new_conf
            deskew_count += 1

    if deskew_count:
        logger.info(f"OCR deskew: {deskew_count} 块校正后置信度提升")

    for b in blocks:
        b.pop("_di", None)

    total_ms = int((time.time() - start) * 1000)
    engine_info = f" +{','.join(fallback_used)}" if fallback_used else ""
    n_filtered = n_boxes - len(blocks)
    filter_info = f" filtered={n_filtered}" if n_filtered > 0 else ""
    logger.info(f"OCR: {total_ms}ms det={det_ms}ms cls={cls_ms}ms rec={rec_ms}ms → {len(blocks)}块{engine_info}{filter_info}")
    return blocks


def _use_fallback(fb_text: str, fb_score: float) -> bool:
    """回退引擎输出已确认含目标脚本字符（泰/阿）时，是否采用回退结果。

    v6 物理上不可能输出泰/阿字符，所以含目标脚本的回退结果几乎总是更优；
    但回退引擎在花体英文标题/装饰图案上也会幻觉出泰/阿字符（实测法文菜单
    被插入阿拉伯乱码块），故要求 fb conf >= 0.5 才采用。
    """
    return bool(fb_text.strip()) and fb_score >= 0.50


def _is_arabic(text: str) -> bool:
    """检测文本是否主要含阿拉伯文字符"""
    import re
    if not text:
        return False
    arabic_chars = len(re.findall(r'[؀-ۿ]', text))
    return arabic_chars > len(text) * 0.3  # 超过30%字符是阿拉伯文


def _is_thai(text: str) -> bool:
    """检测文本是否主要含泰文字符"""
    import re
    if not text:
        return False
    thai_chars = len(re.findall(r'[฀-๿]', text))
    return thai_chars > len(text) * 0.3  # 超过30%字符是泰文


_AR_DIGIT_TRANS = str.maketrans(
    '٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹',
    '01234567890123456789')


def _arabic_digit_suspicion(ar_text: str, v6_text: str) -> bool:
    """阿语块数字是否可疑，需要 crop 级放大复审（v1.5）

    可疑形态：阿语结果数字与 v6 不一致（如 ٥7→57 vs v6 的 70）；
    或含 سعر（卡路里标注）——热量行必有数字，一律复审
    （覆盖 "1عرة" 这类数字和 س 都被吞的极端情况）。
    """
    t = ar_text.translate(_AR_DIGIT_TRANS)
    ar_digits = re.findall(r'\d+', t)
    v6_digits = re.findall(r'\d+', v6_text or '')
    if ar_digits and ar_digits != v6_digits:
        return True
    if 'سعر' in t or 'عر' in t:
        return True
    return False


def _v6_read_on_upscaled_crop(crop: np.ndarray) -> str:
    """2x 放大 crop 重跑 v6 rec，取数字可靠的第二意见（v1.5 阿语数字审计用）"""
    try:
        up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        from rapidocr.ch_ppocr_rec import TextRecInput
        result = _master.text_rec(TextRecInput(img=[up], return_word_box=False))
        txts, _ = _extract_txts_scores(result)[0]
        return txts[0] if txts else ""
    except Exception as e:
        logger.debug(f"crop 放大复审失败: {e}")
        return ""


def _audit_arabic_digits(ar_text: str, v6_text: str) -> str:
    """阿语数字审计（v1.5，badcase 5_8）

    阿语 mobile rec 对行内数字（尤其括号内卡路里标注）系统性误读：
    (20 سعرة حرارية)→٥٢、(170)→٥١、(290)→٩٢、(340)→٥，且混用阿拉伯-
    印度数字。而 v6 引擎对同一 crop 的西文数字读取准确（实测 10/10）。
    翻译模型对数字是忠实的，垃圾输入才会产生垃圾译文。

    策略（可疑块已用 2x crop 重跑 v6，数字可靠）：
      1. 阿拉伯-印度数字（U+0660/U+06F0 两段）统一转西文
      2. 阿语结果与 v6 结果的数字段数量一致但值不同 → 位置替换为 v6 值
      3. 阿语结果完全缺数字、v6 有数字且文本含 سعر（卡路里标注）
         → 在 سعر 前补插数字（原文形态 "(NN سعرة حرارية)"）
      其余形态不动（无法可靠对齐时宁缺毋滥）
    """
    text = ar_text.translate(_AR_DIGIT_TRANS)
    v6_digits = re.findall(r'\d+', v6_text or '')
    # v6 常把括号 '(' 读成 '8'（"(170)"→8170），>3 位的段剥掉前导 8
    v6_digits = [d[1:] if len(d) > 3 and d.startswith('8') else d
                 for d in v6_digits]
    ar_digits = re.findall(r'\d+', text)
    if not v6_digits:
        return text
    if ar_digits and len(ar_digits) == len(v6_digits) and ar_digits != v6_digits:
        it = iter(v6_digits)
        text = re.sub(r'\d+', lambda m: next(it), text)
        logger.info(f"阿语数字审计: {ar_digits}→{v6_digits} | {text[:40]}")
    elif not ar_digits and 'سعر' in text:
        # 卡路里标注行缺数字：v6 可能读出多段（如 "8o190"→['8','190']），
        # 真实热量值 1~3 位，取 ≤3 位的最长段
        cands = [d for d in v6_digits if len(d) <= 3]
        if cands:
            best = max(cands, key=len)
            text = re.sub(r'سعر', best + ' سعر', text, count=1)
            logger.info(f"阿语数字补插: +{best} | {text[:40]}")
    return text


def _is_likely_noise(text: str, conf: float) -> bool:
    """判断 OCR 结果是否为噪声（误检的装饰元素/背景纹理）

    过滤规则：
      1. 纯标点/符号/引号（无实际文字）→ 直接滤除
      2. 单字符且置信度 < 0.7
      3. 纯 CJK 单字符且置信度 < 0.5
      4. 仅数字/符号 ≤2 字符 + 置信度 < 0.6
    """
    import re
    text = text.strip()
    if not text:
        return True

    # 规则 0: 纯标点/符号/引号碎片 — 无论置信度多少都是噪声
    if re.match(r'^[^\w一-鿿぀-ゟ゠-ヿ가-힯]+$', text):
        return True

    # 规则 1: 单字符低置信度
    if len(text) == 1 and conf < 0.7:
        return True

    # 规则 2: 纯 CJK 字符（非拉丁菜单文字）且低置信度
    if re.match(r'^[一-鿿぀-ゟ゠-ヿ]+$', text):
        if conf < 0.5:
            return True

    # 规则 3: 仅数字/符号的短文本
    if len(text) <= 2 and re.match(r'^[\d\s\W]+$', text) and conf < 0.6:
        return True

    return False


def _reorder_arabic(text: str) -> str:
    """阿拉伯文 RTL 重排：先反转字符，再反转词序

    PP-OCRv5 Arabic 模型输出 LTR 字符序 + LTR 词序。
    例如 "ينانبل لوف"（OCR 从左到右读到的字符序列）:
      第1步 反转每词字符: "ينانبل" → "لبناني", "لوف" → "فول"
               得到 "لبناني فول"
      第2步 反转词序: "لبناني فول" → "فول لبناني"  ✓

    数字/拉丁片段保持 LTR 不反转。
    """
    import re

    # 第1步：反转每词内的字符顺序
    # 拆分空格分隔的词
    words = re.split(r'(\s+)', text)
    char_reversed = []
    for w in words:
        if w.strip() and _is_arabic(w):
            char_reversed.append(w[::-1])  # 反转字符
        else:
            char_reversed.append(w)  # 空格/数字等保持不变
    text = ''.join(char_reversed)

    # 第2步：反转词序（仅当所有词都是阿拉伯文时）
    tokens = re.split(r'(\s+)', text)
    content_words = [t for t in tokens if t.strip()]
    all_arabic = all(_is_arabic(t) for t in content_words)
    if all_arabic and len(content_words) > 1:
        # 反转词序
        reversed_words = list(reversed(content_words))
        result = []
        ri = 0
        for t in tokens:
            if t.strip():
                result.append(reversed_words[ri])
                ri += 1
            else:
                result.append(t)
        return ''.join(result)

    return text


# 菜单常用词汇表（用于修复 OCR 宽字距拆分和验证合并正确性）
_MENU_VOCAB = None


def _get_menu_vocab() -> set:
    """懒加载菜单词汇表（来自 glossary + 常见词）"""
    global _MENU_VOCAB
    if _MENU_VOCAB is not None:
        return _MENU_VOCAB

    import json
    _MENU_VOCAB = set()
    # 常见菜单词汇（法/英/意/西）
    common = [
        # English
        "lobster", "bisque", "chocolate", "brownie", "oysters", "olives",
        "mushroom", "mushrooms", "chicken", "carrot", "potato", "cheese",
        "cheeses", "artisan", "artisanal", "vanilla", "brioche", "lemon",
        "orange", "onion", "bacon", "tomato", "cauliflower", "seaweed",
        "pumpkin", "cannelloni", "parmesan", "balsamic", "pecan", "praline",
        "caramel", "whiskey", "sorbet", "trout", "chardonnay", "pinot",
        "seafood", "chive", "asparagus", "sugared", "farfalle", "braised",
        "charred", "grilled", "seasonal", "traditional", "selection",
        "lifestyle", "members", "available", "subject", "service", "charge",
        "prevailing", "goods", "taxes", "notify", "allergies", "dietary",
        "restrictions", "certified", "sustainable", "regionally", "sourced",
        "recommended", "vegetarian", "vegan", "courses", "glass", "white",
        "red", "flat", "bread", "anchovy", "herb", "egg", "dressing",
        "salad", "warm", "sea", "bass", "stew", "beef", "pearl",
        "soup", "leek", "foam", "aged", "curd", "cocktail", "mocktail",
        "bloom", "aurora", "fizzy", "lifting", "dream", "lemon", "juice",
        "prosecco", "soda", "water", "cranberry", "yuzu", "peche",
        "liqueur", "fraise", "bois", "diplomat", "market", "chef",
        "main", "oil", "zest", "confit", "papillote", "tarte",
        # French
        "pissaladiere", "loup", "daube", "provencale", "boeuf",
        "tropezi", "tropezi", "coq", "vin", "terroirs", "france",
        "provence", "diner", "diner", "maison", "boulud", "marina",
        "sands", "menu", "mac", "mac", "jean", "loron", "edouard",
        "delaunay", "bourgogne", "septembre", "armagnac", "aioli",
        "frisee", "frise", "creme", "fraiche", "barigoule",
        "beurre", "blanc", "puree", "noir", "noir",
        # Italian
        "pesto", "tropezi",
        # German
        "mac", "spatzle",
    ]
    _MENU_VOCAB.update(common)

    # 从 glossary 加载
    glossary_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "glossary.json"
    )
    try:
        if os.path.exists(glossary_path):
            with open(glossary_path, 'r', encoding='utf-8') as f:
                glossary = json.load(f)
            for lang_dict in glossary.values():
                if isinstance(lang_dict, dict):
                    for k, v in lang_dict.items():
                        _MENU_VOCAB.add(k.lower())
                        if isinstance(v, str):
                            _MENU_VOCAB.add(v.lower())
    except Exception:
        pass

    return _MENU_VOCAB


def _fix_wide_spacing(text: str) -> str:
    """修复 OCR 因宽字距字体错误插入的空格（L OBST ER → LOBSTER）

    安全规则（避免破坏正确的跨词空格如 "À La", "COQ AU VIN"）：
      1. 全大写单字母+空格+2+大写 → 迭代合并（L OBST ER → LOBSTER）
      2. 非单字母词末尾空格+s → 合并（Olive s → Olives）
      3. 已知词汇表辅助合并（Chard onnay → Chardonnay）
      4. 全大写中短片段合并（CHOCO LATE → CHOCOLATE）
    """
    import re
    vocab = _get_menu_vocab()

    # Rule 1: 全大写单字母拆分 — 迭代合并直到不再变化
    # "L OBST ER" → pass1: "LOBST ER" → pass2: "LOBSTER"
    # 但不合并单字母介词/冠词（如 "A LA", "AU VIN" 中的 A/AU）
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r'\b([A-Z])\s+([A-Z]{2,})\b', r'\1\2', text)

    # Rule 1b: 撤销误合并 — 短介词/冠词不应被合并到下一个词
    # 只在拆分后两侧都是合法词汇时才拆分，防止 ASPARAGUS → A SPARAGUS
    _COMMON_SHORT = {'AU', 'DU', 'DE', 'LE', 'LA', 'LES', 'DES', 'UN', 'UNE',
                     'ET', 'EN', 'EL', 'AL', 'DEL', 'OF', 'TO', 'IN', 'ON', 'AT'}
    for w in sorted(_COMMON_SHORT, key=len, reverse=True):
        def _maybe_split(m, word=w):
            full = m.group(0)
            right = m.group(1)
            # 不拆分：完整词在词汇表中（如 ASPARAGUS, MARINA）
            if full.lower() in vocab:
                return full
            # 不拆分：右侧不是合法词汇（如 S PARAGUS）
            if right.lower() not in vocab and len(right) > 2:
                return full
            # 拆分
            return word + ' ' + right
        pattern = re.compile(r'\b' + re.escape(w) + r'([A-Z]{2,})\b')
        text = pattern.sub(lambda m, w=w: _maybe_split(m, w), text)

    # Rule 2: 词末尾的 's' 被拆分（Olive s → Olives, OYSTER S → OYSTERS）
    text = re.sub(r'\b([A-Za-z]{2,})\s+([sS])\b', r'\1\2', text)

    # Rule 3: 全大写短片段合并（CHOCO LATE → CHOCOLATE）
    # 保护常见短词不被错误合并（法语/西语冠词介词等）
    _SHORT_WORDS = {
        # 法语冠词/介词
        'DU', 'DE', 'AU', 'LE', 'LA', 'LES', 'DES', 'UN', 'UNE', 'ET', 'EN', 'CE',
        'D', 'L', 'N', 'S',
        # 英语
        'OF', 'IN', 'ON', 'AT', 'TO', 'THE', 'AN', 'BE', 'BY',
        # 西语/葡语
        'EL', 'AL', 'DEL', 'CON', 'POR', 'LOS', 'LAS', 'Y', 'O', 'E',
        # 德语
        'MIT', 'VON', 'ZUM', 'ZUR', 'UND', 'DER', 'DIE', 'DAS',
        # 意大利语
        'DI', 'DA', 'IL', 'LO', 'GLI', 'LE', 'DEL',
    }
    def _should_join_upper(m):
        left = m.group(1)
        right = m.group(2)
        combined = left + right
        # 如果合并后在词汇表 → 合并（如 CHOCOLATE ∈ vocab）
        if combined.lower() in vocab:
            return combined
        # 如果任一侧是常见短词（冠词/介词等） → 不合并
        if left.upper() in _SHORT_WORDS or right.upper() in _SHORT_WORDS:
            return m.group(0)
        # 左右都 ≤3 且合并后在词汇表才合并
        if len(left) <= 3 and len(right) <= 3:
            if combined.lower() in vocab:
                return combined
            return m.group(0)
        # 仅在合并结果在词汇表时才合并（安全策略）
        # 不自动合并未知短大写词对，防止 SOFT SERVE, ICE CREAM 被破坏
        return m.group(0)
        return m.group(0)

    text = re.sub(r'\b([A-Z]{2,})\s+([A-Z]{2,})\b', _should_join_upper, text)

    # Rule 4: 首字母大写/小写词的拆分（Chard onnay → Chardonnay）
    def _should_join(m):
        left = m.group(1)
        right = m.group(2)
        combined = left + right
        # 合并后在词汇表中 → 合并
        if combined.lower() in vocab:
            return combined
        # 左右都是完整词汇 → 保留空格（如 "Cranberry Yuzu"）
        if left.lower() in vocab and right.lower() in vocab:
            return m.group(0)
        # 短片段 → 倾向合并
        if len(left) <= 4 and len(right) <= 5:
            return combined
        return m.group(0)

    text = re.sub(r'\b([A-Z][a-z]{2,})\s+([a-z]{2,})\b', _should_join, text)
    text = re.sub(r'\b([a-z]{3,})\s+([a-z]{3,})\b', _should_join, text)

    # Rule 5: 单大写字母+小写词 → 仅在词汇表确认时合并
    # 保护 "A la", "A glass" 等不被错误合并
    text = re.sub(r'\b([A-Z])\s+([a-zà-ÿ]{2,})\b', _should_join, text)

    # Rule 6: 单字母（含重音字符）被拆分 → 保守合并
    # 只有两个词合并后在词汇表中才合并（Grillé ∈ vocab），否则保持原样
    def _should_join_single(m):
        left = m.group(1)
        right = m.group(2)
        combined = left + right
        # 仅在词汇表中确认的合并（如 Grillé）
        if combined.lower() in vocab:
            return combined
        # 如果右边是常见独立词（a, à, y, o, e, s 等）→ 不合并
        if right.lower() in {'a', 'à', 'y', 'o', 'e', 's', 'n', 't', 'd', 'l'}:
            return m.group(0)
        # 否则保持原样
        return m.group(0)

    text = re.sub(r'\b([A-Za-zÀ-ÿ]{2,})\s+([a-zà-ÿ])\b', _should_join_single, text)

    return text


def _fix_merged_words(text: str) -> str:
    """修复 OCR 合并/拆分的拉丁文单词"""
    import re

    # 先修复宽字距导致的空格拆分
    text = _fix_wide_spacing(text)

    # 1. 小写字母后紧跟大写字母 → 插入空格
    # 如 "VASITODe" → "VASITO De"
    text = re.sub(r'([a-zà-ü])([A-ZÁÉÍÓÚÑ])', r'\1 \2', text)
    # 2. 数字后紧跟字母
    text = re.sub(r'(\d)([A-Za-zÁÉÍÓÚÑ])', r'\1 \2', text)
    # 3. 用术语表切分全大写合并（如 BERENJENASQUESO → BERENJENAS QUESO）
    text = _split_by_glossary(text)
    return text


def _split_by_glossary(text: str) -> str:
    """用术语表 JSON 中的词尝试切分全大写合并文本（避免循环导入）"""
    import json
    glossary_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "glossary.json"
    )
    if not os.path.exists(glossary_path):
        return text

    try:
        with open(glossary_path, 'r', encoding='utf-8') as f:
            glossary = json.load(f)
    except Exception:
        return text

    # 收集所有词条，按长度降序（优先匹配长词）
    all_terms = []
    for lang_dict in glossary.values():
        if isinstance(lang_dict, dict):
            all_terms.extend(lang_dict.keys())
    all_terms = sorted(set(all_terms), key=len, reverse=True)
    all_terms_lower = {t.lower() for t in all_terms}

    result = text
    vocab = _get_menu_vocab()

    for term in all_terms:
        if len(term) < 3:
            continue
        idx = result.lower().find(term)
        if idx < 0:
            continue
        end = idx + len(term)
        # 不拆分：切分后产生单字符片段
        before_len = idx
        after_len = len(result) - end
        if (before_len > 0 and before_len <= 1) or (after_len > 0 and after_len <= 1):
            continue
        # 不拆分：文本本身已经是完整词条
        if result.lower() == term:
            continue
        # 不拆分：term 是更长已知词的子串（如 "Chard" ⊂ "Chardonnay"）
        # 向前扩展到词边界，检查扩展后的词是否在词汇表中
        word_start = idx
        while word_start > 0 and result[word_start - 1].isalpha():
            word_start -= 1
        word_end = end
        while word_end < len(result) and result[word_end].isalpha():
            word_end += 1
        full_word = result[word_start:word_end].lower()
        if full_word != term and (full_word in vocab or full_word in all_terms_lower):
            continue
        # 执行切分
        parts = []
        if idx > 0 and result[idx - 1] != ' ':
            parts.append(result[:idx] + ' ')
        else:
            parts.append(result[:idx])
        parts.append(result[idx:end])
        if end < len(result) and result[end] != ' ':
            parts.append(' ' + result[end:])
        else:
            parts.append(result[end:])
        result = ''.join(parts)
    return result


def _extract_txts_scores(result):
    if result is None or result.txts is None:
        return [([], [])]
    n = len(result.txts)
    txts = [str(result.txts[i]) if i < n and result.txts[i] else "" for i in range(n)]
    scores = [float(result.scores[i]) if i < n and result.scores[i] else 0.0 for i in range(n)]
    return [(txts, scores)]
