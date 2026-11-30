# -*- coding: utf-8 -*-
"""混合路由 OCR：PaddleOCR-VL 主力 + 泰语回退 legacy PP-OCR 链路

路由逻辑（2026-07-22 实测定型）：
- PaddleOCR-VL-1.6 spotting 全图一次出 (text, 4点框)，拉丁/日/阿/竖排都强
- 但 VL 完全读不了泰文（泰文 → 拉丁乱码如 "counau/oundrlo" 或 LaTeX 公式幻觉）
- VL 输出出现泰语特征信号 → 整图回退 legacy pipeline
  (ocr_paddle.run_ocr: PP-OCRv6 + th_PP-OCRv5_rec_mobile 按需回退，泰文 CER ~0.30)

泰语特征信号（两张泰语 badcase 实测观察）：
- ≥2 行 LaTeX 公式幻觉（\\( ... \\)、\\frac、\\times 等）
- ≥3 行拉丁乱码特征（无元音长串如 IIGVSLM、已知泰文误读词尾 ound/oundrlo/counau）

速度（A100, max_pixels=1280*28*28, rep_penalty=1.1）：0.6-2.7s/图；
temp=0 长输出易退化复读 → repetition_penalty=1.1 + 解析层精确去重兜底。
"""
import logging
import os
import re
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

VL_MODEL_PATH = os.environ.get("VL_MODEL", "/models/PaddleOCR-VL-1.6")
VL_MAX_PIXELS = int(os.environ.get("VL_MAX_PIXELS", "1280"))  # ×28×28
VL_GPU_MEM = float(os.environ.get("VL_GPU_MEM", "0.05"))  # 本地 80G 卡上的占比，~4G
VL_MAX_TOKENS = int(os.environ.get("VL_MAX_TOKENS", "2048"))

_SPOTTING_PROMPT = "Spotting:"
_LINE_RE = re.compile(r"^(.*?)((?:<\|LOC_\d+\|>){4,10})\s*$")
_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")

# 泰语特征信号
_LATEX_RE = re.compile(r"\\\(|\\frac|\\times|\\mu|\^")
_NO_VOWEL_RE = re.compile(r"^[A-Za-z]{5,}$")
_THAI_GIBBERISH_RE = re.compile(r"oundrlo|counau|ound\b|IIGV|hibou", re.IGNORECASE)
# 退化乱码：3+ 连续相同字母（IIGVSLMIII、VIVIVIV）、无空格超长拉丁串
# （误报代价低：回退 legacy 只是慢 1-2s，输出仍正确；漏报则泰文乱码上图）
_REPEAT_CHAR_RE = re.compile(r"([A-Za-z])\1{2,}")
_LONG_TOKEN_RE = re.compile(r"^[A-Za-z]{12,}$")
# 行内已含目标文字（阿/泰/假名/CJK）的 LaTeX 不算幻觉——阿语菜单带括号数字时
# VL 会输出 \( 50\% \) 标记（ar_02 误报案例）
_SCRIPT_RE = re.compile(r"[؀-ۿก-๙぀-ヿ一-鿿]")


def _has_vowel(s: str) -> bool:
    return bool(re.search(r"[aeiouAEIOU]", s))


def detect_thai_signature(texts: List[str]) -> bool:
    """VL 输出文本列表是否呈现泰语特征（VL 读不了泰文时的幻觉特征）"""
    n = len(texts)
    if n == 0:
        return False
    latex = sum(1 for t in texts
                if _LATEX_RE.search(t) and not _SCRIPT_RE.search(t))
    gib = sum(1 for t in texts
              if _THAI_GIBBERISH_RE.search(t)
              or _REPEAT_CHAR_RE.search(t.strip())
              or _LONG_TOKEN_RE.match(t.strip())
              or (_NO_VOWEL_RE.match(t.strip()) and not _has_vowel(t.strip())))
    # 块数极少（≤5）且含乱码：VL 几乎没读出内容（th_02 案例），也回退
    if n <= 5 and gib >= 1:
        logger.info(f"混合路由: 仅 {n} 块且含乱码 → 泰语回退")
        return True
    # en_01（dense 拉丁菜单退化时也有 2 行公式）不误伤，阈值 3
    if latex >= 3:
        logger.info(f"混合路由: 检出 LaTeX 幻觉 {latex} 行 → 泰语回退")
        return True
    if gib >= 3:
        logger.info(f"混合路由: 检出拉丁乱码 {gib} 行 → 泰语回退")
        return True
    return False


def parse_spotting(output: str, img_w: int, img_h: int) -> List[Dict]:
    """解析 spotting 输出为 pipeline block 格式，精确重复行去重（退化复读兜底）"""
    blocks, seen = [], set()
    for line in output.splitlines():
        m = _LINE_RE.match(line.strip())
        if not m:
            continue
        text = m.group(1).strip()
        locs = [int(v) for v in _LOC_RE.findall(m.group(2))]
        if not text or len(locs) < 4:
            continue
        if len(locs) >= 8:
            locs = locs[:8]
            pts = [[locs[i] / 1000 * img_w, locs[i + 1] / 1000 * img_h] for i in range(0, 8, 2)]
        else:
            x1, y1, x2, y2 = locs[:4]
            pts = [[x1 / 1000 * img_w, y1 / 1000 * img_h], [x2 / 1000 * img_w, y1 / 1000 * img_h],
                   [x2 / 1000 * img_w, y2 / 1000 * img_h], [x1 / 1000 * img_w, y2 / 1000 * img_h]]
        key = (text, tuple(round(p) for pt in pts for p in pt))
        if key in seen:
            continue
        seen.add(key)
        blocks.append({"text": text,
                       "bbox": [[round(x, 1), round(y, 1)] for x, y in pts],
                       "confidence": 1.0})
    return blocks


class OcrVL:
    """PaddleOCR-VL spotting（vLLM 离线推理，懒加载单例）"""

    _instance: Optional["OcrVL"] = None

    def __init__(self):
        from vllm import LLM, SamplingParams
        logger.info(f"加载 PaddleOCR-VL: {VL_MODEL_PATH} (gpu_mem={VL_GPU_MEM})")
        self.llm = LLM(
            model=VL_MODEL_PATH,
            trust_remote_code=True,
            max_model_len=8192,
            gpu_memory_utilization=VL_GPU_MEM,
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs={
                "images_kwargs": {"size": {
                    "shortest_edge": 28 * 28,
                    "longest_edge": VL_MAX_PIXELS * 28 * 28,
                }}
            },
        )
        self.sampling = SamplingParams(temperature=0.0, max_tokens=VL_MAX_TOKENS,
                                       repetition_penalty=1.1)

    @classmethod
    def get(cls) -> "OcrVL":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def spotting(self, image) -> str:
        """PIL Image → spotting 原始输出"""
        messages = [{"role": "user", "content": [
            {"type": "image_pil", "image_pil": image},
            {"type": "text", "text": _SPOTTING_PROMPT},
        ]}]
        out = self.llm.chat(messages, self.sampling)
        return out[0].outputs[0].text


def run_ocr_hybrid(image_path: str, legacy_fallback: bool = True) -> List[Dict]:
    """混合路由入口：VL 主力，泰语特征 → legacy PP-OCR 链路（与 run_ocr 同返回格式）"""
    from PIL import Image
    t0 = time.time()
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    output = OcrVL.get().spotting(image)
    blocks = parse_spotting(output, w, h)
    vl_ms = int((time.time() - t0) * 1000)

    if legacy_fallback and detect_thai_signature([b["text"] for b in blocks]):
        from menu_translate import ocr_paddle
        blocks = ocr_paddle.run_ocr(image_path)
        logger.info(f"混合路由: legacy 回退完成 {len(blocks)} 块 "
                    f"(VL {vl_ms}ms 浪费，总 {int((time.time()-t0)*1000)}ms)")
        return blocks

    logger.info(f"混合路由: VL {len(blocks)} 块 {vl_ms}ms")
    return blocks
