# -*- coding: utf-8 -*-
"""翻译模块 - Qwen 通用模型（vLLM + AWQ 量化）

利用 Qwen 的通用知识来纠正 OCR 错误并翻译菜单文本。

模型：
  - Qwen3-4B-AWQ（2.48GB，AWQ 4-bit）
  - Qwen3.5-4B-AWQ-4bit（3.76GB，AWQ 4-bit）
  - Qwen3-8B-AWQ（5.72GB，AWQ 4-bit）

设计要点：
  1. vLLM 推理：高吞吐批量翻译
  2. AWQ 量化：4B ~5GB / 8B ~8GB 显存，可与 OCR 共享 GPU
  3. 通用知识纠错：prompt 引导模型利用常识修复 OCR 拼写错误
  4. 多语言支持：英语/法语/德语/西班牙语/葡萄牙语/意大利语/日语/泰语/阿拉伯语
"""
import os
import re
import time
import logging
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# 模型路径：优先 MODELS_ROOT 环境变量（Ceph 挂载），回退到本地
_MODELS_ROOT = os.environ.get("MODELS_ROOT", "/models")
_MODEL_BASE = Path(_MODELS_ROOT) / "translation"

# 可用的 Qwen 模型
QWEN_MODELS = {
    "qwen3": str(_MODEL_BASE / "Qwen3-4B-AWQ"),
    "qwen3.5": str(_MODEL_BASE / "Qwen3.5-4B-AWQ-4bit"),
    "qwen3-8b": str(_MODEL_BASE / "Qwen3-8B-AWQ"),
    "Qwen3-4B-Menu-v3-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v3-AWQ"),
    "Qwen3-4B-Menu-v4-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v4-AWQ"),
    "Qwen3-4B-Menu-v5-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v5-AWQ"),
    "Qwen3-4B-Menu-v6-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v6-AWQ"),
    "Qwen3-4B-Menu-v7-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v7-AWQ"),
    "Qwen3-4B-Menu-v9-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v9-AWQ"),
    "Qwen3-4B-Menu-v10-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v10-AWQ"),
    "Qwen3-4B-Menu-v11-AWQ": str(_MODEL_BASE / "Qwen3-4B-Menu-v11-AWQ"),
}

translator_instance = None


class QwenTranslator:
    """Qwen 通用翻译器 — 利用常识知识纠正 OCR 错误"""

    def __init__(self, model_id: str = "qwen3", gpu_device: int = 1,
                 fast_startup: bool = False):
        """
        Args:
            model_id: 模型标识 ("qwen3" 或 "qwen3.5") 或模型路径
            gpu_device: GPU 编号（默认 GPU 1，与 OCR GPU 0 分离）
            fast_startup: True=快速启动（开发模式，~17s），False=最优推理（生产模式，~52s 启动，推理快3倍）
        """
        from vllm import LLM, SamplingParams

        if model_id not in QWEN_MODELS:
            # 相对名称 → 自动拼接 /models/translation/ 前缀
            if "/" not in model_id:
                model_path = str(_MODEL_BASE / model_id)
            else:
                model_path = model_id
        else:
            model_path = QWEN_MODELS[model_id]
            if not os.path.isdir(model_path):
                for alt_id, alt_path in QWEN_MODELS.items():
                    if os.path.isdir(alt_path):
                        model_path = alt_path
                        model_id = alt_id
                        break

        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Qwen 翻译模型未找到: {model_path}\n"
                f"可用模型: {list(QWEN_MODELS.values())}"
            )

        self.model_path = model_path
        self.model_id = model_id

        # 推理模式选择
        if fast_startup or os.environ.get("QWEN_DEV_MODE", "0") == "1":
            # 开发模式：快速启动
            quantization = "awq"
            enforce_eager = True
            max_model_len = 256
            mode = "dev (fast startup)"
        else:
            # 生产模式：awq_marlin + CUDA graphs → 3x 推理速度
            quantization = "awq_marlin"
            enforce_eager = False
            max_model_len = 256  # RAG 提示+chat template 可能超128，保留256
            mode = "prod (awq_marlin + CUDA graphs)"

        logger.info(f"加载 Qwen 翻译 [{model_id}] {mode}: {model_path} (GPU {gpu_device})")
        t0 = time.time()

        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        # 显存利用率：根据 vGPU/GPU 限制动态调整
        # 环境变量 VLLM_GPU_MEM_UTIL 可覆盖
        env_gpu_mem = os.environ.get("VLLM_GPU_MEM_UTIL")
        if env_gpu_mem:
            gpu_mem = float(env_gpu_mem)
        elif "8b" in model_id.lower():
            gpu_mem = 0.90   # 8B 权重 ~6GB，留 1GB 给 OCR
        else:
            # 4B SFT 权重 ~2.5GB。vGPU 10GB 限制下 OCR 共享 GPU。
            # rec batch=16 的 OCR 峰值 ~1.8GB（+嵌入模型等 ~0.5GB ≈ 2.3GB），
            # 0.75 留 ~2.5GB 给 OCR + KV cache 提升并发吞吐
            gpu_mem = 0.75

        self.llm = LLM(
            model=model_path,
            quantization=quantization,
            dtype="float16",
            max_model_len=max_model_len,         # 菜单文本短，256 足够
            gpu_memory_utilization=gpu_mem,
            enforce_eager=enforce_eager,
            trust_remote_code=True,
            tensor_parallel_size=1,
            enable_prefix_caching=True,           # APC: 共享前缀 KV cache 复用，prefill 加速 60%+
        )

        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=64,
            stop=["\n\n", "<|im_end|>"],
        )

        elapsed = time.time() - t0
        logger.info(f"Qwen 翻译就绪 [{model_id}], {elapsed:.1f}s")

    def translate(self, texts: List[str], context: Dict = None) -> List[str]:
        """批量翻译菜单文本为中文

        RAG-first 策略:
          1. 向量检索 → score > 0.92 直接返回（零推理成本）
          2. 其余文本带 3-shot 示例批量推理

        Args:
            texts: 待翻译文本列表
            context: 可选上下文（task_id 等）

        Returns:
            翻译结果列表（与 texts 一一对应）
        """
        if not texts:
            return []

        # 分批处理
        return self._translate_batch_rag(texts)

    # v7: 极简 system prompt，最大化 APC 前缀共享
    # 所有 prompt 共享同一个 system message，user message 只放菜单原文
    SYSTEM_PROMPT = "翻译成中文，只输出译文。"

    def _translate_batch_rag(self, texts: List[str]) -> List[str]:
        """RAG-first 批量翻译（v8.1: 去重 + 批量检索）

        - 重复文本只检索/翻译一次（密集菜单大量重复：尺寸/配料/价格行）
        - 向量检索批量 encode（逐条 search 每条一次 GPU 调用，200+ 条要 ~2s）
        - 直接命中 (score ≤ 0.10): 跳过 LLM，零推理成本
        - 非直接命中: system/user 分离 + APC 前缀共享，prefill 降低 60%+
        - 不再将模糊 RAG 提示传入 LLM（v6 LoRA 已内化领域知识，模糊 RAG 噪音>收益）
        """
        # 0) 保序去重，译文按文本映射回原顺序
        uniq_texts = list(dict.fromkeys(texts))

        # 1) 批量向量检索（仅用于直接命中判定）
        rag_results = {}  # text → [search results]
        try:
            from menu_translate.vector_retriever import get_retriever
            retriever = get_retriever()
            for t, res in zip(uniq_texts, retriever.search_batch(uniq_texts, top_k=3)):
                rag_results[t] = res
        except Exception as e:
            logger.debug(f"向量检索不可用: {e}")

        # 2) 分离：直接命中 vs 需要 LLM
        trans_map = {}  # text → translation
        llm_texts = []

        for t in uniq_texts:
            if t in rag_results and rag_results[t]:
                top = rag_results[t][0]
                if top["score"] <= 0.10 and _validate_rag_match(t, top["term"]):
                    trans_map[t] = top["zh"]
                    logger.info(f"RAG直接命中: {t[:50]} → {top['zh']}")
                    continue
            llm_texts.append(t)

        # 3) LLM 推理（仅处理未命中的文本）
        #    v7: system/user 分离 → 所有 prompt 共享 system 前缀 → APC 最大化
        if llm_texts:
            messages_list = [
                [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": t},
                ]
                for t in llm_texts
            ]
            formatted = self.tokenizer.apply_chat_template(
                messages_list,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(formatted, list):
                formatted = [formatted]

            outputs = self.llm.generate(formatted, self.sampling_params)
            for j, out in enumerate(outputs):
                text = out.outputs[0].text.strip()
                text = self._clean_output(text, llm_texts[j])
                trans_map[llm_texts[j]] = text

        # 4) 按原始顺序返回（重复文本共享译文）
        return [trans_map[t] for t in texts]

    def _translate_batch(self, texts: List[str]) -> List[str]:
        """vLLM 批量推理（原版，无 RAG）"""
        prompts = [self._build_prompt(t) for t in texts]
        messages_list = [
            [{"role": "user", "content": p}]
            for p in prompts
        ]
        formatted = self.tokenizer.apply_chat_template(
            messages_list,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(formatted, list):
            formatted = [formatted]

        outputs = self.llm.generate(formatted, self.sampling_params)
        results = []
        for i, out in enumerate(outputs):
            text = out.outputs[0].text.strip()
            text = self._clean_output(text, texts[i])
            results.append(text)
        return results

    def _clean_output(self, text: str, source: str = "") -> str:
            """清理 Qwen 输出：取首行有效翻译，检测并修复异常输出"""
            if not text:
                return text
            # 移除 <think> 标签
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
            # 取第一行
            lines = [l.strip() for l in text.split('\n') if l.strip()]
            if not lines:
                return text
            first = lines[0]
            # 去除 markdown bold
            first = re.sub(r'\*\*(.+?)\*\*', r'\1', first)

            # ---- 检测术语回显（RAG regurgitation） ----
            # 模式: "term1=译文1; term2=译文2" 或 "术语：term=译文; ..."
            # 这不是翻译而是模型把 RAG 术语表当答案输出了
            if _is_rag_regurgitation(first):
                logger.warning(
                    f"术语回显检测: 原文='{source}' → 回显='{first}'，丢弃翻译结果"
                )
                return source  # 保留原文，比胡乱输出术语表好

            # 去除常见前缀
            for prefix in ['翻译：', '译文：', '翻译:', '中文：', '结果：', '输出：', '术语：']:
                if first.startswith(prefix):
                    first = first[len(prefix):]

            first = first.strip()

            # 去除 "English text = 中文翻译" 或 "English text 译为：中文翻译" 格式
            # 这种是模型重复了原文再翻译，提取中文部分
            mixed_patterns = [
                (r'^[A-Za-z][A-Za-z0-9\s,\.\(\)]+\s*=\s*', ''),
                (r'^[A-Za-z][A-Za-z0-9\s,\.\(\)]+\s*译为[：:]?\s*', ''),
                (r'^[A-Za-z][A-Za-z0-9\s,\.\(\)]+\s*翻译为[：:]?\s*', ''),
            ]
            for pattern, repl in mixed_patterns:
                cleaned = re.sub(pattern, repl, first)
                if cleaned != first:
                    logger.warning(
                        f"清洗英文前缀: 原文='{source}' → 原输出='{first}' → 清理后='{cleaned}'"
                    )
                    first = cleaned
                    break

            # 再次检查术语回显（去掉前缀后可能暴露出来）
            if _is_rag_regurgitation(first):
                logger.warning(
                    f"术语回显检测(二次): 原文='{source}' → 回显='{first}'，丢弃翻译结果"
                )
                return source

            # 检测中英夹杂：输出有中文但混入了英文单词（非数字/标点/常见缩写）
            if re.search(r'[一-鿿]', first):
                latin_words = re.findall(r'[A-Za-z]{2,}', first)
                if latin_words:
                    # 过滤常见可接受的缩写和品牌名
                    OK_ABBR = {'A', 'B', 'C', 'BBQ', 'DIY', 'VIP', 'OK', 'CH', 'CM', 'KG', 'ML',
                               'IPA', 'XO', 'VS', 'VSOP', 'BRLO'}
                    foreign = [w for w in latin_words if w not in OK_ABBR]
                    if foreign:
                        logger.warning(
                            f"翻译中英夹杂: 原文='{source}' → 译文='{first}' "
                            f"(检测到英文词: {foreign})"
                        )

            return first

    def _build_prompt(self, text: str, rag_results: List[dict] = None) -> str:
        """构建翻译 prompt — 向量检索 + 3-shot 示例 + 子串匹配回退"""

        rag_hint = ""

        # 优先使用向量检索结果
        if rag_results:
            from menu_translate.vector_retriever import get_retriever
            retriever = get_retriever()
            rag_hint = retriever.format_rag_hint(rag_results[:3])
        else:
            # 回退：子串匹配 RAG
            try:
                from menu_translate.kb_retriever import get_rag_hint
                rag_hint = get_rag_hint(text, top_k=3)
                if rag_hint:
                    logger.info(f"RAG命中(substring): {rag_hint}  ← {text[:60]}")
            except Exception:
                pass

        # 语言提示
        lang_hint = self._detect_lang_hint(text)

        # 构建 prompt：instruction + 上下文（术语/语言）→ 再给原文
        # 注意：术语提示集成在 instruction 之后，不作为独立前缀块，
        # 避免模型把 "术语：XXX=YYY" 当作输出格式来模仿
        instruction = "你是一位菜单翻译专家。将以下菜名翻译成中文食客能看懂的叫法，只输出译文。"

        context_parts = []
        if rag_hint and len(text.strip()) >= 3:
            context_parts.append(f"参考术语：{rag_hint}")
        if lang_hint:
            context_parts.append(f"源语言：{lang_hint}")

        if context_parts:
            instruction += "\n" + "\n".join(context_parts)

        return f"{instruction}\n\n{text}"

    def _detect_lang_hint(self, text: str) -> str:
        """检测源语言并返回提示"""
        if re.search(r'[ぁ-ゟ゠-ヿ]', text):
            return "日语"
        if re.search(r'[฀-๿]', text):
            return "泰语"
        if re.search(r'[؀-ۿ]', text):
            return "阿拉伯语"
        if re.search(r'[éèêëàâîïôùûçœÉÈÊËÀÂÎÏÔÙÛÇŒñÑ]', text):
            return "法语/西班牙语"
        if re.search(r'[äöüßÄÖÜ]', text):
            return "德语"
        return "英语/拉丁语系"


def _validate_rag_match(source: str, matched_term: str) -> bool:
    """验证 FAISS RAG 匹配是否可信：源文本与匹配词条必须有文本重叠

    防止 FAISS 余弦距离低但内容完全不相关的情况，例如：
      "Cestillo de pan y picos" → "牛奶面包" (无任何字符重叠)
      "Rabode toro guisado" → "泰式油条" (牛尾炖菜匹配泰式甜点)
    """
    if not source or not matched_term:
        return False

    src_lower = source.lower().strip()
    term_lower = matched_term.lower().strip()

    # 1) 直接包含关系（双向子串）
    if src_lower in term_lower or term_lower in src_lower:
        return True

    # 2) 单词级别重叠：提取拉丁单词（>=3 字符），检查是否有交集
    src_words = set(w for w in re.findall(r'[a-zà-ÿ]{3,}', src_lower))
    term_words = set(w for w in re.findall(r'[a-zà-ÿ]{3,}', term_lower))
    if src_words and term_words:
        overlap = src_words & term_words
        if overlap:
            return True
        if len(src_words) >= 2 and not overlap:
            return False

    # 3) CJK 字符重叠验证
    src_cjk = set(re.findall(r'[一-鿿]', source))
    term_cjk = set(re.findall(r'[一-鿿]', matched_term))
    if src_cjk and term_cjk:
        if not (src_cjk & term_cjk):
            return False

    # 4) 源文本和匹配词条字符集完全不重叠 → 拒绝
    # 防止拉丁多词源匹配到纯 CJK 词条（反之亦然）
    # 但单短词（如 "Tortillas"）是常见合法术语匹配，不做此检查
    if len(src_words) >= 2 and not term_words and not src_cjk:
        logger.debug(f"RAG验证拒绝(拉丁多词→纯CJK): {source!r} vs {matched_term!r}")
        return False
    if len(term_words) >= 2 and not src_words and not term_cjk:
        return False

    return True


def _is_rag_regurgitation(text: str) -> bool:
    """检测模型是否把 RAG 术语提示当翻译输出了

    典型回显特征:
      - "BIERE=啤酒; Bier=啤酒; Helles=清亮拉格"
      - "术语：Radler=啤酒柠檬水; Rape=安康鱼"
      - "BACALAO AL PIL-PIL=皮尔皮尔风味鳕鱼; Brie=布里芝士"

    判断逻辑:
      1. 包含 "term=译文" 模式（等号前后有内容）
      2. 且中文翻译部分占比较低（大部分是原文=译文的结构）
    """
    if not text or len(text) < 3:
        return False

    # 统计 "XXX=YYY" 模式的数量
    # 左侧可以是拉丁词（含空格，如 "Jamón ibérico de bellota"）或 CJK 词（如 "西柚"）
    # 匹配: 任意非分号字符 + = + 任意非分号字符
    term_pairs = re.findall(r'[^;；]+\s*=\s*[^;；]+', text)
    if len(term_pairs) >= 2:
        return True

    if len(term_pairs) == 1:
        pair_text = term_pairs[0]
        if len(pair_text) / max(len(text), 1) > 0.7:
            return True

    return False


def get_translator(
    model_id: str = None,
    gpu_device: int = 1,
) -> QwenTranslator:
    """获取 Qwen 翻译器单例

    环境变量:
      QWEN_MODEL: 模型标识 ("qwen3" / "qwen3.5") 或模型路径
      QWEN_GPU: GPU 编号（默认 1）

    优先级: 参数 > 环境变量 > 默认值
    """
    global translator_instance
    if translator_instance is not None:
        return translator_instance

    if model_id is None:
        model_id = os.environ.get("QWEN_MODEL", "Qwen3-4B-Menu-v7-AWQ")

    if gpu_device is None:
        gpu_device = int(os.environ.get("QWEN_GPU", "1"))

    translator_instance = QwenTranslator(
        model_id=model_id,
        gpu_device=gpu_device,
    )
    return translator_instance
