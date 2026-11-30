# -*- coding: utf-8 -*-
"""Hy-MT2 翻译器（vLLM 进程内加载，与 translator_qwen 同模式）

模型在 warmup() 中通过 vLLM.LLM() 直接加载，不启动独立 serve 进程。
与 PaddleOCR-VL 不能同进程共存（两个 vLLM 实例会 CUDA 冲突），
因此 OCR 侧使用 PP-OCRv6 ONNX (rapidocr)。

LoRA 微调数据格式: system=菜单翻译专家 + user=菜名 + assistant=中文译文
vLLM 量化: auto_gptq (Marlin kernel)
"""

import logging
import os
import re
import time
from typing import List

logger = logging.getLogger(__name__)

# 菜单翻译 system prompt（v1.6 优化）：
# - 明确翻译方向（→简体中文）和目标受众（餐厅食客）
# - 要求使用自然中餐术语（"pumpkin soup" → "南瓜浓汤" 而非 "南瓜汤"）
# - 多维度约束：不编造、不添加、不补充、不解释、只输出译文
SYSTEM_PROMPT = (
    "你是一位专业的餐厅菜单翻译专家。将用户输入的菜单文本准确翻译为简体中文。"
    "菜名、食材、分类、风味描述应使用自然的中餐烹饪术语。"
    "只输出译文本身，不要添加、扩展、编造或补充任何内容，不要提供解释。"
)


class TranslatorHyMT2:
    """Hy-MT2-7B 菜单翻译器 — vLLM 进程内加载，auto_gptq 量化"""

    _instance = None

    def __init__(self):
        from vllm import LLM, SamplingParams

        model_path = os.environ.get(
            "HYMT_MODEL", "/models/Hy-MT2-7B-Menu-v2-AutoRound")
        gpu_mem = float(os.environ.get("HYMT_GPU_MEM", "0.45"))

        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"Hy-MT2 模型未找到: {model_path}")

        logger.info(f"加载 Hy-MT2 翻译模型: {model_path} (gpu_mem={gpu_mem})")
        t0 = time.time()

        # vLLM 0.23 已无 V0 引擎（VLLM_USE_V1=0 是 no-op，v1.6 线上报错栈
        # 证实实际跑的是 vllm/v1/engine）。真正有效的开关是
        # VLLM_ENABLE_V1_MULTIPROCESSING=0（0.23 已验证存在且默认 True）：
        # 引擎留在同进程、不 spawn EngineCore 子进程（实测子进程数=0，
        # 翻译正常）——直接消除：vGPU 父子进程显存累加、EngineCore 死亡
        # 后翻译链永久失效（v1.6 EngineDeadError 全灭）、spawn 重导入问题。
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ.pop("VLLM_USE_V1", None)

        self._model_path = model_path
        self._gpu_mem = gpu_mem
        # Qwen3.5 在 20GiB vGPU 配额下的 Mamba cache block 数量约为 85。
        # vLLM 默认 max_num_seqs=256 会在 CUDA Graph 捕获阶段直接失败，
        # 而菜单请求实际是短文本批量翻译，64 路并发已足够。
        self._max_num_seqs = int(os.environ.get("HYMT_MAX_NUM_SEQS", "64"))
        # Qwen3.5 的 chat template 默认会追加 <think>，而本项目要求只返回
        # 译文；关闭 thinking 后才能避免短菜单被空思考段吞掉。Hy-MT2
        # 保持原有模板行为，便于同一份服务代码兼容两代模型。
        self._disable_thinking = (
            os.environ.get("TRANSLATOR", "").lower() == "qwen35"
            or "qwen3.5" in model_path.lower()
        )
        self._load_llm()

        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=128,           # v1.6 段落合并后文本更长，64→128
            top_p=0.6,                # 截断低概率 token，抑制无关废话
            top_k=20,                 # 限制候选 token 数，进一步收紧输出
            repetition_penalty=1.05,  # 轻微惩罚重复，防止卡死循环
            stop=["<|eos|>", "\n\n"],  # 双换行 = 模型开始产生多余内容
        )

        logger.info(f"Hy-MT2 翻译就绪 ({time.time() - t0:.1f}s)")

    def _load_llm(self):
        from vllm import LLM
        self.llm = LLM(
            model=self._model_path,
            quantization="auto_gptq",
            dtype="float16",
            max_model_len=1024,
            gpu_memory_utilization=self._gpu_mem,
            max_num_seqs=self._max_num_seqs,
            # v1.9: 回 CUDA graphs —— 线上 CPU/GPU 共享环境下 eager 解码
            # 慢 2-5x（v1.7 实测翻译 1.2-2.6s vs graphs 0.5s），是超 6s 限时
            # 的帮凶。graphs 的安全前提已由 multiproc=0 提供（无 EngineCore
            # 子进程，没有 v1.6 那种子进程死亡全灭的路径）；ORT arena 自愈
            # 消除 v1.5 挂起根因；EngineDeadError 重建兜底仍在。
            enforce_eager=False,
            trust_remote_code=True,
            tensor_parallel_size=1,
            enable_prefix_caching=True,
        )

    def _rebuild_llm(self):
        """EngineCore 死亡后进程内重建（v1.7）：旧子进程已死显存已释放，
        重新 LLM() 会 spawn 新 EngineCore。重载模型 ~1-2min，远好于服务全灭。"""
        logger.warning("vLLM EngineCore 死亡，进程内重建翻译引擎...")
        try:
            del self.llm
        except Exception:
            pass
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        self._load_llm()
        self.tokenizer = self.llm.get_tokenizer()
        logger.warning("vLLM 重建完成")

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def translate(self, texts: List[str], **_) -> List[str]:
        """批量翻译菜单文本（去重 + vLLM 批量推理）"""
        if not texts:
            return []

        # 去重保序
        uniq = list(dict.fromkeys(texts))

        # 构建 messages（system/user 分离，APC 前缀共享）
        messages_list = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": t},
            ]
            for t in uniq
        ]
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self._disable_thinking:
            template_kwargs["enable_thinking"] = False
        formatted = self.tokenizer.apply_chat_template(messages_list, **template_kwargs)
        if not isinstance(formatted, list):
            formatted = [formatted]

        t0 = time.time()
        try:
            outputs = self.llm.generate(formatted, self.sampling_params)
        except Exception as e:
            # v1.7: EngineCore 死亡 → 进程内重建重试一次；再败抛给上层
            # （pipeline 记单图 failed，但服务保住，后续图不受影响）
            if "EngineDead" in type(e).__name__ or "EngineCore" in str(e):
                self._rebuild_llm()
                outputs = self.llm.generate(formatted, self.sampling_params)
            else:
                raise
        results = []
        for out in outputs:
            text = out.outputs[0].text.strip()
            text = text.replace("\n", " ").strip()
            results.append(text)

        table = dict(zip(uniq, results))
        logger.info(f"翻译 {len(texts)} 行（去重 {len(uniq)}）{time.time()-t0:.2f}s")
        return [table[t] for t in texts]


def get_translator() -> TranslatorHyMT2:
    return TranslatorHyMT2.get()
