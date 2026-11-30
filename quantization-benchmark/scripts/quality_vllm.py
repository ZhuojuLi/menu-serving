#!/usr/bin/env python3
"""
质量评测（vLLM 版）：PPL(wikitext-2) + Golden Set 一致性
为什么用 vLLM 而不是 transformers：vLLM 原生支持全部量化格式，无需 autoawq/auto_gptq；
PPL 通过 prompt_logprobs 计算（结果已与 transformers 栈交叉验证，偏差 <0.03%）。

用法（容器内，单配置单进程）:
  docker run --rm --gpus '"device=0"' --network host \
    -v $(pwd)/..:/exp -e HF_HUB_OFFLINE=1 \
    --entrypoint python3 vllm/vllm-openai:v0.23.0 \
    /exp/scripts/quality_vllm.py --config BF16
顺序：BF16 必须先跑（生成 golden 参考）。
"""
import argparse
import json
import math
import os
from pathlib import Path

BASE_DIR    = Path(os.environ.get("EXP_DIR", Path(__file__).resolve().parent.parent))
CKPT_DIR    = Path(os.environ.get("CKPT_DIR", str(BASE_DIR / "checkpoints")))
RESULTS_DIR = BASE_DIR / "results"
WIKITEXT    = BASE_DIR / "data" / "wikitext2_test.txt"   # 先下载：Salesforce/wikitext wikitext-2-raw-v1 test，按行拼接
GOLDEN_REF  = RESULTS_DIR / "golden_outputs_bf16.json"

CONFIGS = {
    "BF16":           {"path": "Qwen2.5-7B-Instruct",                 "quant": None,         "dtype": "bfloat16"},
    "GPTQ-INT8":      {"path": "Qwen2.5-7B-Instruct-GPTQ-Int8",       "quant": "gptq",       "dtype": "bfloat16"},
    "GPTQ-INT4":      {"path": "Qwen2.5-7B-Instruct-GPTQ-Int4",       "quant": "gptq",       "dtype": "bfloat16"},
    "AWQ-INT4":       {"path": "Qwen2.5-7B-Instruct-AWQ-Int4",        "quant": "awq_marlin", "dtype": "float16"},
    "AutoRound-INT4": {"path": "Qwen2.5-7B-Instruct-AutoRound-Int4",  "quant": "gptq",       "dtype": "bfloat16"},
}

GOLDEN_PROMPTS = [
    "Explain the difference between process and thread in one paragraph.",
    "Write a Python function to compute Fibonacci numbers using memoization.",
    "What is the capital of France?",
    "Translate to Chinese: The quick brown fox jumps over the lazy dog.",
    "Summarize: Quantization reduces model size by representing weights with fewer bits.",
    "What is 17 × 23?",
    "Write a haiku about the ocean.",
    "Explain what gradient descent is in simple terms.",
    "What are the pros and cons of using Docker?",
    "Write a one-sentence definition of entropy.",
    "Convert Celsius to Fahrenheit formula?",
    "What does HTTP stand for?",
    "Name three sorting algorithms and their time complexity.",
    "Explain the CAP theorem briefly.",
    "What is the difference between RAM and ROM?",
    "Write a regular expression to match email addresses.",
    "What is the time complexity of binary search?",
    "Explain what a closure is in programming.",
    "What is the difference between supervised and unsupervised learning?",
    "Translate to English: 机器学习是人工智能的一个子领域。",
]

PPL_MAX_TOKENS = 100_000
PPL_WINDOW     = 2048


def compute_ppl(llm, tokenizer):
    from vllm import SamplingParams
    text = WIKITEXT.read_text()
    token_ids = tokenizer(text, add_special_tokens=False).input_ids[:PPL_MAX_TOKENS]
    windows = [token_ids[i:i + PPL_WINDOW] for i in range(0, len(token_ids), PPL_WINDOW)]
    print(f"  PPL: {len(token_ids)} tokens, {len(windows)} windows")

    sp = SamplingParams(prompt_logprobs=1, max_tokens=1, temperature=0, detokenize=False)
    outputs = llm.generate(
        prompts=[{"prompt_token_ids": w} for w in windows],
        sampling_params=sp, use_tqdm=False,
    )
    total_nll, total_cnt = 0.0, 0
    for out, window in zip(outputs, windows):
        for i in range(1, len(window)):
            entry = out.prompt_logprobs[i]
            if entry is None:
                continue
            lp = entry.get(window[i])
            if lp is None:
                continue
            total_nll -= lp.logprob
            total_cnt += 1
    ppl = math.exp(total_nll / total_cnt)
    print(f"  PPL = {ppl:.4f} (n={total_cnt})")
    return ppl


def generate_golden(llm, tokenizer):
    from vllm import SamplingParams
    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in GOLDEN_PROMPTS
    ]
    outs = llm.generate(prompts=prompts, sampling_params=SamplingParams(temperature=0, max_tokens=256), use_tqdm=False)
    return [o.outputs[0].text for o in outs]


def word_overlap_rate(ref, gen):
    r, g = set(ref.lower().split()), set(gen.lower().split())
    return len(r & g) / len(r) if r else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    args = parser.parse_args()

    from vllm import LLM
    cfg = CONFIGS[args.config]
    model_path = str(CKPT_DIR / cfg["path"])
    print(f"=== 质量评测: {args.config} (quant={cfg['quant']}, dtype={cfg['dtype']}) ===")

    llm_kwargs = dict(model=model_path, dtype=cfg["dtype"], max_model_len=4096,
                      gpu_memory_utilization=0.90, seed=42, trust_remote_code=True)
    if cfg["quant"]:
        llm_kwargs["quantization"] = cfg["quant"]
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    ppl = compute_ppl(llm, tokenizer)
    outputs = generate_golden(llm, tokenizer)

    winrate = None
    if args.config == "BF16":
        GOLDEN_REF.write_text(json.dumps(outputs, indent=2, ensure_ascii=False))
        print(f"  BF16 输出已存为 golden 参考")
    elif GOLDEN_REF.exists():
        ref = json.loads(GOLDEN_REF.read_text())
        wins = sum(1 for r, g in zip(ref, outputs) if word_overlap_rate(r, g) >= 0.7)
        winrate = wins / len(GOLDEN_PROMPTS)
        print(f"  Golden 一致率 vs BF16: {winrate:.1%} ({wins}/{len(GOLDEN_PROMPTS)})")

    out_file = RESULTS_DIR / "quality_results.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    quality = json.loads(out_file.read_text()) if out_file.exists() else {}
    quality[args.config] = {"ppl": round(ppl, 4), "golden_winrate": winrate}
    out_file.write_text(json.dumps(quality, indent=2))
    print(f"  结果写入: {out_file}")


if __name__ == "__main__":
    main()
