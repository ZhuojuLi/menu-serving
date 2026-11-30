#!/usr/bin/env python3
"""
PPL 交叉验证（transformers 栈）：锚定 quality_vllm.py 的 vLLM prompt_logprobs 口径。
刻意使用完全相同口径：同语料文件、add_special_tokens=False、前 100k tokens、2048 非重叠窗。

依赖：pip install transformers torch（GPTQ 配置另需 gptqmodel+optimum；AWQ 另需 autoawq，
      或用 gptqmodel BACKEND.TORCH / awq.AutoAWQForCausalLM 直读，见 README §3.5）

用法: python3 ppl_crosscheck_hf.py --config BF16
"""
import argparse
import math
import os
from pathlib import Path

import torch

BASE_DIR = Path(os.environ.get("EXP_DIR", Path(__file__).resolve().parent.parent))
CKPT_DIR = Path(os.environ.get("CKPT_DIR", str(BASE_DIR / "checkpoints")))
WIKITEXT = BASE_DIR / "data" / "wikitext2_test.txt"

CONFIGS = {
    "BF16":           {"path": "Qwen2.5-7B-Instruct",                "dtype": torch.bfloat16},
    "GPTQ-INT8":      {"path": "Qwen2.5-7B-Instruct-GPTQ-Int8",      "dtype": torch.bfloat16},
    "GPTQ-INT4":      {"path": "Qwen2.5-7B-Instruct-GPTQ-Int4",      "dtype": torch.bfloat16},
    "AWQ-INT4":       {"path": "Qwen2.5-7B-Instruct-AWQ-Int4",       "dtype": torch.float16},
    "AutoRound-INT4": {"path": "Qwen2.5-7B-Instruct-AutoRound-Int4", "dtype": torch.bfloat16},
}

PPL_MAX_TOKENS = 100_000
PPL_WINDOW     = 2048


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = CONFIGS[args.config]
    model_path = str(CKPT_DIR / cfg["path"])
    print(f"=== HF PPL 交叉验证: {args.config} ===")

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=cfg["dtype"], device_map={"": 0}, trust_remote_code=True
    )
    model.eval()

    token_ids = tok(WIKITEXT.read_text(), add_special_tokens=False).input_ids[:PPL_MAX_TOKENS]
    windows = [token_ids[i:i + PPL_WINDOW] for i in range(0, len(token_ids), PPL_WINDOW)]

    total_nll, total_cnt = 0.0, 0
    with torch.no_grad():
        for w in windows:
            ids = torch.tensor([w], device=model.device)
            logits = model(ids).logits[0, :-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            total_nll += -logp.gather(1, ids[0, 1:].unsqueeze(1)).sum().item()
            total_cnt += len(w) - 1

    print(f"  HF PPL = {math.exp(total_nll / total_cnt):.4f} (n={total_cnt})")


if __name__ == "__main__":
    main()
