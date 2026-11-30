#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge LoRA adapter into base model, then AWQ quantize.

Usage:
  python scripts/merge_and_quantize.py <lora_path> <output_name>

Output:
  models/translation/{output_name}/  — AWQ-quantized model ready for vLLM
"""
import sys, os, time, logging, shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = str(PROJECT_ROOT / "models" / "translation" / "Qwen3-4B")
MODELS_DIR = PROJECT_ROOT / "models" / "translation"

# 强制离线模式，避免 HF 下载
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def merge_lora(lora_path: str, output_dir: str):
    """Merge LoRA into base, save as fp16"""
    logger.info(f"Loading base: {BASE_MODEL}")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=True, local_files_only=True)

    logger.info(f"Loading LoRA: {lora_path}")
    model = PeftModel.from_pretrained(base, lora_path, local_files_only=True)
    merged = model.merge_and_unload()

    logger.info(f"Saving merged model to: {output_dir}")
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    # 关键：从基座模型加载 tokenizer（LoRA adapter 的 tokenizer 缺少 chat_template）
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, local_files_only=True)
    tokenizer.save_pretrained(output_dir)
    logger.info("Merge complete")
    return output_dir


def quantize_awq(merged_dir: str, output_dir: str):
    """AWQ quantize the merged fp16 model using local calibration data"""
    logger.info(f"Loading merged model for AWQ: {merged_dir}")
    from awq import AutoAWQForCausalLM
    from awq.utils.calib_data import get_calib_dataset

    # Monkey-patch: override calibration dataset with local data
    calib_path = PROJECT_ROOT / "training_data" / "ocr_test_sample.txt"
    if calib_path.exists():
        with open(calib_path) as f:
            samples = [line.strip() for line in f if line.strip()][:256]
    else:
        samples = [
            "Grilled Salmon with Lemon Butter", "Spaghetti Carbonara",
            "Caesar Salad", "Tomato Soup", "Roasted Chicken",
            "Paella", "Wiener Schnitzel", "Coq au Vin",
        ] * 32
    logger.info(f"Using {len(samples)} local calibration samples")

    model = AutoAWQForCausalLM.from_pretrained(merged_dir, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True, local_files_only=True)

    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }

    logger.info("Running AWQ quantization...")
    # 关键：直接传 List[str] 给 calib_data，monkey-patch get_calib_dataset 无效
    model.quantize(tokenizer, quant_config=quant_config, calib_data=samples)

    logger.info(f"Saving AWQ model to: {output_dir}")
    model.save_quantized(output_dir, safetensors=True)
    tokenizer.save_pretrained(output_dir)

    # Also copy chat template if exists
    chat_template = os.path.join(merged_dir, "chat_template.jinja")
    if os.path.exists(chat_template):
        shutil.copy(chat_template, output_dir)

    logger.info("AWQ quantization complete")
    return output_dir


def main():
    if len(sys.argv) < 2:
        print("Usage: python merge_and_quantize.py <lora_path> [output_name]")
        sys.exit(1)

    lora_path = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else "Qwen3-4B-menu-AWQ"

    merged_dir = str(MODELS_DIR / f"{output_name}-merged")
    awq_dir = str(MODELS_DIR / output_name)

    t0 = time.time()

    # Step 1: Merge
    if not os.path.exists(merged_dir):
        merge_lora(lora_path, merged_dir)
    else:
        logger.info(f"Merged model exists, skipping: {merged_dir}")

    # Step 2: AWQ
    if not os.path.exists(awq_dir):
        quantize_awq(merged_dir, awq_dir)
    else:
        logger.info(f"AWQ model exists, skipping: {awq_dir}")

    total = time.time() - t0
    logger.info(f"Done in {total:.0f}s: {awq_dir}")

    # Size
    merged_size = sum(f.stat().st_size for f in Path(merged_dir).rglob('*.safetensors'))
    awq_size = sum(f.stat().st_size for f in Path(awq_dir).rglob('*.safetensors'))
    print(f"\nMerged fp16: {merged_size/1e9:.1f}GB")
    print(f"AWQ 4-bit: {awq_size/1e9:.1f}GB")


if __name__ == "__main__":
    main()
