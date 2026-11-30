#!/usr/bin/env python3
"""
生成结果总表：Config | Weights | C=1/8/32 tok/s | P50 TTFT@1K | P99 TPOT | PPL | Golden
用法: python3 summary.py   # 读 ../results/，写 ../results/summary_table_full.csv
"""
import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
CKPT_DIR = Path(__import__("os").environ.get("CKPT_DIR", str(BASE_DIR / "checkpoints")))

CONFIGS = ["BF16", "GPTQ-INT8", "GPTQ-INT4", "AWQ-INT4", "AWQ-Marlin", "AutoRound-INT4"]
CKPT_NAME = {
    "BF16":           "Qwen2.5-7B-Instruct",
    "GPTQ-INT8":      "Qwen2.5-7B-Instruct-GPTQ-Int8",
    "GPTQ-INT4":      "Qwen2.5-7B-Instruct-GPTQ-Int4",
    "AWQ-INT4":       "Qwen2.5-7B-Instruct-AWQ-Int4",
    "AWQ-Marlin":     "Qwen2.5-7B-Instruct-AWQ-Int4",
    "AutoRound-INT4": "Qwen2.5-7B-Instruct-AutoRound-Int4",
}


def weights_gib(cfg):
    d = CKPT_DIR / CKPT_NAME[cfg]
    if not d.exists():
        return None
    return round(sum(f.stat().st_size for f in d.glob("*.safetensors")) / 1024**3, 2)


def main():
    recs = []
    for f in RESULTS_DIR.glob("*_p*_c*.json"):
        d = json.load(open(f))
        if isinstance(d, dict) and "config_name" in d:
            recs.append(d)
    df = pd.DataFrame(recs)

    quality = {}
    qf = RESULTS_DIR / "quality_results.json"
    if qf.exists():
        quality = json.load(open(qf))

    rows = []
    for cfg in CONFIGS:
        d = df[df.config_name == cfg]
        if d.empty:
            continue
        row = {"Config": cfg, "Weights(GiB)": weights_gib(cfg)}
        p1k = d[d.prompt_len == 1024]
        for c in [1, 8, 32]:
            sub = p1k[p1k.concurrency == c]
            if not sub.empty:
                row[f"C={c} tok/s"] = round(sub.output_throughput.iloc[0], 1)
        ttft = p1k[p1k.concurrency == 1]
        if not ttft.empty:
            row["P50 TTFT@1K(ms)"] = round(ttft.ttft_median_ms.iloc[0], 1)
        tpot = p1k[p1k.concurrency == 32]
        if not tpot.empty:
            row["P99 TPOT@C32(ms)"] = round(tpot.tpot_p99_ms.iloc[0], 2)
        q = quality.get(cfg)
        if q:
            row["PPL"] = q.get("ppl")
            wr = q.get("golden_winrate")
            row["Golden"] = f"{wr:.0%}" if wr is not None else "ref"
        rows.append(row)

    sdf = pd.DataFrame(rows)
    print(sdf.to_string(index=False))
    sdf.to_csv(RESULTS_DIR / "summary_table_full.csv", index=False)


if __name__ == "__main__":
    main()
