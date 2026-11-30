#!/usr/bin/env python3
"""
画图：fig1 decode tok/s vs concurrency；fig2 TTFT vs prompt length；fig3 理论 vs 实测（kernel 效率）
用法: python3 plot.py   # 读 ../results/*.json，写 ../figures/
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

CONFIGS = ["BF16", "GPTQ-INT8", "GPTQ-INT4", "AWQ-INT4", "AWQ-Marlin", "AutoRound-INT4"]
COLORS  = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#F06292", "#9C27B0"]
MARKERS = ["o", "s", "^", "D", "d", "v"]

A100_BW_GBs = 2039
PARAM_COUNT = 7.6e9
THEORY = {
    "BF16":           A100_BW_GBs / (PARAM_COUNT * 2   / 1e9),
    "GPTQ-INT8":      A100_BW_GBs / (PARAM_COUNT * 1   / 1e9),
    "GPTQ-INT4":      A100_BW_GBs / (PARAM_COUNT * 0.5 / 1e9),
    "AWQ-INT4":       A100_BW_GBs / (PARAM_COUNT * 0.5 / 1e9),
    "AWQ-Marlin":     A100_BW_GBs / (PARAM_COUNT * 0.5 / 1e9),
    "AutoRound-INT4": A100_BW_GBs / (PARAM_COUNT * 0.5 / 1e9),
}


def load_results():
    recs = []
    for f in RESULTS_DIR.glob("*_p*_c*.json"):
        try:
            d = json.load(open(f))
            if isinstance(d, dict) and "config_name" in d:
                recs.append(d)
        except Exception:
            pass
    return pd.DataFrame(recs)


def main():
    df = load_results()
    col = "output_throughput"

    # fig1: tok/s vs concurrency (prompt=1024)
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, cfg in enumerate(CONFIGS):
        d = df[(df.config_name == cfg) & (df.prompt_len == 1024)].sort_values("concurrency")
        if not d.empty:
            ax.plot(d.concurrency, d[col], color=COLORS[i], marker=MARKERS[i], label=cfg, linewidth=2)
    ax.set_xlabel("Concurrency"); ax.set_ylabel("Output Tokens/s")
    ax.set_title("Decode Throughput vs Concurrency (prompt=1024, output=256)")
    ax.set_xticks([1, 8, 32]); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig1_throughput_vs_concurrency.png", dpi=150); plt.close()

    # fig2: TTFT vs prompt length (concurrency=1)
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, cfg in enumerate(CONFIGS):
        d = df[(df.config_name == cfg) & (df.concurrency == 1)].sort_values("prompt_len")
        if not d.empty:
            ax.plot(d.prompt_len, d.ttft_mean_ms, color=COLORS[i], marker=MARKERS[i], label=cfg, linewidth=2)
    ax.set_xlabel("Prompt Length (tokens)"); ax.set_ylabel("Mean TTFT (ms)")
    ax.set_title("TTFT vs Prompt Length (concurrency=1, output=256)")
    ax.set_xticks([128, 1024, 4096]); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig2_ttft_vs_prompt_len.png", dpi=150); plt.close()

    # fig3: 理论 vs 实测 (batch=1, prompt=128) + kernel 效率
    sub = df[(df.concurrency == 1) & (df.prompt_len == 128)]
    cfgs, theory, actual, eff = [], [], [], []
    for cfg in CONFIGS:
        row = sub[sub.config_name == cfg]
        if not row.empty:
            cfgs.append(cfg); theory.append(THEORY[cfg])
            actual.append(row[col].iloc[0]); eff.append(row[col].iloc[0] / THEORY[cfg] * 100)
    x = np.arange(len(cfgs)); w = 0.35
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x - w/2, theory, w, label="理论上限", color="#90CAF9")
    ax.bar(x + w/2, actual, w, label="实测", color="#1976D2")
    for xi, a, e in zip(x, actual, eff):
        ax.text(xi + w/2, a * 1.02, f"{e:.0f}%", ha="center", va="bottom", color="#E53935")
    ax.set_ylabel("Tokens/s"); ax.set_title("理论上限 vs 实测 (batch=1, prompt=128)，数字=kernel 效率%")
    ax.set_xticks(x); ax.set_xticklabels(cfgs, rotation=15)
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig3_theory_vs_actual.png", dpi=150); plt.close()

    print("fig1-3 保存到", FIG_DIR)
    for c, e in zip(cfgs, eff):
        print(f"  {c:<16} kernel 效率 {e:.1f}%")


if __name__ == "__main__":
    main()
