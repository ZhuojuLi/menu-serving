#!/bin/bash
# 质量评测驱动：5 个配置逐个在容器里跑 quality_vllm.py（单进程单配置）
# 顺序：BF16 必须先跑（生成 golden 参考）
# 用法：CKPT_DIR=/path/to/checkpoints GPU=0 bash run_quality.sh
set -e

IMAGE="${IMAGE:-vllm/vllm-openai:v0.23.0}"
EXP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-$EXP_DIR/checkpoints}"
GPU="${GPU:-0}"

for CFG in BF16 GPTQ-INT8 GPTQ-INT4 AWQ-INT4 AutoRound-INT4; do
  echo "===== 质量评测: $CFG ====="
  docker run --rm \
    --gpus "\"device=$GPU\"" --network host \
    -v "$EXP_DIR:$EXP_DIR" \
    -v "$CKPT_DIR:$CKPT_DIR:ro" \
    -e HF_HUB_OFFLINE=1 \
    -e EXP_DIR="$EXP_DIR" \
    -e CKPT_DIR="$CKPT_DIR" \
    --entrypoint python3 \
    "$IMAGE" \
    "$EXP_DIR/scripts/quality_vllm.py" --config "$CFG"
done

echo "===== 全部完成 ====="
cat "$EXP_DIR/results/quality_results.json"
