#!/bin/bash
# Unexpected Result #1 验证：AWQ naive kernel vs awq_marlin（只改 kernel 一个变量）
# 背景：显式 --quantization awq 强制 naive kernel（C=1 仅 21 tok/s）；
#       同 ckpt 换 awq_marlin 后恢复 ~193 tok/s，与 GPTQ-INT4 逐点重合。
# 用法：CKPT_DIR=/path/to/checkpoints GPU=0 bash awq_marlin_ab.sh
set -e

IMAGE="${IMAGE:-vllm/vllm-openai:v0.23.0}"
CKPT_DIR="${CKPT_DIR:-$(cd "$(dirname "$0")/.." && pwd)/checkpoints}"
RESULTS_DIR="$(cd "$(dirname "$0")/.." && pwd)/results"
GPU="${GPU:-0}"
VLLM_PORT=8766
MODEL_PATH="$CKPT_DIR/Qwen2.5-7B-Instruct-AWQ-Int4"

mkdir -p "$RESULTS_DIR/logs"

# 对同一个 ckpt 分别用两种 kernel 起服务、跑同一组 workload
for MODE in "awq" "awq_marlin"; do
  TAG="AWQ-${MODE}"
  echo "===== $TAG ====="
  docker rm -f quant-awq-ab 2>/dev/null || true; sleep 2
  docker run -d --name quant-awq-ab \
    --gpus "\"device=$GPU\"" --network host \
    --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" \
    "$IMAGE" \
    -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_PATH" --port $VLLM_PORT \
      --max-model-len 8192 --gpu-memory-utilization 0.90 \
      --seed 42 --trust-remote-code \
      --quantization "$MODE" --dtype float16

  for i in $(seq 1 360); do
    curl -s "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1 && break; sleep 5
  done
  # 确认 kernel 选择（日志里应看到对应 backend）
  docker logs quant-awq-ab 2>&1 | grep -iE "marlin|awq" | grep -i kernel | head -2

  for P in 128 1024 4096; do
    for C in 1 8 32; do
      docker run --rm --gpus "\"device=$GPU\"" --network host --entrypoint python3 \
        -v "$CKPT_DIR:$CKPT_DIR:ro" "$IMAGE" \
        -m vllm.entrypoints.cli.main bench serve \
          --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
          --base-url "http://localhost:$VLLM_PORT" \
          --dataset-name random --random-input-len $P --random-output-len 256 \
          --num-prompts 256 --max-concurrency $C --seed 42 \
        2>&1 | grep -E "Output token throughput|Benchmark duration" \
        | sed "s/^/[${TAG}_p${P}_c${C}] /"
    done
  done
  docker rm -f quant-awq-ab >/dev/null 2>&1 || true
done
