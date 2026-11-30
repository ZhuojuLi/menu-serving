#!/bin/bash
# Unexpected Result #2 验证：prefix caching 对横向对比的污染
# 背景：vLLM bench 的 random dataset + 固定 seed → 同一配置内各 run 的 prompt 完全相同；
#       prefix caching 默认开启 → 后跑的 run 吃先跑的留下的 KV cache；
#       INT4 权重小 → KV 池大 → 装得下全部重复负载全命中；BF16 装不下 → LRU 抖动。
# 本脚本对 BF16 / GPTQ-INT4 各跑一次 p4096_c32，显式 --no-enable-prefix-caching。
# 预期：两者 duration 回到同一量级（都 prefill 计算受限，INT4 甚至略慢）。
# 用法：CKPT_DIR=/path/to/checkpoints GPU=0 bash prefixcache_ab.sh
set -e

IMAGE="${IMAGE:-vllm/vllm-openai:v0.23.0}"
CKPT_DIR="${CKPT_DIR:-$(cd "$(dirname "$0")/.." && pwd)/checkpoints}"
GPU="${GPU:-0}"
VLLM_PORT=8767

run_one() {
  local NAME="$1" MODEL_PATH="$2" QUANT_ARG="$3"
  echo "===== $NAME (prefix caching OFF) ====="
  docker rm -f quant-nopc 2>/dev/null || true; sleep 2
  docker run -d --name quant-nopc \
    --gpus "\"device=$GPU\"" --network host \
    --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" \
    "$IMAGE" \
    -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_PATH" --port $VLLM_PORT \
      --max-model-len 8192 --gpu-memory-utilization 0.90 \
      --seed 42 --trust-remote-code \
      --no-enable-prefix-caching \
      $QUANT_ARG

  for i in $(seq 1 360); do
    curl -s "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1 && break; sleep 5
  done

  # warmup
  docker run --rm --gpus "\"device=$GPU\"" --network host --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" "$IMAGE" \
    -m vllm.entrypoints.cli.main bench serve \
      --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
      --base-url "http://localhost:$VLLM_PORT" \
      --dataset-name random --random-input-len 512 --random-output-len 128 \
      --num-prompts 32 --max-concurrency 4 --seed 42 >/dev/null 2>&1 || true

  docker run --rm --gpus "\"device=$GPU\"" --network host --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" "$IMAGE" \
    -m vllm.entrypoints.cli.main bench serve \
      --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
      --base-url "http://localhost:$VLLM_PORT" \
      --dataset-name random --random-input-len 4096 --random-output-len 256 \
      --num-prompts 256 --max-concurrency 32 --seed 42 \
    2>&1 | grep -E "Benchmark duration|Output token throughput|Mean TTFT|P99 TTFT" \
    | sed "s/^/[$NAME-NoPC] /"
  docker rm -f quant-nopc >/dev/null 2>&1 || true
}

run_one "BF16"      "$CKPT_DIR/Qwen2.5-7B-Instruct"           ""
run_one "GPTQ-INT4" "$CKPT_DIR/Qwen2.5-7B-Instruct-GPTQ-Int4" "--quantization gptq"
