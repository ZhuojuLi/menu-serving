#!/bin/bash
# 主压测脚本：45 runs = 5 配置 × 9 workload（prompt 128/1024/4096 × concurrency 1/8/32）
# 用法：CKPT_DIR=/path/to/checkpoints GPU=0 bash run_bench.sh
# 输出：../results/<CONFIG>_p<P>_c<C>.json + logs/
set -e

# ===== CONFIG（按需修改）=====
IMAGE="${IMAGE:-vllm/vllm-openai:v0.23.0}"   # 任意 vLLM 0.23.x 镜像
CKPT_DIR="${CKPT_DIR:-$(cd "$(dirname "$0")/.." && pwd)/checkpoints}"
RESULTS_DIR="$(cd "$(dirname "$0")/.." && pwd)/results"
LOG_DIR="$RESULTS_DIR/logs"
GPU="${GPU:-0}"
VLLM_PORT=8765
# =============================

mkdir -p "$RESULTS_DIR" "$LOG_DIR"

MAX_MODEL_LEN=8192
GPU_MEM_UTIL=0.90
SEED=42
NUM_PROMPTS=256
OUTPUT_LEN=256

declare -A CONFIGS
CONFIGS["BF16"]="$CKPT_DIR/Qwen2.5-7B-Instruct"
CONFIGS["GPTQ-INT8"]="$CKPT_DIR/Qwen2.5-7B-Instruct-GPTQ-Int8"
CONFIGS["GPTQ-INT4"]="$CKPT_DIR/Qwen2.5-7B-Instruct-GPTQ-Int4"
CONFIGS["AWQ-INT4"]="$CKPT_DIR/Qwen2.5-7B-Instruct-AWQ-Int4"
CONFIGS["AutoRound-INT4"]="$CKPT_DIR/Qwen2.5-7B-Instruct-AutoRound-Int4"

PROMPT_LENS=(128 1024 4096)
CONCURRENCIES=(1 8 32)
CONTAINER_NAME="quant-vllm-server"

wait_for_server() {
  echo -n "等待 vLLM server 就绪..."
  for i in $(seq 1 360); do   # 30 min：网络存储上模型加载可能很慢
    if curl -s "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1; then
      echo " OK (${i}×5s)"; return 0
    fi
    sleep 5
  done
  echo " TIMEOUT"; return 1
}

kill_server() {
  docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
  sleep 3
}

start_server() {
  local model_path="$1"; local quant_extra="$2"
  kill_server
  docker run -d --name "$CONTAINER_NAME" \
    --gpus "\"device=$GPU\"" --network host \
    --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" \
    "$IMAGE" \
    -m vllm.entrypoints.openai.api_server \
      --model "$model_path" --port $VLLM_PORT \
      --max-model-len $MAX_MODEL_LEN \
      --gpu-memory-utilization $GPU_MEM_UTIL \
      --seed $SEED --trust-remote-code \
      $quant_extra
  docker logs -f "$CONTAINER_NAME" >> "$LOG_DIR/${CONFIG_NAME}_server.log" 2>&1 &
  wait_for_server
  # ★ 关键检查：确认走了预期 kernel（本实验最大的坑，见 README Unexpected Result #1）
  docker logs "$CONTAINER_NAME" 2>&1 | grep -iE "kernel|quantization" | tail -3 || true
}

run_bench() {
  local model_path="$1" input_len="$2" concurrency="$3" result_file="$4"
  local raw_out
  raw_out=$(docker run --rm \
    --gpus "\"device=$GPU\"" --network host \
    --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" \
    "$IMAGE" \
    -m vllm.entrypoints.cli.main bench serve \
      --model "$model_path" --tokenizer "$model_path" \
      --base-url "http://localhost:$VLLM_PORT" \
      --dataset-name random \
      --random-input-len "$input_len" --random-output-len "$OUTPUT_LEN" \
      --num-prompts "$NUM_PROMPTS" --max-concurrency "$concurrency" \
      --seed "$SEED" 2>&1)
  echo "$raw_out"
  python3 - "$raw_out" <<'PYEOF' > /dev/null
import re, json, sys, os
raw = sys.argv[1]
def grab(p, t):
    m = re.search(p, t); return float(m.group(1)) if m else None
data = {
    "config_name": os.environ["CONFIG_NAME"],
    "prompt_len": int(os.environ["INPUT_LEN"]),
    "concurrency": int(os.environ["CONCURRENCY"]),
    "output_len": 256,
    "output_throughput": grab(r"Output token throughput \(tok/s\):\s+([\d.]+)", raw),
    "total_token_throughput": grab(r"Total token throughput \(tok/s\):\s+([\d.]+)", raw),
    "benchmark_duration_s": grab(r"Benchmark duration \(s\):\s+([\d.]+)", raw),
    "ttft_mean_ms": grab(r"Mean TTFT \(ms\):\s+([\d.]+)", raw),
    "ttft_median_ms": grab(r"Median TTFT \(ms\):\s+([\d.]+)", raw),
    "ttft_p99_ms": grab(r"P99 TTFT \(ms\):\s+([\d.]+)", raw),
    "tpot_mean_ms": grab(r"Mean TPOT \(ms\):\s+([\d.]+)", raw),
    "tpot_p99_ms": grab(r"P99 TPOT \(ms\):\s+([\d.]+)", raw),
}
# 合理性检查：失败连接会写出 duration≈0 的假数据
assert data["benchmark_duration_s"] and data["benchmark_duration_s"] > 1, "bench 失败，结果无效"
json.dump(data, open(os.environ["RESULT_FILE"], "w"), indent=2)
PYEOF
}

TOTAL=0
for CONFIG_NAME in "BF16" "GPTQ-INT8" "GPTQ-INT4" "AWQ-INT4" "AutoRound-INT4"; do
  MODEL_PATH="${CONFIGS[$CONFIG_NAME]}"
  [ -d "$MODEL_PATH" ] || { echo "SKIP $CONFIG_NAME: 不存在"; continue; }
  echo "===== 配置: $CONFIG_NAME ====="
  case "$CONFIG_NAME" in
    GPTQ-INT8|GPTQ-INT4|AutoRound-INT4) QUANT_ARG="--quantization gptq" ;;
    # ★ 教训：不要显式 --quantization awq（强制 naive kernel，慢 9 倍）。
    #   用 awq_marlin 或不指定让 vLLM 自选；AWQ 要求 fp16。
    AWQ-INT4)                            QUANT_ARG="--quantization awq_marlin --dtype float16" ;;
    *)                                   QUANT_ARG="" ;;
  esac
  start_server "$MODEL_PATH" "$QUANT_ARG"

  # Warmup（丢弃）
  docker run --rm --gpus "\"device=$GPU\"" --network host --entrypoint python3 \
    -v "$CKPT_DIR:$CKPT_DIR:ro" "$IMAGE" \
    -m vllm.entrypoints.cli.main bench serve \
      --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
      --base-url "http://localhost:$VLLM_PORT" \
      --dataset-name random --random-input-len 512 --random-output-len 128 \
      --num-prompts 32 --max-concurrency 4 --seed "$SEED" >/dev/null 2>&1 || true

  for PROMPT_LEN in "${PROMPT_LENS[@]}"; do
    for CONCURRENCY in "${CONCURRENCIES[@]}"; do
      RUN_ID="${CONFIG_NAME}_p${PROMPT_LEN}_c${CONCURRENCY}"
      RESULT_FILE="$RESULTS_DIR/${RUN_ID}.json"
      if [ -f "$RESULT_FILE" ]; then echo "SKIP: $RUN_ID"; TOTAL=$((TOTAL+1)); continue; fi
      echo "--- $RUN_ID ---"
      export CONFIG_NAME INPUT_LEN=$PROMPT_LEN CONCURRENCY RESULT_FILE
      run_bench "$MODEL_PATH" "$PROMPT_LEN" "$CONCURRENCY" "$RESULT_FILE" 2>&1 | tee "$LOG_DIR/${RUN_ID}.log"
      TOTAL=$((TOTAL+1)); echo "  完成 #$TOTAL / 45"
    done
  done
  kill_server
done
echo "===== 全部完成：$TOTAL runs ====="
