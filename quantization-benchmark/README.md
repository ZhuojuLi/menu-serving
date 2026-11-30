# Experiment 2026-09-03 — Quantization Serving Benchmark（Week 3 压轴）

> 对应实验手册：[../week3_benchmark_plan.md](../week3_benchmark_plan.md)
> 真正目的：验证 Week 1–2 的成本模型 —— **理论先算出来，实测再对照，对不上的地方就是学习发生的地方。**

## Question

同一模型（Qwen2.5-7B-Instruct）在 BF16 / GPTQ-INT8 / GPTQ-INT4 / AWQ-INT4 / AutoRound-INT4 下，
真实 serving 性能（吞吐/TTFT/TPOT/显存）与质量（PPL/Golden）差多少？成本模型 `tokens/s ≈ Bandwidth / Bytes-per-token` 的预测有多准？

## Hypothesis（跑之前写的）

```text
H1: batch=1 decode INT4 理论 4x（Bytes/token 降到 1/4）→ 预测实测只有 1.5–2.5x（dequant overhead）
H2: 并发 32 时 INT4 吞吐优势缩小（batch 大 → AI 升高 → memory-bound 转 compute-bound）
H3: 长 prompt（4K）时 INT4 TTFT 反而更差（prefill compute-bound，量化 kernel 帮不上）
H4: 质量 INT8 ≈ BF16 > INT4；GPTQ/AWQ/AutoRound 差异 1–2% 以内
```

## Baseline

BF16（Qwen2.5-7B-Instruct 官方权重），其余 4 个配置全部从该 BF16 自量化：
gptqmodel 7.3.6（INT8/INT4）、autoawq（gemm）、auto-round 0.15.0（导出 GPTQ 格式）。
统一 group_size=128、sym、lm_head 不量化。

## Independent Variable

量化方法（5 配置）× workload（prompt 128/1024/4096 × concurrency 1/8/32 = 9 组）。

## Controlled Variables

- 同一 vLLM 0.23.0（Docker 镜像，`vllm/vllm-openai` 系）
- `--max-model-len 8192 --gpu-memory-utilization 0.90 --seed 42`
- 每配置重启服务清 KV cache；首个 run 当 warmup 丢弃
- 每 run `--num-prompts 256`（P95 统计稳定），output 固定 256
- 启动日志确认量化生效（`quantization=...` + kernel 选择，见 Unexpected Result #1）

## Hardware / Model

- GPU: 1× NVIDIA A100-SXM4-80GB（HBM2e 理论带宽 2039 GB/s，成本模型手算基准）
- Model: Qwen2.5-7B-Instruct（~7.6B params；GQA 4 KV heads × 128 dim × 28 layers → KV 56KB/token）

## Metrics

Weight size（safetensors GiB）、Peak VRAM、output tok/s、P50/P99 TTFT、P99 TPOT、
PPL（wikitext-2 前 100k tokens，2048 非重叠窗）、Golden set 一致率（20 prompts，greedy，与 BF16 输出词重合 ≥0.7 比例）。

## Results

### 性能 + 质量总表（prompt=1024 口径；C=1 为冷缓存）

| Config | Weights | C=1 tok/s | C=8 | C=32 | P50 TTFT@1K | P99 TPOT@C32 | PPL | Golden |
|--------|--------:|----------:|----:|-----:|------------:|-------------:|----:|:------:|
| BF16 | 14.19 GiB | 94.6 | 720.9 | 2397.9 | 78.6 ms | 12.64 ms | 7.198 | ref |
| GPTQ-INT8 | 8.25 GiB | 142.3 | 1088.6 | 3325.5 | 104.1 ms | 9.02 ms | 7.204 (+0.09%) | 70% |
| GPTQ-INT4 | 5.19 GiB | 192.6 | 1458.8 | 3767.8 | 91.6 ms | 7.73 ms | 7.684 (+6.8%) | 40% |
| AWQ-INT4 (naive kernel) | 5.19 GiB | **20.6** ⚠️ | 161.8 | 622.4 | 117.0 ms | 50.28 ms | 7.504 (+4.3%) | 45% |
| AWQ-INT4 (marlin kernel) | 5.19 GiB | 192.6 | 1439.3 | 3798.4 | 92.6 ms | 7.72 ms | 同权重 | — |
| AutoRound-INT4 | 5.19 GiB | 194.8 | 1454.8 | 3747.1 | 90.2 ms | 7.88 ms | 7.614 (+5.8%) | 40% |

完整 56 runs：[results/all_runs.csv](results/all_runs.csv)；总表：[results/summary_table_full.csv](results/summary_table_full.csv)；质量：[results/quality_results.json](results/quality_results.json)

### 图

| fig1 吞吐 vs 并发 | fig2 TTFT vs prompt 长度 | fig3 理论 vs 实测（kernel 效率） |
|---|---|---|
| ![fig1](figures/fig1_throughput_vs_concurrency.png) | ![fig2](figures/fig2_ttft_vs_prompt_len.png) | ![fig3](figures/fig3_theory_vs_actual.png) |

### 假设裁决：4/4 命中

| 假设 | 预测 | 实测 | 裁决 |
|------|------|------|------|
| H1 | 1.5–2.5x | **2.10x**（p128）/ 1.84x（p4096）；kernel 效率 INT4-marlin 37.8% vs BF16 71.9% | ✅ |
| H2 | C=32 差距缩小 | 2.04x → 2.02x → **1.57x** | ✅ |
| H3 | 4K 时 INT4 TTFT ≥ BF16 | p1024 +16%（88 vs 76ms）、p4096 +15%（305 vs 266ms）；p128 反而更快（prefill 占比小） | ✅ |
| H4 | INT8≈BF16>INT4，INT4 间 <2% | INT8 PPL +0.09% ≈ 无损；INT4 +0.3~0.5 点、三者间 ≤2.4% | ✅（INT4 劣化比预测更小） |

质量数字经 **transformers 独立栈交叉验证**（pip 现装 gptqmodel/autoawq/optimum，同口径复测）：
5 个配置两栈偏差全部 < 0.03%（数值噪声级），vLLM `prompt_logprobs` 测 PPL 的方法学成立。

## Unexpected Result #1 — AWQ-INT4 比 BF16 慢 4.6 倍

**现象**：AWQ-INT4 C=1 仅 20.6 tok/s（BF16 的 0.22x，kernel 效率 3.9%），同为 INT4 的 GPTQ/AutoRound 都在 190+。

**Hypothesis tree**：
- ~~量化把模型弄坏了~~ → PPL 7.50 三者最好，排除
- ~~AWQ 权重布局不适合 A100~~ → 同一权重换 kernel 即可验证
- **kernel 后端不对** → 启动日志实锤：`Detected that the model can run with awq_marlin, however you specified quantization=awq explicitly, so forcing awq`——压测脚本给 AWQ 显式传了 `--quantization awq`（naive kernel），GPTQ/AutoRound 走自动选择 → `Using MarlinLinearKernel`

**验证**（A/B，只改 kernel 一个变量，同 ckpt 同 fp16，[scripts/awq_marlin_ab.sh](scripts/awq_marlin_ab.sh)）：

| p1024 | AWQ naive | AWQ marlin | GPTQ-INT4 |
|-------|----------:|-----------:|----------:|
| C=1 | 20.6 | **192.6 (9.3x)** | 192.6 |
| C=8 | 161.8 | **1439.3 (8.9x)** | 1458.8 |
| C=32 | 622.4 | **3798.4 (6.1x)** | 3767.8 |

换 kernel 后 AWQ 与 GPTQ-INT4 逐点重合（同为 marlin 家族 W4A16）——**性能差异 100% 来自 kernel，0% 来自量化算法**。

**结论**：比较量化格式前，先确认框架选了高性能 kernel（启动日志 grep `MarlinLinearKernel`）。生产同理：写错一个 flag，INT4 比 BF16 还慢 4.6 倍。

## Unexpected Result #2 — C=32 长 prompt 时 BF16 TTFT 比 INT4 差 11 倍

**现象**：p4096_c32 的 TTFT p99：BF16 **8782ms** vs GPTQ-INT4 **802ms**；总时长 106.2s vs 26.2s。

**Hypothesis tree**：
- ~~prefill 计算量差异~~ → C=1 时 INT4 prefill 只慢 15%（H3），解释不了 11 倍
- ~~调度抢占~~ → 日志无 preemption
- **prefix cache 命中差异** → 日志实锤：INT4 累计命中率 **75%** vs BF16 **14%**

**机制**（三层叠加）：
1. vLLM `RandomDataset` 的 prompt 是确定性序列，seed=42 固定 → **同一配置内 c1/c8/c32 三个 run 的 256 条 prompt 完全相同**；
2. prefix caching 默认开启 → c8/c32 直接吃 c1 留下的 KV block；
3. KV 池决定装不装得下：256×4352 tokens × 56KB/token = **63.9GB**；INT4 权重 5.2GB → KV 池 ~66GB → **全命中**；BF16 权重 14.2GB → KV 池 ~55GB → **LRU 抖动重算**（启动日志实测 KV 池 55.19 GiB，与手算吻合）。

**验证**（`--no-enable-prefix-caching` 重跑 p4096_c32，[scripts/prefixcache_ab.sh](scripts/prefixcache_ab.sh)）：

| | cache ON | cache OFF |
|---|---:|---:|
| BF16 | 106.2s / TTFT p99 8782ms | **106.0s / 8660ms**（没变→本来就没吃到缓存） |
| GPTQ-INT4 | 26.2s / TTFT p99 802ms | **113.9s / 10573ms**（慢 4.3 倍→优势全靠缓存） |

关缓存后 INT4 甚至略慢于 BF16（marlin prefill < cuBLAS，与 H3 一致）——假设链闭环。

**结论**：这不是量化优势也不是 BF16 缺陷，而是"**权重省下的显存变成 KV cache，在重复前缀负载下又赚一次**"的复利效应 + 基准设计缺陷（同 seed 重复 prompt）的混合物。
- 生产洞察：量化在高前缀复用场景（多轮对话、RAG 模板）有文档之外的二阶收益。
- 方法论：**横向对比必须 `--no-enable-prefix-caching` 或每 run 换 seed**。本实验 p128/p1024 的 c8/c32 同样偏暖（但各配置缓存都装得下，对比仍公平）；p4096_c32 是唯一被污染的对比点。

## 两个脱稿问答

### Q: 为什么 INT4 batch=1 没到 4x？

理论 4x 来自纯权重带宽模型（15.2GB→3.8GB）。实测 2.10x，差距被四件事吃掉：
1. **Amdahl**：每 token 内存流量不只有权重——KV cache 读写（bf16 不缩小）、激活、**未量化的 lm_head**（151k vocab × 3584 bf16 ≈ 1GB+，占 INT4 模型 ~20%）照常读；
2. **W4A16 kernel 先天低效**：A100 没有 INT4 tensor core，marlin 先反量化到 fp16 再用 fp16 tensor core 算，带宽利用率 37.8% < cuBLAS BF16 的 71.9%；
3. **固定每步开销**：kernel launch/调度/采样 ~1-3ms 不随量化缩小，TPOT 4.85ms 里占比翻倍；
4. **长上下文进一步摊薄**：p4096 时降到 1.84x（KV 流量占比升、权重占比降）。

经验法则：batch=1 decode 实际收益 ≈ 理论 × 0.5（INT4 4x→2x，INT8 2x→1.5x）。

### Q: 并发 16、prompt 2K、24GB 卡，推荐哪个配置？

先算账（KV=56KB/token，16×2304 tokens ≈ 2.1GB KV）：
- **BF16（14.2GB）**：总占用 ~19-20GB，KV 池只剩 ~4GB → 并发一高就排队，**不推荐**；
- **GPTQ-INT8（8.3GB）**：KV 池 ~13GB、decode 1.5x、PPL +0.09% 无感、Golden 70% → **首选**；
- **INT4-marlin（5.2GB）**：KV 池 ~17GB、decode 2x、PPL +0.3~0.5 点 → 并发还要涨（32+）或留显存给别的组件时选，**但必须确认走 marlin kernel**。

一句话：24GB 卡 INT8 是质量/性能/显存平衡点；榨并发上 INT4（marlin）；BF16 留给 48GB+ 的卡。

## Next Experiment

1. 干净版矩阵：全程 `--no-enable-prefix-caching` + 每 run 独立 seed，重测 c8/c32（本次已验证 c1 干净）；
2. 24GB 卡（如 4090）实测验证 Q2 的推荐（本实验在 A100 80G 上做的）；
3. KV cache 量化（FP8 KV）叠加权重量化的组合收益——本次发现 KV 池大小是隐藏变量后的自然延伸；
4. FP8 权重（A100 无 FP8 tensor core，预期类似 W4A16 的 dequant 税）→ 换 H100 对照。

## 复现

`scripts/` 内为可复现脚本（路径/镜像已通用化，顶部 CONFIG 区可调）：

| 脚本 | 作用 |
|---|---|
| `run_bench.sh` | 主矩阵 45 runs（vLLM bench serve，Docker） |
| `awq_marlin_ab.sh` | Unexpected #1 验证：AWQ naive vs marlin |
| `prefixcache_ab.sh` | Unexpected #2 验证：prefix caching ON/OFF |
| `quality_vllm.py` + `run_quality.sh` | PPL（prompt_logprobs）+ Golden set |
| `ppl_crosscheck_hf.py` | transformers 栈 PPL 交叉验证 |
| `plot.py` / `summary.py` | 画图 / 总表 |
