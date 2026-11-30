# menu-serving

20 GiB 显存预算下的多语种菜单视觉翻译服务（PP-OCRv6 + 7B LoRA/AutoRound INT4 + vLLM 单进程 + 像素级回填自愈架构），以及配套的 **Qwen2.5-7B 5 配置 × 9 Workload 量化推理全矩阵基准**。

> 主页与完整演进主线：[zhuojuli.github.io](https://zhuojuli.github.io/)

---

## 为什么做这个项目

在 20 GiB 共享显存约束下同时运行多语种高分辨率 OCR（ONNX Runtime GPU）与 7B 翻译大模型（vLLM），真实瓶颈往往不在单个模型精度，而在**显存碎片、引擎进程架构、kernel 选择与渲染回填边界**：

- **单变量归因拆分收益**：在固定评测口径下将系统/渲染改造与模型升级分开验证（`v1.9.1 62.63 → v3.0 64.40 (+1.77 工程与渲染) → v3.1 66.00 (+1.60 模型)`）。
- **显存碎片与进程崩溃根因修复**：定位 ORT BFCArena 混合尺寸碎片楔死与 vLLM V1 子进程显存累加死亡，收敛 `>2048` 图像为 `2560×2560` 单一大尺寸类 + `VLLM_ENABLE_V1_MULTIPROCESSING=0` + 多级 OOM 自愈降级链，**1G arena 极端压测 `90/90` 无未捕获异常**。
- **反直觉量化 Serving 基准**：5 配置 × 9 workload（56 runs，双栈 PPL 交叉校验偏差 `<0.03%`）实锤两条生产陷阱——**同 AWQ 权重 naive kernel 比 marlin 慢 `9.3×`**；**固定 seed 下 prefix cache 导致 BF16 TTFT 反比 INT4 慢 `11×` 的基准污染**。

---

## 系统架构（20G 单卡服务）

```mermaid
flowchart LR
    IMG[多语种菜单图片] --> OCR[PP-OCRv6 ONNX<br/>≤2048 原生 / >2048 Pad 2560²<br/>5G BFCArena + OOM 自愈链]
    OCR --> SPLIT[price_preserve.py<br/>价格/纯数字隔离保护]
    SPLIT --> LLM[vLLM 单进程 + CUDA Graph<br/>7B LoRA + AutoRound INT4 ~4.4G<br/>单行失败隔离]
    SPLIT --> RENDER[inpaint.py + render.py<br/>背景修复 · 字色还原 · 字号测量缓存]
    LLM --> RENDER
    RENDER --> OUT[中文回填菜单图 + 异步任务状态]
```

### 关键工程模块

| 模块 | 职责与核心机制 |
|---|---|
| `src/menu_translate/ocr_paddle.py` | 多语种检测/识别、自适应放大重试、`2560²` 右下补边尺寸收敛（零坐标偏移）、ORT BFCArena `kNextPowerOfTwo` 预算、OOM 重建引擎自愈链与递归活锁保护 |
| `src/menu_translate/translator_hymt2.py` | vLLM V1 进程内加载（`VLLM_ENABLE_V1_MULTIPROCESSING=0`）、CUDA Graph 与 `EngineDeadError` 进程内单次自愈重建 |
| `src/menu_translate/price_preserve.py` | 显式价格与纯数字列剥离保护（避免翻译破坏原价与货币符号，同时保留 `FRENCH 75` 等菜名内数字） |
| `src/menu_translate/pipeline.py` | 逐行翻译与单行异常隔离（`_translate_resilient`）、任务级显存与内存回收 |
| `src/menu_translate/inpaint.py` & `render.py` | LaMa/bgfill 背景修复、文字前景取色还原、FreeType 字号测量缓存与快速换行排版 |
| `stress/stress_ocr.py` & `stress/e2e_drive.py` | 混合尺寸 1G 极限 OOM 压测脚本与串行 HTTP E2E 压测驱动 |
| `scripts/merge_and_quantize.py` | LoRA 合并与 AutoRound INT4 导出脚本 |

---

## 量化推理全矩阵基准（`quantization-benchmark/`）

在单卡 A100-SXM4-80GB + vLLM 0.23.0 上对 **Qwen2.5-7B-Instruct** 的 5 种精度配置（BF16 / GPTQ-INT8 / GPTQ-INT4 / AWQ-INT4 / AutoRound-INT4）与 9 组 workload（`prompt 128/1024/4096 × concurrency 1/8/32`）完成全矩阵压测与双栈 PPL 核验。完整方法、原始 CSV 与复现脚本见 [quantization-benchmark/README.md](quantization-benchmark/README.md)。

### 核心汇总（`prompt=1024`，`C=1` 冷缓存）

| Config | Weights | C=1 tok/s | C=8 tok/s | C=32 tok/s | P50 TTFT@1K | P99 TPOT@C32 | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 14.19 GiB | 94.6 | 720.9 | 2397.9 | 78.6 ms | 12.64 ms | 7.198 |
| GPTQ-INT8 | 8.25 GiB | 142.3 | 1088.6 | 3325.5 | 104.1 ms | 9.02 ms | 7.204 (+0.09%) |
| GPTQ-INT4 | 5.19 GiB | 192.6 | 1458.8 | 3767.8 | 91.6 ms | 7.73 ms | 7.684 (+6.8%) |
| AWQ-INT4 (`naive`) | 5.19 GiB | **20.6** | 161.8 | 622.4 | 117.0 ms | 50.28 ms | 7.504 (+4.3%) |
| AWQ-INT4 (`marlin`) | 5.19 GiB | **192.6 (9.3×)** | **1439.3** | **3798.4** | 92.6 ms | 7.72 ms | 同权重 |
| AutoRound-INT4 | 5.19 GiB | 194.8 | 1454.8 | 3747.1 | 90.2 ms | 7.88 ms | 7.614 (+5.8%) |

### 实测图表

| 吞吐 vs 并发 | TTFT vs Prompt 长度 | 带宽理论上限 vs 实测效率 |
|---|---|---|
| ![Throughput vs Concurrency](quantization-benchmark/figures/fig1_throughput_vs_concurrency.png) | ![TTFT vs Prompt Len](quantization-benchmark/figures/fig2_ttft_vs_prompt_len.png) | ![Theory vs Actual](quantization-benchmark/figures/fig3_theory_vs_actual.png) |

---

## 快速验证（无需 GPU）

运行价格保护与单行翻译异常隔离离线单元测试：

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_v30_priority_integration.py
```

复现量化矩阵压测（需本机 GPU 与本地自量化模型目录）：

```bash
cd quantization-benchmark
CKPT_DIR=/path/to/checkpoints GPU=0 bash scripts/run_bench.sh
CKPT_DIR=/path/to/checkpoints GPU=0 bash scripts/awq_marlin_ab.sh
CKPT_DIR=/path/to/checkpoints GPU=0 bash scripts/prefixcache_ab.sh
```

---

## 目录结构与公开边界

```text
menu-serving/
├── app.py & gunicorn_conf.py       # HTTP 服务入口与异步任务队列
├── src/menu_translate/             # OCR 自愈、价格保护、vLLM 翻译、背景修复与渲染
├── stress/                         # 混合尺寸 OOM 压测与 E2E 驱动脚本
├── scripts/                        # LoRA 合并与 AutoRound 量化导出脚本
├── tests/                          # 价格保护与翻译容错离线单测
└── quantization-benchmark/         # 5×9 量化 Serving 压测脚本、原始 CSV/JSON 与实验图
```

**说明**：本仓库为脱敏开源版，不包含模型权重（`.safetensors` / `.onnx`）、私有测试原图与内部部署配置；服务运行需自备 OCR 权重、字体文件及量化翻译模型路径。

## License

Apache-2.0（见 [LICENSE](LICENSE)）。
