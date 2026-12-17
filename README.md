<div align="center">

<h1>Jacky Wu</h1>

<p><strong>AI Infra · CUDA 算子开发与大模型推理优化</strong></p>

<p>从 GPU 内核到专家并行与 KV Cache，关注数据搬运、通信开销和显存预算如何影响推理性能。</p>

<p>
  <a href="#cuda-kernels">CUDA 高性能算子</a> &nbsp;·&nbsp;
  <a href="#runtime-moe">Runtime 与 MoE</a> &nbsp;·&nbsp;
  <a href="#int8-kv-cache">INT8 KV Cache</a> &nbsp;·&nbsp;
  <a href="#patchloop">团队项目</a> &nbsp;·&nbsp;
  <a href="#tech-stack">技术栈</a>
</p>
</div>

## AI Infra 项目

| 项目 | 研究问题 | 代表结果 |
|:--|:--|:--|
| [CUDA 高性能算子](https://github.com/jackwubupt-ops/CUDA-) | 如何提高归约、矩阵乘与融合算子的执行效率？ | 12 项前向算子 · RMSNorm **352.27 GB/s** · Tensor Core GEMM **27.22 TFLOP/s** |
| [LLM Runtime 与 MoE](https://github.com/jackwubupt-ops/llm-runtime-perf-opt) | 如何减少推理等待与专家路由中的冗余通信？ | 异步传输 **2.25×** · MoE 每次前向的 All-to-All 调用 **5 → 3**，CPU 双进程验证 |
| [SGLang INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache) | 显存预算固定时，压缩 KV 如何影响合批与吞吐？ | KV 张量 **−50%** · 同预算离线吞吐 **+42.25%** · 服务峰值并发 **11 → 23** |

---

<a id="cuda-kernels"></a>

## 01 · CUDA 高性能算子开发与优化

[**项目与复现说明**](https://github.com/jackwubupt-ops/CUDA-) · [CUDA C++ 源码](https://github.com/jackwubupt-ops/CUDA-/blob/main/kernels.cu) · [测量脚本](https://github.com/jackwubupt-ops/CUDA-/blob/main/bench.py) · [完整结果](https://github.com/jackwubupt-ops/CUDA-/blob/main/reference/summary.csv) · [原始记录](https://github.com/jackwubupt-ops/CUDA-/tree/main/reference)

在 **RTX 3070 Ti Laptop GPU** 上完成 12 个前向算子的开发与三轮基准测试，覆盖 Reduce Sum / Max、LayerNorm、RMSNorm、Softmax、GEMV、FC、GELU、SiLU 和三种融合算子。每轮包含 **113 组数值检查、78 组性能配置**。

| 算子 | 实现要点 | PyTorch → CUDA | 加速比 |
|:--|:--|--:|--:|
| RMSNorm | Warp Shuffle、共享内存归约、`float4` 行内缓存 | 564.22 → 381.06 μs | **1.48×** |
| LayerNorm | 缓存输入，计算均值与中心化平方差 | 563.19 → 382.85 μs | **1.47×** |
| Residual Add + RMSNorm | 合并残差加法和归一化 | 1123.84 → 565.12 μs | **1.99×** |
| Bias + GELU | 避免中间结果写回 | 754.56 → 376.42 μs | **2.005×** |
| SiLU × Mul | 融合门控激活与逐元素乘法 | 942.21 → 554.86 μs | **1.70×** |
| Tensor Core GEMM | 128 × 128 分块、异步加载、双缓冲 | 2258.43 → 2129.92 μs | **1.06×** |

前五项使用 4096 × 4096 FP32 输入，融合项与 PyTorch 分步表达式比较。GEMM 使用 3072 阶稠密方阵，FP16 输入、FP32 累加与输出。两边均用 CUDA Graph 回放和 CUDA Event 计时。

<details>
<summary><strong>性能分析与适用范围</strong></summary>

- **访存效率**　RMSNorm 从单线程逐行计算的 2406.53 μs 降至线程块协作归约的 523.01 μs，再通过向量化和行内缓存降至 381.06 μs。按输入、输出与权重的逻辑流量计算，有效带宽为 **352.27 GB/s**，占理论带宽的 **91.72%**。
- **计算效率**　3072 阶 GEMM 使用 `cp.async`、`ldmatrix` 和 `mma.sync`，达到 **27.22 TFLOP/s**，约为对应精度稠密峰值的 **70.69%**。两项百分比均由计时和硬件规格估算。
- **尺寸影响**　2048 阶 GEMM 相对 PyTorch 为 0.983×，4096 列 Softmax 为 0.996×。[离线校验脚本](https://github.com/jackwubupt-ops/CUDA-/blob/main/verify_reference.py)可直接从三轮原始记录重建全部结果。

</details>

---

<a id="runtime-moe"></a>

## 02 · LLM 推理运行时优化与 MoE 专家并行

[**项目首页**](https://github.com/jackwubupt-ops/llm-runtime-perf-opt) · [Dispatch 与 Combine](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/moe_ep/routing.py) · [功能测试](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/moe_ep/check.py) · [运行时实验](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/RUNTIME.md)

**专家通信**　将 Top-K 路由分为按目标专家分发、局部专家计算、逆置换与加权聚合。通过专家计数推导每个进程的收发数量，Combine 复用 Dispatch 的划分信息。每次前向的 All-to-All 调用从 5 次降至 3 次。

| 验证范围 | 观察结果 |
|:--|:--|
| PyTorch · Gloo 双进程 | 基线和优化版均通过 5 类检查，覆盖非均匀权重、重复路由、空专家与屏蔽槽位 |
| NCCL / DeepEP | 已提供[多卡对照入口](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/moe_ep)，尚未测量多卡通信延迟和端到端精度 |

**推理调度**　RTX 3070 Ti Laptop 单卡微基准中，异步传输流水线将 30 步、每步 4 MiB 元数据的耗时从 60.71 ms 降至 26.93 ms。共享专家与路由专家使用双流并行，T=1 时为 1.12×，T=16 时为 0.99×。[查看五组原始数据](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/benchmarks/results.json)

---

<a id="int8-kv-cache"></a>

## 03 · SGLang 中的 INT8 KV Cache

[![Repo](https://img.shields.io/badge/GitHub-int8--kv--cache-181717?style=flat-square&logo=github)](https://github.com/jackwubupt-ops/int8-kv-cache)
![SGLang](https://img.shields.io/badge/SGLang-2563EB?style=flat-square)
![Triton](https://img.shields.io/badge/Triton-0F172A?style=flat-square&logo=nvidia&logoColor=76B900)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

> 在 `Qwen2.5-7B-Instruct` 上将 **KV 数据张量显存减半（−50%）**：在固定缓冲预算下将 4 条长请求从两批合为一批，离线输出吞吐提升 **+42.25%**；在动态逐头服务化压测中将长上下文峰值并发从 **11 提升至 23**，输出吞吐提升 **+28.3%**。

### 主线工作 · 静态逐通道量化（`main` · SGLang 0.5.4.post3 · RTX 4090）

使用 64 条样本为每层、每个 KV 头的 K / V 分别校准逐通道量化步长，将 INT8 数据写入 SGLang 分页缓存；解码阶段通过 **Triton 将反量化融合进 64-token 分块注意力**（FP32 归约并复用逐层输出缓冲区）。

**控制变量对照实验**（4 条请求，单请求 3,520 input / 64 output tokens；缓冲预算仅计 KV 与工作区，不含模型权重）：

| 对照维度 | 原生 BF16 | 静态 INT8 | 变化 |
| :--- | :---: | :---: | :---: |
| 同为 14,848 逻辑槽位，仅计 KV 数据张量 | 812.055 MiB | 406.027 MiB | **−50.00%**（含工作区 −45.43%） |
| 约 448 MiB 缓冲预算可容纳槽位 | 8,192 | 14,848 | **+81.25%** |
| 固定 ~448 MiB 预算（允许合批变化） | 71.86 tok/s（2 批） | 102.21 tok/s（1 批） | **+42.25%** |
| 两者均一次合批（同批开销对照） | 104.16 tok/s | 102.21 tok/s | −1.87% |

- **微观性能归因**：基于 CUDA Events 与 Kineto 拆解解码初期耗时，融合内核将单层注意力（含 KV 写入）从 `110.39 μs` 降至 `91.58 μs`，但仍高于原生 BF16 的 `67.04 μs`——明确证实端到端吞吐收益来自 **显存减半带来的合批增益**，而非单算子提速。
- **质量验证与使用边界**：
  - SGLang 逐题对照：GSM8K 256 题抽样双方均答对 **233 / 256**；合成检索在 512 token（`50/50`）与 4,096 token（`48/50`）下持平。
  - **边界提示**：在 8,064 token 合成精确检索中，BF16 为 `50/50`，INT8 为 `42/50`；对接近 8K 的高精度检索场景建议优先使用 BF16。
- **可复现交付**：仓库提供 25 组脱敏实验数据、`SHA256SUMS.txt` 校验清单及零 GPU 依赖的离线校验脚本 `tools/verify.py`。

<details>
<summary><strong>展开查看：阶段一 · 动态逐头量化服务压测与量化粒度选型依据（phase-1）</strong></summary>

<br />

- **服务级集成（SGLang v0.5.12 · RTX 4090 D）**：提交 8 项 `sglang_patch` 改造缓存池及 Write / Decode / Extend Triton 融合核，按 `(token, head)` 动态计算 BF16 scale 并在寄存器内完成反量化。
  - **容量与并发**：`--mem-fraction-static 0.85` 下 KV 容量从 `99,750` 增至 `196,433` tokens（**1.97×**）；128 条长请求（8,192 in / 512 out）压测峰值并发从 **11 → 23**，输出吞吐 **+28.3%**；在 `1024×256` / `4096×512` / `8192×512` 在线服务负载下输出吞吐分别提升 **+22.5% / +23.1% / +21.4%**。
  - **长上下文 Decode 内核**：Batch 32 / 32K 上下文场景下，Decode 注意力耗时从 `2.377 ms` 降至 `1.380 ms`。
  - **精度与根因分析**：全量 GSM8K（1,319 题）准确率由 `90.30%` 降至 `89.16%`，并定位了 SGLang 内置 FP8 KV 因 Key outlier 通道导致 GSM8K 跌至约 2% 的根因。
- **粒度选型依据**：固定 BF16 生成历史对比 768 个解码位置，**静态逐通道相对 BF16 的平均 KL 散度比动态逐头低 74.9%**（两次系统测试硬件、引擎版本与调度配置不同，吞吐增幅均各自对照同环境 BF16）。

</details>

**快速直达**：[融合内核](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/modules/decode/src/profile/fusion.py) · [性能拆解](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/decode) · [逐题评测](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/quality) · [量化对比](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/quantization) · [实验索引](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/evidence.md) · [结项报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/report.md) · [Phase-1 服务实现](https://github.com/jackwubupt-ops/int8-kv-cache/tree/phase-1/sglang_patch) · [压测报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/phase-1/docs/stage4-report.md)

---

<a id="patchloop"></a>

## 团队项目 · PatchLoop · 仓库级 Python 缺陷修复系统

[![Repo](https://img.shields.io/badge/GitHub-7608_PatchLoop-181717?style=flat-square&logo=github)](https://github.com/jackwubupt-ops/7608)
![vLLM](https://img.shields.io/badge/vLLM-4F46E5?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)

> 香港大学（HKU）COMP7608B 小组项目（基于 CodeNexus）：面向真实 Python 仓库的 Issue-to-Patch 自动缺陷修复助手，打通 **混合检索 → 多智能体修复 → 独立 Worktree / Docker 沙箱验证 → 维护者审阅闭环**，并在 SWE-bench Lite 上完成系统对照评测。

- **检索与隔离架构**：融合 BM25、异常调用栈（traceback）与 Python AST 定义检索定位目标文件（`recall@10 = 0.83`），配合前置澄清检查过滤无效请求；所有候选补丁均经过 AST 语法校验，在独立 Git worktree 中 `git apply --check` 验证，并支持无网络降权 Docker 沙箱执行测试。
- **人机协同流程**：通过 Flask Web UI 呈现修改差异与验证结果，支持维护者一键接受（导出补丁或提交至 `patchloop/<session>` 分支）、拒绝或发起最多 5 轮追问修正。
- **推理部署与评测范围**：支持本地 vLLM 部署 `Qwen2.5-Coder-7B-Instruct` 与 DeepSeek API；在官方 SWE-bench Docker 评测框架上，围绕 23 道 SWE-bench Lite dev 任务完成 **3 轮重复对照实验**。

<details>
<summary><strong>展开查看：SWE-bench Lite 核心实验发现（架构对比 / 执行反馈 / 模型与推理预算边界）</strong></summary>

<br />

| 研究问题 | 实验对比 | 关键结论 |
| :--- | :--- | :--- |
| **多智能体 vs 单智能体** | Planner–Coder–Reviewer (P-C-R) vs Single Agent（同预算：20 次调用、15k 输出 token、temp=0） | 解决率 `40.6%` vs `44.9%`（`p = 0.625` 无显著差异）；P-C-R 可应用补丁更多（`22.7` vs `19.7` / 23），代价为约 `3.9×` 输出 token 与 `1.7×` 耗时 |
| **执行反馈价值** | 引入沙箱 `run_tests` 反馈 | P-C-R 解决率稳定提升至 **47.8%**（`11/11/11`，`+7.2 pt`，捕获 18 次回归并交回 Reviewer）；单智能体反而降至 `36.2%`（`−8.7 pt`） |
| **小模型与推理深度边界** | 本地 `Qwen2.5-Coder-7B`；推理档位 `none / low / high / max` | 7B 模型可产出 `14/23` 可应用补丁但解决率为 `0/23`；拉高推理深度消耗约 `15×` token 与 `8×` 延迟，解决率（`40.6% / 42.0% / 37.7% / 46.4%`）无显著提升 |

</details>

**快速直达**：[Agent 核心实现](https://github.com/jackwubupt-ops/7608/tree/main/patchloop_task2) · [Web 审阅界面](https://github.com/jackwubupt-ops/7608/tree/main/patchloop_app) · [检索与仓库工具](https://github.com/jackwubupt-ops/7608/tree/main/utils)

---

<a id="tech-stack"></a>

## 技术栈与工程习惯

| 领域 | 常用工具与技术 |
| :--- | :--- |
| **GPU 与底层算子** | ![CUDA](https://img.shields.io/badge/CUDA_C%2B%2B-76B900?style=flat-square&logo=nvidia&logoColor=white) ![Triton](https://img.shields.io/badge/Triton-0F172A?style=flat-square&logo=nvidia&logoColor=76B900) `Tensor Core` `NVRTC` `CUDA Graph` `CUDA Events` `Kineto` |
| **大模型推理与框架** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![SGLang](https://img.shields.io/badge/SGLang-2563EB?style=flat-square) ![vLLM](https://img.shields.io/badge/vLLM-4F46E5?style=flat-square) `Transformers` `INT8 KV Quantization` `Speculative Decoding` |
| **分布式与通信** | `torch.distributed` `Gloo` `All-to-All` `Expert Parallelism` `CUDA Streams` |
| **语言与工程工具** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat-square&logo=cplusplus&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) `Git Worktree` `Shell` `Flask` |

**工程原则**：
1. **先归因，再优化**：用 CUDA Events、Kineto 与控制变量对照拆解真实瓶颈，不把合批收益误判为算子加速。
2. **明确收益边界**　同时报告不同输入规模、精度和合批条件下的表现，保留慢于基线的测试结果。
3. **可复现性**　保留原始计时、数值误差和测试环境，提供汇总脚本与数据校验入口。

---

<div align="center">
  <sub>Welcome to explore the repositories above — issues, benchmarks, and technical discussions are always appreciated.</sub>
</div>
