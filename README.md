<div align="center">

<h1>Jacky Wu</h1>

<p><strong>AI Infra · LLM 推理系统与 GPU 性能优化</strong></p>

<p>
  专注 <strong>CUDA / Triton 算子融合</strong>、<strong>低比特 KV Cache 量化</strong> 与 <strong>LLM 推理运行时优化</strong>，<br />
  用可复现的基准测试、微观性能归因与边界条件分析，让有限显存承载更高并发并压缩 GPU 同步与数据搬运开销。
</p>

<p>
  <a href="#int8-kv-cache"><img src="https://img.shields.io/badge/Core_Project-INT8_KV_Cache-2563EB?style=flat-square" alt="INT8 KV Cache" /></a>
  <a href="#llm-runtime-perf-opt"><img src="https://img.shields.io/badge/Runtime_Opt-CUDA_%2F_Triton_Suite-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="LLM Runtime Perf Opt" /></a>
  <a href="#patchloop"><img src="https://img.shields.io/badge/Team_Project-PatchLoop_Agent-4F46E5?style=flat-square" alt="PatchLoop" /></a>
  <a href="#tech-stack"><img src="https://img.shields.io/badge/Stack-Tech_%26_Principles-0F172A?style=flat-square" alt="Tech Stack" /></a>
</p>

</div>

---

## 项目总览

| 项目 | 方向与定位 | 核心实测结果 | 关键技术 |
| :--- | :--- | :--- | :--- |
| [**`int8-kv-cache`**](#int8-kv-cache) | SGLang INT8 KV Cache 量化与融合注意力（静态逐通道 + 动态逐头双路线） | KV 张量 **−50%** · 同预算离线吞吐 **+42.25%** · 服务峰值并发 **11 → 23** | `SGLang` `Triton` `Quantization` `Kineto` |
| [**`llm-runtime-perf-opt`**](#llm-runtime-perf-opt) | LLM 推理运行时 5 组 GPU 微优化与数值校验套件 | Fused D2D **50.48×** · 同步消除 **2.25×** · MTP CUDA Graph **5.44–8.49×** + Overlap **−11.11%** | `CUDA C++` `Triton` `CUDA Graph` `Multi-Stream` |
| [**`PatchLoop (7608)`**](#patchloop) | HKU COMP7608B 仓库级 Python 缺陷修复 Agent 系统与评测 | 检索 `recall@10 = 0.83` · 执行反馈下多智能体 SWE-bench Lite **47.8%** | `vLLM` `Multi-Agent` `Docker` `Git Worktree` |

---

<a id="int8-kv-cache"></a>

## 01 · SGLang 中的 INT8 KV Cache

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

<a id="llm-runtime-perf-opt"></a>

## 02 · LLM 推理运行时性能优化套件

[![Repo](https://img.shields.io/badge/GitHub-llm--runtime--perf--opt-181717?style=flat-square&logo=github)](https://github.com/jackwubupt-ops/llm-runtime-perf-opt)
![CUDA C++](https://img.shields.io/badge/CUDA_C%2B%2B-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-0F172A?style=flat-square&logo=nvidia&logoColor=76B900)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/GPU_Tests-16_Passed-16A34A?style=flat-square)

> 聚焦 LLM 推理运行时中的 **Kernel 启动开销、CPU-GPU 隐式同步、集合通信阻塞、MoE 流并行与推测解码串行依赖** 五类瓶颈，独立实现 CUDA C++ / Triton / CUDA Graph 优化模块，并通过 **16 项 GPU 数值等价测试** 验证正确性。

实测平台：RTX 3070 Ti Laptop GPU（46 SM / 8 GB，CUDA 12.6）。

| 模块 | 瓶颈与优化实现 | 实测收益与边界 | 源码 |
| :--- | :--- | :--- | :---: |
| **01 · Fused D2D Copy** | CUDA C++ 128-bit `float4` 融合核（三级分派：CUDA → Triton 2D → PyTorch）消除 O(N) Python 循环启动开销 | 256 × 16 KiB：`3.9725 → 0.0787 ms`（**50.48×**，bit-exact）<br />64 × 16 KiB：**19.31×** | [`fused_d2d`](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/fused_d2d) |
| **02 · Async AllGather** | 独立通信流利用 FIFO 顺序将 `allgather(async_op=True)` + 锁页 D2H 与独立计算重叠（含 NCCL 封装与单卡模拟） | 32 MB EP-8 重负载：`3.548 → 2.421 ms`（**1.47×**） | [`async_allgather`](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/async_allgather) |
| **03 · Sync Elimination** | 常驻 `pin_memory` + `non_blocking=True` 异步传输 + CUDA Event 延迟同步，消除 `.item()` 管线阻塞 | 30 步解码（4 MiB 元数据）：`60.71 → 26.93 ms`（**2.25×**，误差 `<1e-3`）<br />1 MiB 元数据：**1.42×** | [`sync_elimination`](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/sync_elimination) |
| **04 · Multi-Stream MoE** | 双流并行执行共享专家与路由专家（`wait_stream` / `record_stream` 保障显存安全），实测 SM/HBM 饱和边界 | 未饱和双分支 **1.53×** · 8 层 MoE `T=1` 时 **1.12×**<br />饱和边界 `T=16` 时 **0.99×**（无额外收益） | [`moe_multistream`](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/moe_multistream) |
| **05 · Speculative MTP=1** | `StaticKVCache` + `q_seq=2` 双分支 CUDA Graph 重放，与独立传输流异步回传验证结果重叠，拒绝时 O(1) 回滚 KV | CUDA Graph 加速 **5.44×–8.49×**<br />Overlap：Batch 4/16/32 **−7.65% / −9.76% / −11.11%**<br />Batch 1 因调度开销为 **+11.82%** | [`speculative_mtp`](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/speculative_mtp) |

**快速直达**：[技术报告](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/docs/technical-report.md) · [基准原始数据](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/benchmarks/results.json) · [单元测试](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/tests)

---

<a id="patchloop"></a>

## 03 · PatchLoop · 仓库级 Python 缺陷修复系统（团队项目）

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
| **GPU 与底层算子** | ![CUDA](https://img.shields.io/badge/CUDA_C%2B%2B-76B900?style=flat-square&logo=nvidia&logoColor=white) ![Triton](https://img.shields.io/badge/Triton-0F172A?style=flat-square&logo=nvidia&logoColor=76B900) `CUDA Graph` `CUDA Events` `Kineto` `Multi-Stream` `NCCL` |
| **大模型推理与框架** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![SGLang](https://img.shields.io/badge/SGLang-2563EB?style=flat-square) ![vLLM](https://img.shields.io/badge/vLLM-4F46E5?style=flat-square) `Transformers` `INT8 KV Quantization` `Speculative Decoding` |
| **语言与工程工具** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat-square&logo=cplusplus&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) `Git Worktree` `Shell` `Flask` |

**工程原则**：
1. **先归因，再优化**：用 CUDA Events、Kineto 与控制变量对照拆解真实瓶颈，不把合批收益误判为算子加速。
2. **明确收益边界**：完整记录负收益与硬件饱和场景（如 8K 精确检索精度回退、MoE 饱和拐点、Batch=1 调度开销），让选型结论经得起推敲。
3. **数值可校验、实验可复现**：为所有底层优化补齐 GPU 数值等价测试与结构化基准数据，确保每个数字都能溯源到代码与日志。

---

<div align="center">
  <sub>Welcome to explore the repositories above — issues, benchmarks, and technical discussions are always appreciated.</sub>
</div>
