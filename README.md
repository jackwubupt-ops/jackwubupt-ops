# Hi, I'm Jacky Wu 👋

**AI Infra · LLM 推理系统**

我在 SGLang 中实现 INT8 KV Cache，用 Triton 和 CUDA 优化推理算子，关注显存、吞吐和模型精度之间的取舍。

## [INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache) · Qwen2.5-7B-Instruct

**动态逐头量化**让调度器在相同显存预算下接纳更多请求，长请求输出吞吐提升 **28.3%**。**静态逐通道量化**在固定槽位下将 KV 数据张量减半，离线组合吞吐下降 **0.83%**。两组实验的硬件、框架版本和负载不同，吞吐变化仅与各自的 BF16 基线比较。

### 动态逐头量化 · SGLang 服务压测（阶段 4）

在 SGLang v0.5.12 中新增 INT8 内存池，为每个 token 的每个 KV 头动态计算量化步长。用 Triton 在写入时融合量化，在 decode 和 extend 时融合反量化。在 RTX 4090 D 上将静态显存比例固定为 0.85。

- **容量与并发**　KV 容量从 99,750 增至 **196,433 token（1.97×）**。一次提交 128 条长请求（输入 8,192、输出 512 token）时，峰值同时运行的请求数从 **11 增至 23**。
- **服务吞吐**　上述长请求的输出吞吐从 251.8 升至 **323.1 token/s（+28.3%）**。另外三组负载的输出吞吐提升 **21.4%–23.1%**。
- **内核耗时**　批量 32、上下文 32,768 时，decode attention 耗时从 2.377 降至 **1.380 ms**。
- **精度**　GSM8K 全部 1,319 题的准确率从 90.30% 降至 89.16%（McNemar p = 0.020），未达到预设精度目标。

[阶段 4 服务压测与精度报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/stage4-report.md)

### 静态逐通道量化 · 7B 离线实验（EXP20）

在 RTX 4090 上使用 SGLang 0.5.4.post3 离线引擎，按层、KV 头和通道预先校准量化步长。将反量化融合到解码注意力中，直接读取 INT8 KV，预填充阶段仍还原为 BF16。

- **显存**　EXP20 固定 8,192 个逻辑槽位，KV 数据张量从 448.055 降至 **224.027 MiB（−50%）**。单独用 NVML 采样，工作进程显存最大观测值降低 **238–260 MiB**。
- **离线吞吐**　覆盖 6 组负载、96 次计时，交换引擎和负载顺序复测。计入预填充和解码后，组合吞吐从 120.61 降至 **119.61 token/s（−0.83%）**。仅输入 1,920 token、批量 1 时，两种顺序下都更快。
- **验证进度**　EXP20 状态为 `REVIEW`，短输入（128 token、批量 1）的快慢随测试顺序变化。EXP19 的 GSM8K 对照只覆盖 INT8 实现，尚缺同批题目的原生 BF16 精度对照。

[7B 离线实验报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/research/int8kv_7b/docs/STAGE_REPORT.zh-CN.md) · [逐次计时](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/research/int8kv_7b/results/EXP20_trials.csv) · [数据复核与复现](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/research/int8kv_7b/README.md)

## [LLM 推理运行时优化](https://github.com/jackwubupt-ops/llm-runtime-perf-opt) · CUDA 与 Triton

在 RTX 3070 Ti Laptop GPU 上实现融合拷贝、异步通信、主机与设备间的异步传输、MoE 多流并行和 MTP 推测解码。用 16 项 GPU 测试检查数值一致性。

| 基准场景 | 优化方法 | 实测结果 |
|---|---|---|
| 256 个 16 KB 的 KV 块 | 将逐块 D2D 拷贝合并为一次内核调用 | 3.973 → 0.079 ms（**50.48×**） |
| AllGather 单卡模拟，32 MB | 独立通信流与计算重叠 | 3.548 → 2.421 ms（**1.47×**） |
| 30 步解码，4,096 KB 元数据 | 锁页内存、异步传输与延迟同步 | 60.71 → 26.93 ms（**2.25×**） |
| 8 层 MoE | 共享专家与路由专家双流并行 | T=1 时 **1.12×**，T=16 时 0.99× |
| CUDA Graph 下的 20 步推测解码 | 重叠执行验证结果回传与草稿生成，拒绝时回滚 KV | 批量 32 时延迟 **−11.11%**，批量 1 时 +11.82% |

[技术报告](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/docs/technical-report.md) · [原始基准数据](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/benchmarks/results.json)

## [PatchLoop](https://github.com/jackwubupt-ops/7608) · HKU COMP7608B 小组项目

面向 Python 仓库的缺陷定位与修复助手。用 BM25 和调用栈线索定位候选文件，对比单智能体与 Planner、Coder、Reviewer 协作流程。在隔离的 Git worktree 中验证补丁，由维护者决定是否采纳。

---

**技术栈**　`Python` · `PyTorch` · `Triton` · `CUDA C++` · `SGLang` · `Hugging Face Transformers` · `pytest` · `Bash`
