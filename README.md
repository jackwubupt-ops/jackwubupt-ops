# Jacky Wu · AI Infra / LLM 推理系统

我用 **CUDA、Triton 和 PyTorch** 优化大模型推理，让有限的显存容纳更多请求，同时减少 GPU 在数据搬运和同步上的等待。

[INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache) · [推理运行时优化](https://github.com/jackwubupt-ops/llm-runtime-perf-opt) · [PatchLoop 团队项目](https://github.com/jackwubupt-ops/7608)

## [SGLang 中的 INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache)

在 Qwen2.5-7B-Instruct 上，我将 **KV 数据张量占用减半**。固定缓冲预算时，4 条长请求从两批合为一批，离线输出吞吐提高 **42.25%**。当 BF16 也能一次合批时，INT8 吞吐低 **1.87%**。

### 静态逐通道量化 · 主线工作

我用 64 条样本为每层、每个 KV 头的 K 和 V 分别校准逐通道量化步长，将 INT8 数据写入 SGLang 分页缓存。解码时，我用 Triton 把反量化融合进分块注意力，并复用逐层输出缓冲区。

我在 RTX 4090 上用同一组请求做了两组对照。每条请求输入 3,520 个 token，输出 64 个 token。缓冲预算只计 KV 与相关工作区，不含模型权重。

| 对照条件 | 原生 BF16 | 静态 INT8 | 变化 |
|---|---:|---:|---:|
| 同为 14,848 个槽位，仅计 KV 数据张量 | 812.055 MiB | 406.027 MiB | **−50%** |
| 约 448 MiB 缓冲预算下的逻辑槽位 | 8,192 | 14,848 | **+81.25%** |
| 固定上述预算，允许改变批次 | 71.86 tok/s，分两批 | 102.21 tok/s，一批 | **+42.25%** |
| 两种方案都能一次合批 | 104.16 tok/s | 102.21 tok/s | −1.87% |

**性能归因。** 我用 CUDA Events 和 Kineto 拆解解码耗时。在解码初期，融合将单层注意力耗时（含 KV 写入）从 110.39 μs 降至 91.58 μs，仍高于原生 BF16 的 67.04 μs。实测吞吐收益主要来自合批。

**质量验证。** 我在 SGLang 中逐题对照。GSM8K 抽样中两种方案均答对 233/256 题。在 8,064 token 合成检索中，BF16 答对 50/50，INT8 答对 42/50。对接近 8K 的精确检索，我建议优先使用 BF16。

[融合内核](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/modules/decode/src/profile/fusion.py) · [性能拆解](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/decode) · [逐题评测](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/quality) · [实验数据索引](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/evidence.md) · [结项报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/report.md)

### 动态逐头量化 · 服务压测与选型依据

我改造了 SGLang 的缓存池和写入、Decode、Extend 内核，按 token 和 KV 头动态量化。在 RTX 4090 D 上同时提交 128 条长请求（8,192 输入、512 输出），峰值并发从 **11 增至 23**，输出吞吐提高 **28.3%**。全量 GSM8K 准确率由 90.30% 降至 89.16%。

为了判断量化粒度的影响，我固定 BF16 生成历史，比较了 768 个解码位置。静态逐通道方案相对 BF16 的平均 KL 散度比动态逐头低 **74.9%**。两次系统测试的硬件、引擎版本和调度方式不同，吞吐增幅各自对照同环境的 BF16。

[服务实现](https://github.com/jackwubupt-ops/int8-kv-cache/tree/phase-1/sglang_patch) · [压测报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/phase-1/docs/stage4-report.md) · [量化对照](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/quantization)

## [LLM 推理运行时优化](https://github.com/jackwubupt-ops/llm-runtime-perf-opt)

我实现了五组 CUDA 与 Triton 优化，用 16 项 GPU 测试检查数值正确性。在 RTX 3070 Ti Laptop GPU 上，我分别测量了拷贝、同步、通信和推测解码的开销。

| 微基准 | 我的实现 | 实测结果 |
|---|---|---|
| 256 个 16 KiB 的 KV 块 | 将 Python 循环逐块拷贝改为融合 D2D 拷贝 | 3.9725 → 0.0787 ms，**50.48×** |
| 30 步解码，每步 4 MiB 元数据 | 用锁页内存、异步传输和 CUDA Event 延迟同步 | 60.71 → 26.93 ms，**2.25×** |
| 32 MB AllGather 单卡模拟 | 在独立流上让通信与计算重叠 | 3.548 → 2.421 ms，**1.47×** |
| 8 层 MoE | 共享专家与路由专家双流并行 | 1 个 token 时 1.12×，16 个时 0.99× |
| CUDA Graph 下的 20 步 MTP 推测解码 | 重叠执行验证结果回传与草稿生成，拒绝时回滚 KV | 批量 32 时耗时 **−11.11%**，批量 1 时 +11.82% |

[融合拷贝源码](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/fused_d2d) · [推测解码源码](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/speculative_mtp) · [基准数据](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/benchmarks/results.json) · [技术报告](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/docs/technical-report.md)

## 团队项目 · [PatchLoop](https://github.com/jackwubupt-ops/7608)

我参与了香港大学 COMP7608B 小组项目。团队构建了面向 Python 仓库的缺陷修复助手，结合 BM25 与调用栈定位文件，对比单智能体与多智能体协作流程，并在独立 Git worktree 中验证补丁，交由维护者审核。
