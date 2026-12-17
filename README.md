# Hi, I'm Jacky Wu 👋

**AI Infra · LLM 推理系统**

我在 SGLang 中实现 INT8 KV Cache，用 Triton 和 CUDA 优化推理算子，关注显存、吞吐和模型精度之间的取舍。

## [INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache) · Qwen2.5-7B-Instruct

### Phase 1 · 动态逐头量化，提升长请求吞吐

我改造了 SGLang 的 KV 缓存池，用 Triton 在写入时按 token 和 KV 头量化，在 Decode 和 Extend 内核中按需反量化。固定显存预算后，KV 容量达到 BF16 的 **1.97 倍**。同时提交 128 个长请求（输入 8,192、输出 512 token）时，峰值并发从 11 增至 23，**输出吞吐提升 28.3%**。

但在全部 1,319 道 GSM8K 题上，准确率从 90.30% 降至 89.16%，未达到预设目标。观察到同一 KV 头内各通道的幅值差异后，我开始验证逐通道设置量化步长能否减小预测分布的偏差。

### Phase 2 · 静态逐通道量化，降低预测分布偏差

我固定 BF16 生成历史，在 768 个解码位置对比量化方案。改用静态逐通道量化后，相对 BF16 的平均 KL 散度从 0.004415 降至 0.001109，**降低约 74.9%**。静态方案能否恢复全量 GSM8K 准确率，仍需单独验证。

随后我将逐通道反量化融入分块解码注意力，并复用输出缓冲区。固定 8,192 个槽位时，**KV 数据张量从 448 MiB 降至 224 MiB**。六组离线负载复测四轮，综合吞吐比原生 BF16 低 0.45%。

Phase 1 允许调度器利用新增容量，Phase 2 固定缓存容量和批量。两组吞吐数据各自对比同环境的 BF16 基线。

[服务压测与精度对照](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/stage4-report.md) · [量化方案对比与离线复测](https://github.com/jackwubupt-ops/int8-kv-cache#phase-2)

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
