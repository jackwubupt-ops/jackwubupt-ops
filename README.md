<p align="center">
  <img src="./assets/inference.svg" alt="Jacky Wu · AI Infra · LLM Inference / GPU Systems" width="100%" />
</p>

<p align="center">
  <strong>大模型推理系统与 GPU 性能优化</strong><br />
  我用 CUDA 和 Triton 优化推理算子，在 SGLang 中验证显存、吞吐与精度的取舍。
</p>

<p align="center">
  <a href="#int8-kv-cache">01　INT8 KV Cache</a>　·　
  <a href="#llm-runtime-perf-opt">02　CUDA / Triton</a>　·　
  <a href="#patchloop">03　PatchLoop</a>　·　
  <a href="#tech-stack">技术栈</a>
</p>

## 项目总览

| 项目 | 我关注的问题 | 代表结果 |
| :--- | :--- | :--- |
| [**INT8 KV Cache**](https://github.com/jackwubupt-ops/int8-kv-cache) | 压缩缓存后，何时能提高吞吐？ | KV 数据量 **−50%**，同预算合批吞吐 **+42.25%** |
| [**LLM Runtime**](https://github.com/jackwubupt-ops/llm-runtime-perf-opt) | 如何减少 GPU 等待和重复调度？ | 256 块融合拷贝 **50.48×**，异步传输基准 **2.25×** |
| [**PatchLoop**](https://github.com/jackwubupt-ops/7608) · 团队 | 执行测试能否帮助智能体修复缺陷？ | 在 23 道开发集任务上，多智能体加入反馈后每轮解决 **11 道** |

<a name="int8-kv-cache"></a>

## 01　[SGLang 中的 INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache)

`Qwen2.5-7B-Instruct`　`SGLang`　`Triton`　`CUDA Events`　`Kineto`

**静态逐通道量化**　我用 64 条样本，为每层、每个 KV 头的 K 和 V 分别校准逐通道量化步长，将 INT8 数据写入分页缓存。解码时，我把反量化融合进 64 token 分块注意力，使用 FP32 归约并复用逐层输出缓冲区。

> **新增容量能减少批次时，吞吐收益最明显。** 在 RTX 4090 上，4 条请求各输入 3,520 个 token、输出 64 个 token。固定缓冲预算时，INT8 将两批合为一批。两种方案都能一次合批时，INT8 吞吐低 1.87%。

| 对照条件 | 原生 BF16 | 静态 INT8 | 变化 |
| :--- | ---: | ---: | ---: |
| 14,848 个逻辑槽位，仅计 KV 张量 | 812.055 MiB | 406.027 MiB | **−50.00%** |
| 约 448 MiB 缓冲预算下的槽位 | 8,192 | 14,848 | **+81.25%** |
| 同预算离线吞吐 | 71.86 tok/s | 102.21 tok/s | **+42.25%** |
| 同批量离线吞吐 | 104.16 tok/s | 102.21 tok/s | −1.87% |

<sub>缓冲预算包含 KV、步长、工作区、临时区与输出缓冲，排除模型权重、激活和分配器。固定 14,848 个槽位并计入上述缓冲后，占用下降 45.43%。</sub>

<details>
<summary><strong>算子计时与质量验证</strong>　·　融合注意力、数学推理、长文检索</summary>

我用 CUDA Events 分段计时，用 Kineto 采样内核。针对同样的 4 条长输入，另发生成 8 个 token 的请求，测量解码初期的单层注意力耗时（含 KV 写入）。

| 分阶段还原 INT8 | 融合反量化 INT8 | 原生 BF16 |
| ---: | ---: | ---: |
| 110.39 μs | **91.58 μs** | 67.04 μs |

与分阶段还原相比，融合使耗时降低 17.04%，但原生 BF16 仍更快。另测 4 条输入 3,072、输出 512 个 token 的请求时，INT8 每步耗时从 18.391 ms 增至 18.880 ms（+2.66%）。

**质量边界**　SGLang 真实缓存路径下，GSM8K 抽样双方均答对 233/256 题，各有 3 题仅本方答对。合成检索在 512 和 4,096 token 时分别同为 50/50、48/50。在 8,064 token 时，BF16 答对 50/50，INT8 答对 42/50。对接近 8K 的精确检索，我建议优先使用 BF16。

[逐题对照](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/quality) · [解码计时](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/decode) · [离线复核](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/reproduce.md)

</details>

<details>
<summary><strong>动态逐头量化</strong>　·　服务峰值并发 11 → 23，输出吞吐 +28.3%</summary>

我在 SGLang 0.5.12 中改造缓存池与写入、Decode、Extend 内核，按 token 和 KV 头动态量化。RTX 4090 D 服务压测与上面的静态方案分别以各自环境的原生 BF16 为基线。

- **容量与调度**　固定显存比例为 0.85，KV 容量从 99,750 增至 196,433 个 token。同时提交 128 条长请求（8,192 输入、512 输出）时，峰值并发从 11 增至 23，输出吞吐提高 28.3%。
- **长上下文内核**　批量 32、上下文 32,768 token 时，Decode 注意力耗时从 2.377 ms 降至 1.380 ms。
- **量化选型**　全量 1,319 题 GSM8K 准确率从 90.30% 降至 89.16%。为进一步比较量化粒度，我另行固定 BF16 生成历史，对比 768 个解码位置。静态逐通道与动态逐头相对 BF16 的平均 KL 散度分别为 0.001109 和 0.004415，前者低约 74.9%。

[服务实现](https://github.com/jackwubupt-ops/int8-kv-cache/tree/phase-1/sglang_patch) · [服务压测报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/phase-1/docs/stage4-report.md) · [量化对比](https://github.com/jackwubupt-ops/int8-kv-cache/tree/main/modules/quantization)

</details>

**查看实现**　[融合内核](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/modules/decode/src/profile/fusion.py) · [25 组实验数据](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/evidence.md) · [结项报告](https://github.com/jackwubupt-ops/int8-kv-cache/blob/main/docs/report.md)

<a name="llm-runtime-perf-opt"></a>

## 02　[LLM 推理运行时优化](https://github.com/jackwubupt-ops/llm-runtime-perf-opt)

`CUDA C++`　`Triton`　`CUDA Graph`　`Multi-Stream`

我实现了五组优化，并用 16 项 GPU 测试检查数值正确性。下表是 RTX 3070 Ti Laptop GPU 上各自的微基准结果。

| 源码 | 优化方法与测试条件 | 结果 |
| :--- | :--- | :--- |
| [KV 块拷贝](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/fused_d2d) | 融合 256 次 16 KiB 拷贝，替换 Python 逐块循环 | 3.9725 → 0.0787 ms，**50.48×** |
| [异步传输](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/sync_elimination) | 锁页内存与延迟同步，30 步解码，每步 4 MiB 元数据 | 60.71 → 26.93 ms，**2.25×** |
| [AllGather](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/async_allgather) | 独立流重叠通信与计算，32 MB 单卡模拟 | 3.548 → 2.421 ms，**1.47×** |
| [多流 MoE](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/moe_multistream) | 8 层共享专家与路由专家双流并行 | 1 个 token 时 **1.12×**，16 个时 0.99× |
| [MTP 推测解码](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/src/speculative_mtp) | CUDA Graph 下重叠草稿生成与验证结果回传，20 步 | 批量 32 耗时 **−11.11%**，批量 1 耗时 +11.82% |

<details>
<summary><strong>推测解码的两组基线</strong>　·　区分图重放与异步重叠的收益</summary>

我使用小型目标模型与草稿模型，对比 Eager 串行、CUDA Graph 串行、CUDA Graph 加异步重叠三条路径。验证拒绝时回滚 KV 缓存。

| 批量 | 图重放加速比，相对 Eager 串行 | 重叠后的耗时变化，相对图内串行 |
| ---: | ---: | ---: |
| 1 | 8.49× | +11.82% |
| 4 | 6.95× | −7.65% |
| 16 | 6.38× | −9.76% |
| 32 | 5.44× | −11.11% |

</details>

**查看基准**　[技术报告](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/docs/technical-report.md) · [原始数据](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/blob/main/benchmarks/results.json) · [数值测试](https://github.com/jackwubupt-ops/llm-runtime-perf-opt/tree/main/tests)

<a name="patchloop"></a>

## 03　[PatchLoop · Python 仓库缺陷修复](https://github.com/jackwubupt-ops/7608)

`HKU COMP7608B · 团队项目`　`vLLM`　`Docker`　`Git Worktree`

我参与开发了一个由维护者审核补丁的修复助手。团队结合 BM25、调用栈与符号定义定位代码，用 AST 检查语法，并在独立工作树中验证补丁。维护者可以在 Web 界面查看差异、运行 Docker 沙箱测试，再决定是否采纳。

**执行反馈能帮助修复吗？** 在 SWE-bench Lite 开发集的 23 道任务上，团队使用 `deepseek-flash` 将每种配置重复运行三轮。加入测试反馈后，多智能体每轮都解决了 11 道题，平均解决率从 40.6% 升至 **47.8%**。按任务配对检验，差异未达到统计显著（p = 0.25）。

<details>
<summary><strong>团队评测明细</strong>　·　单智能体与 Planner / Coder / Reviewer 对照</summary>

| 配置 | 无执行反馈 | 有执行反馈 |
| :--- | ---: | ---: |
| 单智能体 | 44.9% | 36.2% |
| Planner / Coder / Reviewer | 40.6% | 47.8% |

无执行反馈时，多智能体平均每轮产出 22.7 份可应用补丁，单智能体为 19.7 份。多智能体约消耗 3.9 倍输出 token 和 1.7 倍时间，任务解决率差异未达到统计显著（p = 0.625）。

在早期 Qwen2.5-Coder-7B 试验中，检索 Recall@10 达到 0.83，多智能体产出 14 份可应用补丁，最终通过任务评测的为 0/23。

</details>

**查看项目**　[智能体](https://github.com/jackwubupt-ops/7608/tree/main/patchloop_task2) · [审核界面](https://github.com/jackwubupt-ops/7608/tree/main/patchloop_app) · [检索工具](https://github.com/jackwubupt-ops/7608/tree/main/utils) · [评测记录](https://github.com/jackwubupt-ops/7608/tree/main/final_results)

<a name="tech-stack"></a>

## 技术栈与工程习惯

| 方向 | 常用工具 |
| :--- | :--- |
| GPU 编程与分析 | CUDA C++ · Triton · CUDA Events · Kineto |
| 模型推理 | PyTorch · SGLang · Transformers · vLLM |
| 工程与验证 | Python · C++ · Bash · pytest · Docker · Git Worktree |

我习惯先固定对照条件，再分别测量算子、解码和完整调用。报告里也保留性能退化的案例，方便判断哪些负载值得启用优化。
