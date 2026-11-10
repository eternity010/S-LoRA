# LLaMA-2 单卡真实推理冒烟验证

套件：`dp-llama2-inference-smoke`。复用现有 Runner 的 GPU 占用检查、共享运行时锁、
服务启动、诊断记录及仅清理自身进程组的逻辑。不修改旧实验默认模型和参数。

多卡验证使用单独的 `dp-llama2-multiworker-smoke`，命令和逐 Worker 通过标准见
[LLAMA2_MULTIWORKER_SMOKE.md](LLAMA2_MULTIWORKER_SMOKE.md)。单卡套件仍拒绝多 Worker。

## 运行

默认在 GPU 空闲且没有其他 S-LoRA 实验占用共享运行时的情况下执行。
下面的 `--gpu-ids 0` 可替换成另一张空闲 GPU，但本套件只能使用一张卡。
本地 HTTP 客户端不读取代理环境变量，不需要更改全局代理设置。

若需与其他 GPU 计算程序共用一张卡，在命令中显式加入 `--allow-shared-gpu`。
配置与启动快照会记录该许可，不预留显存，不绕过另一个 S-LoRA 服务的共享文件锁；
可能受资源争用导致 OOM 或超时，不将此时的耗时用于独占条件的性能对比。

```bash
conda activate slora
cd /home/hzheng/S-LoRA/benchmarks

SLORA_REAL_MODEL=/disk14T_2/hzheng/models/llama2-7b-nousresearch \
SLORA_REAL_ADAPTER_DIRS=/disk14T_2/hzheng/models/llama2-adapters/rank16:/disk14T_2/hzheng/models/llama2-adapters/rank64:/disk14T_2/hzheng/models/llama2-adapters/rank128 \
python run_routing_comparison.py \
  --suite dp-llama2-inference-smoke \
  --gpu-ids 0 \
  --output-dir routing_comparison_results/l40_llama2_inference_smoke/run1
```

重复运行时改用新的 `run2` 等目录，保留原始证据。运行前可以在命令末尾添加
`--dry-run` 查看配置；dry-run 不启动服务器，也不检查权重或 GPU 可用性。

## 检查内容

仅启动一次单 Worker 服务，先确认缓存重置成功，再发送 **12 个请求**：

| 阶段 | 请求数 | 发送方式 | 检查 |
|---|---:|---|---|
| cold_load | 3 | 每档一个，串行 | rank-16/64/128 真实权重冷加载、32 个输出 token |
| resident_reuse | 3 | 同 adapter 和 prompt，串行 | Router 见证缓存命中；贪心 token ID 与冷加载一致 |
| mixed_long | 6 | 每档两个，并发 | 64 个输出 token；真实混合 active 批次和长 prefill 批次覆盖 |

本机 tokenizer 的短、长 prompt 分别为 **9、258 个 token**；正式运行重新编码
并在 Worker 接收与生命周期记录中核对，不能用字符串长度代替。
长 prefill 检查要求批次至少两条序列、最大 rank 至少 64、最大输入长度至少 200，
与当前默认池化后端的 Triton 分支条件一致；三档 rank 均须在此类已完成 prefill
记录中出现。另须观察到同一个 active 批次包含三档 rank。
仅同时发出 HTTP 请求不能代替真实批次覆盖证据。

所有请求检查 HTTP 状态、精确输出 token 数、唯一且位置正确的结束标志、
token ID 范围 `[0, 32000)`、非空文本和有限 sampled-token logprob。
正式检查还用本地 tokenizer 独立解码输出 ID，核对与拼接后的 SSE 文本相同。
换行或空格本身是合法文本；只有空白的输出记为质量警告，不作为协议/数值错误。
真正丢失全部文本、解码不一致、缺少 token、异常结束或非有限 logprob 仍会失败。
核对 Worker 接收/结束覆盖、原始 prompt 长度、rank、adapter、Router 选择，
并复用派发账本检查确认最终排空。

内存池为 8192 cells；三档 adapter 合计占用 832 cells，低于 20% 的 adapter 预算，
避免默认 4096 cells 下三档同时驻留超过预算、复用阶段被动淘汰。
注册多个逻辑 alias 是现有启动器的行为，本套件只请求每档选中的同一个 alias。

## 结果与边界

在输出目录的 `dp-llama2-inference-smoke/diagnostics/server_*/` 查看：

- `inference_smoke_summary.json`：最终结论。
- `inference_smoke_evidence.json`：请求、SSE token、路由与 Worker 证据。
- `inference_smoke_manifest.json`：配置、请求计划、adapter 权重哈希、部分相关源码哈希。
- `worker_0.jsonl`、`worker_router.jsonl`、`route_decisions.jsonl`：原始日志。

`passed` 表示检查和覆盖均通过；`incomplete` 表示未观察到要求的真实批次等覆盖；
`failed` 表示协议、计数、输出或运行错误。后两种均让 Runner 非零退出，不保存为
成功实验。失败时先检查日志，不要降低要求来获得通过。

这是正确性冒烟，**不是性能实验**。界面仍可能显示通用的 120 秒和 1 RPS 字段，
实际按上述分组发送，120 秒作为每组 HTTP/检查等待的超时，不是整轮时长。
通用吞吐/延迟输出仅供排障，结果标记 `performance_result=false`，CLI 跳过性能作图。
beta=0.00845、w2=0.4 仅沿用当前参数，不能视为 L40/LLaMA-2 的重新校准结果。

有限 sampled-token logprob 不等于所有 logits 均有限，也不证明完整模型与另一实现
数值等价；不要求混合批次输出与单请求逐 token 完全一致，不评价回答语义质量。
不覆盖多 Worker、真实淘汰、故障注入或性能收益，这些由其他套件承担。
运行前只重算 adapter 权重哈希与结构，不重复扫描 12.55 GiB 基础模型权重；
基础模型文件身份依赖已完成的固定修订下载校验。

## 开发验证记录

2026-11-09：新增套件、HTTP 协议、覆盖分析和模拟 Runner 的 CPU 测试；
相关回归 223 项通过。本机三档资产 CPU 预检通过，CUDA 未初始化。
此前混合 rank 内核测试 26 项通过不等于本套件已经通过；真实模型 GPU 冒烟仍待运行。

随后修复了从 `benchmarks/` 启动时的 `No module named 'benchmarks'` 导入错误。
新增清除 `PYTHONPATH` 的独立进程测试，覆盖仓库根目录和 `benchmarks/` 两种导入方式；
相关回归现为 225 项通过。从 `benchmarks/` 使用真实资产路径的 CPU 预检也通过，
生成 12 个请求，CUDA 未初始化。这次失败发生在服务启动前，不代表模型推理失败。

### L40 run2 GPU 结果与离线复核（2026-11-10）

用户实际启动 GPU 0 服务，145.2 秒就绪，完成三阶段请求发送。原检查器报告
`failed`：两个 rank-64 长请求各输出 64 个换行 token（ID 13），被 `.strip()`
规则判作无文本；导致提前跳过最终派发账本收集。这不证明推理后端错误，
但仅凭此也不能证明混合与单请求数值等价或回答质量正常。

离线独立解码确认 12 条拼接文本均与 ID 解码一致，包含这两条真实换行输出。
恢复原始派发日志分析后，12 个 sent/received 匹配、最终排空，无账本错误或覆盖缺失。
三档冷加载、驻留命中、单请求贪心复用一致性、包含三档的真实 active 批次，以及
三档长 prefill 分支条件覆盖均通过。

修订检查策略为 `protocol-and-decoding-v2`：空白输出记警告，新增独立文本解码
核对；即使 HTTP 检查失败也收集派发账本。相关 CPU 回归为 **232 passed**。
修订前后未修改 GPU 推理代码、内核、权重、路由参数或浮点容差。

原始诊断目录：

```text
routing_comparison_results/l40_llama2_inference_smoke/run2/
  dp-llama2-inference-smoke/diagnostics/server_20261110_141219_621674/
```

原始 `inference_smoke_summary.json` 的 `failed` 保留，不改写为成功；
`inference_smoke_reanalysis_v2/summary.json` 为离线复核 **passed，2 条质量警告**，
其中 `original_status=failed`、`offline_reanalysis=true`。同目录另存重分类后
证据及输入文件、tokenizer、分析器 SHA-256 收据，原始输入哈希均未变化。
没有启动第二次 GPU 试验，也不把复核结果写成新的吞吐/延迟实验。

后续需要对另一份诊断目录做同类复核，可在 `benchmarks/` 下调用
`routing_experiment.inference_smoke.reanalyze_smoke(directory)`；只重分类原检查器
明确记录为空白错误、且通过 token 与独立解码检查的条目，不清除其他失败。
已有 `inference_smoke_reanalysis_v2` 时拒绝覆盖。此轮无须仅为换行误判重跑服务。
