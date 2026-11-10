# LLaMA-2 多 Worker GPU 正确性验证

套件：`dp-llama2-multiworker-smoke`，默认两张 GPU、每卡一个独立模型副本，
共用 HTTP 入口和正常的 adapter-aware Router。这是数据并行服务验证，
不是将一个模型切分到多卡的 tensor parallel 验证，也不是性能实验。

## 启动命令

默认要求所选 GPU 空闲，且没有其他 S-LoRA 进程使用共享运行时文件。脚本保留
占用保护与全局运行时锁，不结束他人的进程；退出时仅清理本次服务进程组。
只执行下面代码块，不带终端提示符或旧运行日志。

```bash
conda activate slora
cd /home/hzheng/S-LoRA/benchmarks

SLORA_REAL_MODEL=/disk14T_2/hzheng/models/llama2-7b-nousresearch \
SLORA_REAL_ADAPTER_DIRS=/disk14T_2/hzheng/models/llama2-adapters/rank16:/disk14T_2/hzheng/models/llama2-adapters/rank64:/disk14T_2/hzheng/models/llama2-adapters/rank128 \
TOKENIZERS_PARALLELISM=false \
python run_routing_comparison.py \
  --suite dp-llama2-multiworker-smoke \
  --gpu-ids 0,1 \
  --output-dir routing_comparison_results/l40_llama2_multiworker_smoke/run1
```

`--gpu-ids 0,2` 使用 GPU 0/2，自动配置两个 Worker；逻辑 Worker 0/1 分别对应
GPU 0/2。三卡可改为 `--gpu-ids 0,1,2`，并使用另一个输出目录。
不用同时传 `--num-workers`，避免与 GPU 数不一致。单卡仍使用原套件
`dp-llama2-inference-smoke`；多卡套件拒绝仅一张卡。
命令末尾加 `--dry-run` 可查看配置，不检查资产、占用或启动服务器。
本地请求不读取代理环境变量。

### 显式允许共享 GPU

可在上述 Python 命令中加入 `--allow-shared-gpu`，允许所选卡已有其他计算进程。
建议使用独立输出目录，例如 `l40_llama2_multiworker_smoke/run1_sharedgpu`。
默认仍禁止共享，不自动结束或暂停任何外部进程；此开关不绕过另一个 S-LoRA
服务检查或全局运行时锁，也不修改内存池大小、模型精度或进程清理边界。

配置/结果与冒烟摘要保存 `allow_shared_gpu=true`，共享与默认模式的 checkpoint
ID 不同。`logs/gpu_preflight_*.json` 保存选中 GPU 上当时的计算进程 PID，
冒烟 manifest 同时保存该快照；这是启动时观测，不保证后续仍有相同显存余量。
共享模式不预留显存或隔离计算，可能发生 OOM、请求超时或批次覆盖不足。
可用于协调后的功能验证；吞吐、延迟和 rank 代价校准应在独占条件下另行测量。

## 实际请求安排

设 N 为 Worker 数。启动一次服务，确认所有 Worker 的缓存重置完成，三个阶段
按组发送，每组 HTTP 请求完成并确认所有 Worker/派发账本排空后再继续。

| 阶段 | 请求数 | 发送与路由设置 |
|---|---:|---|
| cold_load | 3N | 分别对 rank-16/64/128 各并发 N 个短请求，临时 w1=0 |
| resident_reuse | 3N | 同 adapter/prompt 再各并发 N 个短请求，仍为 w1=0 |
| mixed_long | 6N | 恢复原配置 w1=1、w2=0.4，再并发发送每档 2N 个长请求 |

双卡共 **24 请求**，三卡共 **36 请求**。短请求输出 32 token，长请求输出 64。
本机短/长 prompt 为 9/258 token，运行时重新编码核对。每卡池大小 8192 cells，
三档 adapter 合计 832 cells，使用每档同一个逻辑 alias，不复制下载权重。

### 为什么暂时关闭缓存奖励

在原配置下，串行请求容易持续命中同一 Worker，不能证明每卡都处理过三档 rank。
准备阶段仅临时将 w1 改为 0，仍通过原 Router、RWPT Active 和因果派发账本走
真实请求链路，利用并发请求压力进行分散；不新增定向 Worker 的旁路接口。
每次修改均等待既有 API 确认，记录到 `routing_updates`，并核对实际请求的路由权重。
进入长混合阶段前恢复完整原配置；准备失败也会尝试恢复，恢复失败明确记为错误。
不重置统计或派发序列，不把准备阶段的 w1=0 当作正式性能实验参数。

自然派发不能保证每次都产生完整覆盖。脚本只认日志实际见证，不用预期分配结果
冒充证据；某卡漏掉 rank 或混合批次即报告覆盖不足，不强制路由或自动加压重试。

## 通过标准

- 每个 Worker 都实际完成三档 rank 的冷加载和驻留复用，路由记录见证 miss/hit。
- 同一个 Worker、同一 rank 的冷加载与复用贪心 token ID 相同；不要求不同 Worker
  之间或单请求与混合批次之间 token 逐一相等。
- 每个 Worker 都出现包含 rank-16/64/128 的真实 active 批次。
- 每个 Worker 的三档 rank 均出现在满足长 Triton prefill 分支条件的已完成批次中：
  至少两条序列、最大 rank 至少 64、最大输入长度至少 200。
- HTTP 成功，输出 token 数/结束标志正确，ID 合法、sampled-token logprob 有限，
  独立 tokenizer 解码与 SSE 文本一致；纯空白为质量警告，丢文本或解码错误仍失败。
- 每条请求的路由、Worker 接收/结束、生命周期中的 Worker/rank/adapter/prompt
  长度一致；全局仅一次接收和结束，不能通过换个 Worker 的日志抵消错投。
- 所有 Worker 的派发确认及 optimistic 账本核对通过，最终各卡均排空。
- 缓存奖励临时关闭和恢复均确认，长阶段实际路由使用原参数。

单卡总计成功或全局 union 覆盖三档不能替代逐卡覆盖。

## 结果位置与解释

```text
routing_comparison_results/l40_llama2_multiworker_smoke/run1/
  dp-llama2-multiworker-smoke/diagnostics/server_*/
    inference_smoke_summary.json
    inference_smoke_evidence.json
    inference_smoke_manifest.json
    worker_0.jsonl
    worker_1.jsonl
    worker_router.jsonl
    route_decisions.jsonl
```

三卡另有 `worker_2.jsonl`。摘要的 `worker_coverage` 按逻辑 Worker 展示冷加载、
复用、长 prefill ranks 和混合 active 批次是否覆盖。manifest 保存 GPU 映射、
资产检查和相关源码哈希；evidence 保存每次路由配置调整和完整请求证据。

`passed` 为检查及逐卡覆盖通过；`incomplete` 为覆盖不足；`failed` 为协议、
数值代理检查、路由/日志不一致或运行错误。后两者均非零退出，先检查证据。
纯换行警告仍保留，不因此放宽 token 计数或文本一致性标准。

界面的 1 RPS/120 秒来自通用配置：实际按上表分组，120 秒是每组请求/检查等待
的超时，不是全轮时长。结果标记 `performance_result=false`，CLI 跳过性能作图。
不证明完整 logits 数值等价、语义质量、真实淘汰/故障恢复或性能提升，也不替代
L40/LLaMA-2 的 beta 校准。本套件不修改生产路由公式或旧实验默认配置。

## 开发验证

2026-11-10：相关 CPU 回归 **269 passed**，覆盖双/三 Worker 计划、逐卡缺测、
错投、权重未恢复、失败分支恢复及独立进程启动路径。清除 PYTHONPATH 后，
真实本机资产 CPU 预检生成双卡 24/三卡 36 请求，CUDA 未初始化。
原单卡 run2 已保存证据继续复核通过，没有覆盖原文件或启动 GPU。
此时多卡真实 GPU 验收尚未运行；后续实跑结果见下节。

同日新增显式共享 GPU 开关、配置与占用快照记录，相关 CPU 回归增至
**276 passed**；覆盖共享许可、默认拒绝、未知卡拒绝、锁仍生效、配置持久化及
完整 CLI/Runner 参数传递，未启动 GPU 实验。

## 双卡共享 GPU 实跑通过（2026-11-10）

用户运行 `run1_sharedgpu`，GPU 0/1、两个 Worker，服务 115.2 秒就绪。
启动快照记录 GPU 1 上已有 PID 3599313，开启 `allow_shared_gpu=true`。
这不是独占环境，不能将本次通用吞吐/延迟指标用于论文性能对比。

原始诊断目录：

```text
routing_comparison_results/l40_llama2_multiworker_smoke/run1_sharedgpu/
  dp-llama2-multiworker-smoke/diagnostics/server_20261110_154258_671032/
```

原始 `inference_smoke_summary.json` 为 **passed**，无 errors 或 missing_coverage。
本次不是将失败日志离线重分类：服务器运行结束时即通过；再次独立分析已保存证据
得到完全相同的摘要，manifest 的 10 项源码哈希与复核时文件全部一致。

| 检查 | Worker 0 / GPU 0 | Worker 1 / GPU 1 |
|---|---|---|
| 接收/成功结束请求 | 12 / 12 | 12 / 12 |
| 冷加载 ranks | 16/64/128 | 16/64/128 |
| 驻留复用 ranks、贪心一致性 | 全部通过 | 全部通过 |
| 实际包含三档 rank 的 active 批次 | 已见证 | 已见证 |
| 满足长 Triton-prefill 分支条件的 ranks | 16/64/128 | 16/64/128 |

24 个 HTTP 请求均通过输出 token 数、结束标志、合法 ID、有限 sampled-token
logprob 和独立 tokenizer 文本解码核对。保留 **4 条 rank-64 长请求纯换行警告**，
不将它们记为语义质量通过，也不据此断言完整模型数值等价。
准备阶段 w1=0 和混合阶段恢复 w1=1、w2=0.4 均已确认，期间不重置统计。

原始派发日志独立复核：sent=24、received=24，无错误、无覆盖缺失；接受 1344
次 Worker 上报，其中 8 次保留未被确认水位覆盖的 optimistic 贡献，最终已排空。
服务 PGID 3602277 已无进程；外部 PID 3599313（SGLang scheduler）复核时仍运行。
本轮未启动额外 GPU 任务、修改原始结果或提交 Git。

本次完成的是这组真实权重和请求下的**双卡功能验收**；三卡仍只通过 CPU 计划测试，
独占性能基线、rank 代价校准、完整 logits 等价和故障恢复不在本轮结论内。
