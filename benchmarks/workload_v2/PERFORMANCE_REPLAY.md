# 新版性能回放

日期：2026-11-11。客户端为 `performance_replay.py`，完整运行器为
`performance_run.py`，协议为 `managed-performance-v1`。
单轮完整运行器已通过 L40 真实 GPU 回放验收。
2026-11-15 新增 `--w2-values` 单次启动、多轮热更新入口，CPU 验收通过，
真实 GPU 连续轮次验收仍待进行，见 [W2_SWEEP.md](W2_SWEEP.md)。
`--dry-run` 不启动服务或查询 GPU；`--run` 显式启动完整实验。
预检及底层客户端摘要仍标记 `performance_result=false`；完整轮次是否有效以
运行目录的顶层 `summary.json` 为准。不关联数据库，不修改既有 beta 套件。

## 已完成

- 复用已验收功能入口的 CPU 资产/冻结文件预检、实际 tokenizer 长度和 catalog
  alias 映射，读取 manifest 的速率/回放时长，不重采样标签、不裁剪输入输出。
- 准备 RR、QL、TC/RWPT waiting/active 的实际配置以及 beta/w1/w2/w3，默认
  beta=0.00954、w2=0.4 只是候选设置，不表示已经证明性能最优。
- 精确请求计划哈希和输入指纹包含数据、模板/tokenizer、配置及客户端源码身份；
  防止预检后意外改写请求。它们不是跨方法可比性的自动判决或安全签名。
- 原生 `/generate_stream` 严格 HTTP/SSE 客户端，复用一个连接池、按原到达时间
  并发派发，不使用代理环境、不重试、不跟随重定向，不在计时期间读写文件。
- 检查单行 JSON、空行分隔的原生 SSE 事件；支持 LF/CRLF 和传输层分片，检查
  精确输出数、合法 token ID、有限 logprob、唯一正确的结束标志。拒绝截断事件、
  多 data 行等不属于本后端格式的输入，不声称支持全部通用 SSE 格式。
- 记录完整单调时钟时间、HTTP 状态及失败；取消时保留已开始请求并清理自身任务。
  token 证据只保留 id/text/logprob/finished，未校验的额外服务端元数据不入记录。
- 全部响应排空后再独立 tokenizer 解码核对，并计算指标；空/空白文本保留质量
  警告，不因此跳过 token/解码检查，也不把它当作回答质量通过。

## 可运行的 CPU 入口

CLI 必须二选一传 `--dry-run` 或 `--run`。以下预检命令不创建结果目录：

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.performance_replay \
  --dry-run --gpu-ids 0,1 \
  --trace traces/w00_seed2027_production_reference_6rps.jsonl
```

可通过 `--routing-strategy`、`--load-metric`、`--beta`、`--w1/--w2/--w3`、
`--num-token` 准备配置，非法或非有限值会拒绝。没有共享 GPU 开关；GPU ID 在
这里仅作配置合法性检查，不确认真实设备存在、空闲或独占。

Python API `prepare_plan` 返回 config/plan/tokenizer；`replay_requests` 可对已存在的
原生 HTTP 服务回放，`summarize` 在排空后校验和统计。此阶段 API 的服务启动、
GPU 独占、路由配置、缓存初态及数据保存均由调用者负责，不能把它当成已具备
这些保障的正式运行器；下节的 `--run` 才统一管理它们。取消会抛出 CancelledError，调用者可传空 `records` 列表
以保留已开始请求，不能把一次中断后的部分结果当作成功轮次。

## 完整实验入口

先选择空闲的物理 GPU。正式性能测量不接受共享 GPU，也不会终止外部任务：

```bash
conda activate slora
cd /home/hzheng/S-LoRA

TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.performance_replay \
  --run --gpu-ids 0,1 \
  --trace traces/w00_seed2027_production_reference_6rps.jsonl \
  --routing-strategy adapter-aware --load-metric rwpt_active \
  --beta 0.00954 --w1 1 --w2 0.4 --w3 0
```

不要同时设置限制设备的 `CUDA_VISIBLE_DEVICES`，设备选择交给 Runner。
默认输出 `/home/hzheng/rankflow-results/runs/run-<UUID>/`；同一数据重复运行生成
不同目录。也可用 `--output-dir` 指定一个**尚不存在**的目录；不覆盖历史结果。
更换 `--trace` 即按 manifest 中的实际速率和时长回放，不另传 duration/RPS。

对比 RR 使用 `--routing-strategy round-robin`；QL 使用 `adapter-aware` 加
`--load-metric queue_length`；`dLoRA-Style` 外部编排基线使用 `--load-metric active_requests --routing-capacity 4.0 --resource-routing-mode off --replication-mode dlora`；TC-Active 使用 `token_count_active`，等待态消融用
`token_count` 或 `rwpt`。对比时保持 trace、物理 GPU、pool 和其他资源设置一致。
beta/w2 是候选配置，不自动搜索，也不声称最优。

### 三层协同路由与动态副本参数（Layer 1 / 2 / 3）

当前正式消融（见 [HETERO_RANK_BURST.md](HETERO_RANK_BURST.md) 与总入口 [docs/README.md](../../docs/README.md)）额外支持以下开关，均默认关闭以确保既有基线零行为变化：

- `--routing-capacity <float>`：显式传入单卡标定算力容量（L40 + LLaMA-2-7B 标定值 `8993.4`，见 [CAPACITY_CALIBRATION.md](CAPACITY_CALIBRATION.md)）；
- `--resource-routing-mode {off,guard}`（默认 `off`）：启用 Layer 2 保亲和统一显存池准入护栏；启用后顶层 `summary.json` 自动记录 `resource_routing` 遥测块（`comparable_coverage`、`same_cache_switches`、`cache_break_switches`、`blocked_cache_breaks` 等）；
- `--replication-mode {off,conflict,popularity,dlora}`（默认 `off`）：启用 Layer 3 或外部基线动态副本机制（`conflict` 为冲突驱动预算感知终版，默认 `kv_headroom=2048` / Worker 滞回 `1024`、`window=4.0s`、`protection=8.0s`；`popularity` 为纯 QPS 热度复制对照基线，4s 窗口 `>= 4` 次即按 QPS 排序复制且无 KV 余量门控/4s 孤本护盾；`dlora` 为 OSDI'24 `dLoRA-Style` 外部基线，全局 `4.0s` 重均衡节拍 + 90% 池占比 / 请求数失衡双触发 + 10s 窗请求份额缺口选副本且无 KV/孤本护盾）；启用后顶层 `summary.json` 自动记录 `replication` 与 `worker_preload_stats` 遥测块。

完整三层推荐命令示例（正式双 L40 配置）：

```bash
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.performance_replay \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --dataset benchmarks/workload_v2/outputs/azure_llama2_v2_hetero_rank_burst_200s \
  --trace traces/w00_seed2027_hetero_rank_burst_200s_5rps.jsonl \
  --routing-strategy adapter-aware --load-metric rwpt_active \
  --w1 1.0 --w2 0.4 --routing-capacity 8993.4 \
  --resource-routing-mode guard --replication-mode conflict \
  --num-token 15000 \
  --output-dir /home/hzheng/rankflow-results/runs/<exp_name>
```

可选的启动优化 `--cpu-adapter-cache` 默认关闭；初版只复用 Worker 内的 CPU
权重准备结果，不合并逻辑 adapter 的 GPU 状态，出错回退旧加载器。
它已通过当前双 L40 配置的真实 GPU 启动与回放验收。开关和实际回退情况均记录在结果中；
启用/回退边界和验证协议见 [CPU_ADAPTER_CACHE.md](CPU_ADAPTER_CACHE.md)。

生命周期：CPU 资产及计划预检、申请既有运行锁、检查端口和 GPU 独占、启动
fresh server、确认实际配置、确认缓存清空及 Worker 空闲、定时回放、完整响应
校验、等待新鲜的 Worker/派发账本排空回执、清理自身服务进程组、保存结果。
不使用旧 `successful_requests` 派发计数代替客户端推理完成数。

仅在设置专属运行 ID 时，服务端才附加轻量配置/状态回执；不开启逐请求路由、
生命周期或内存诊断日志。回执检查实际 model、原生模板 alias 映射、Worker/Router
beta、路由配置、pool、拓扑、缓存有效性、进程身份及状态新鲜度。原 launcher 会
注册完整模板组：100 个逻辑 adapter 对三模板时注册 102 个 alias，回放仅用前 100。
服务端实际 batch/input/total-length 等上限也记录在回执，不是新增的调参选项。

回放前、回放中默认每 5 秒、回放后采样 CUDA 进程归属。选中设备出现外部任务、
自身进程使用错误设备、缺少自身 CUDA 上下文或观测失败，均使结果失效。
这是采样检查，不是系统级 GPU 预留，无法排除采样间隙的短暂干扰；正式测量仍
需要协调独占。未选中 GPU 上的其他任务不因此被禁止。

`--startup-timeout` 默认 4200 秒；`--request-timeout` 为每请求默认 600 秒，
含排队/响应；`--drain-timeout` 为回执等待默认 60 秒；`--gpu-poll-interval`
默认 5 秒，最小 1 秒。这些不是 offered window 的截断选项。

```text
run-<UUID>/
  manifest.json            配置、数据/源码指纹、Git 身份、依赖及运行协议
  summary.json             最终状态、指标及 performance_result 的唯一权威
  request_records.jsonl    每请求时间、状态和规范化 token 证据
  server_receipts.json     回放前后服务端配置及排空回执
  gpu_observations.json    采样到的 CUDA 进程归属与异常
  logs/                   Runner 的服务日志
```

文件以同目录临时文件、fsync 和原子替换保存；启动前先写 running 摘要。
正常完成、全部客户端/回执检查通过且自身服务已清理，顶层才标记
`status=completed, performance_result=true`。常规回放中，HTTP 响应头前的连接断开或
套接字写入失败可降级，预算为计划请求数的 1%（向下取整），最多 3 条。失败请求
保留原始记录且不重试。确认 Worker 排空后保存路由及缓存统计，状态为
`degraded, performance_result=false`，退出码为 0。`w2` 扫描会继续下一轮，整批标为
`degraded`。失败或中断仍尽可能保存已开始请求和诊断。SIGINT/SIGTERM 会取消并等待自身请求、清理服务，
退出码分别为 130/143。磁盘故障可能阻止保存；SIGKILL/掉电无法保证保留内存中
尚未落盘的请求。没有最终有效摘要的目录不得纳入正式性能统计。

吞吐/TTFT/延迟来自下节客户端口径；服务启动、结束后的独立解码检查及清理时间
不计入吞吐分母。缓存命中率为 `hits/(hits+misses)`，未知观测单独保存，已知
观测为零时填 null；它是路由缓存观测率，不是内核执行时间或回答质量指标。

## 时间与指标口径

指标协议版本 `client-metrics-v1`；时间全部为秒。前置 prompt 构造在计时窗口外。
每条请求的相对时间都来自 monotonic，UTC 时间只用于标记开始，不参与相减。

| 字段 | 定义 |
|---|---|
| `send_delay_s` | 发起 POST 的协程开始时间减计划到达时间；不等同于网卡实际发包时间 |
| `ttft_s` | POST 开始至首个通过校验、以空行结束的完整 token SSE 事件；不把 heartbeat 当 token |
| `latency_s` | POST 开始至 HTTP 响应 EOF，包含等待与流结束；不是纯 GPU 执行时间 |
| `benchmark_time_s` | 从回放起点至全部响应结束，且至少覆盖 manifest 的完整 offered window |
| `throughput_rps` | 协议、解码、身份和时间均通过的请求数 / benchmark_time_s |
| TTFT/延迟均值及 P50/90/95/99 | 仅通过校验的成功请求；分位数为 linear interpolation |
| 发送迟延均值及分位数 | 身份唯一、调度字段有效的全部已尝试请求，包括失败请求 |

等待最后的 offered window 结束，避免最后请求过早结束导致吞吐分母偏小。
HTTP 错误状态、截断、解码错误、漏失/重复请求和异常计时都会使摘要 `status=failed`，
不会把失败轮伪装成有效结果。失败摘要仍提供诊断计数/指标，不能不加说明地汇总。
缺失分位数是 null，不填 0；未实现/未输出旧的 strip throughput。
客户端逐事件解析仍有开销，独立文本解码在计时结束后执行。
后续入库应登记本协议口径，不能直接冒用未经核对的旧指标定义。

## 客户端 CPU 验收结果

新增 **62 项专项测试**，包括临时 localhost HTTP/SSE 服务的真实网络收发；
不是全部依靠 mock。覆盖正常/UTF-8 分片/CRLF、心跳、HTTP 500/重定向、
缺失或提前结束、异常 ID/logprob、截断/多 data 行、超时不重试、并发与连接复用、
代理隔离、取消清理、独立解码、重复/未知身份、指纹变化及精确指标公式。
将 RuntimeWarning 作为错误运行，通过；余下警告来自已有绘图库/依赖弃用提示。
包含既有数据集、trace、Runner、配置、推理、beta 和 GPU 验证框架的相关 CPU
回归共 **460 passed**，未运行 GPU 内核测试或真实模型推理。

对真实资产另做 `w00 / seed2027 / production_reference` 的三速率 CPU 预检：

| RPS | 请求 | 回放窗口 | adapter | 实际输入长度种类 |
|---:|---:|---:|---:|---:|
| 6 | 1440 | 240 s | 100 | 818 |
| 8 | 1440 | 180 s | 100 | 818 |
| 10 | 1440 | 144 s | 100 | 818 |

三份 trace 的请求形状和 adapter 序列一致，只改变到达时间。每份 rank-16/64/128
请求数均为 115/756/569。预检以异常哨兵禁止 CUDA 初始化、Runner 实例化和
HTTP ClientSession 创建，前后 `torch.cuda.is_initialized()` 均为 false。
源 CSV 科学审计复用已有通过报告；本次重查冻结文件、模板与 tokenizer 等身份，
不重新认证基座全量权重或重复完整 CSV 审计。当时数据库为 81 条数据集、0 条运行；
后续已手动登记完成轮次，不代表 Runner 自动入库。

预检记录：
`/home/hzheng/rankflow-results/cpu-validation/performance-client-20261111T085858Z/preflight_report.json`。

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  benchmarks/workload_v2/tests/test_performance_replay.py -W error::RuntimeWarning
```

## 完整运行器 CPU 验收与待办

完整运行器测试使用 fake Runner/GPU 观测，不加载模型。覆盖正常运行、RR/QL/TC
配置、缓存重置、陈旧/跨运行回执、GPU 干扰/观测失败、端口占用、中断取消、
清理及落盘失败、环境恢复、唯一目录和服务端默认关闭回执。
客户端和完整运行器专项测试共 **120 passed**，包含最后新增的 6 项边界测试；
RuntimeWarning 按错误处理，未启动 GPU 模型服务。

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  benchmarks/workload_v2/tests/test_performance_replay.py \
  benchmarks/workload_v2/tests/test_performance_run.py -W error::RuntimeWarning
```

上述 CPU 验收本身不能推断真实吞吐；单轮完整入口后续已通过真实 GPU 回放。
新增 w2 复用入口的 GPU 连续轮次仍须独立验收，不能由单轮结果替代。
数据库自动关联、beta 套件迁移和批量套件编排继续暂缓。
