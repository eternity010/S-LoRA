# LLaMA-2 / L40 DP Beta 配对对照

本实验验证两个已有系数在正式 DP 请求路径下的适用性，不进行 beta 细粒度搜索。
A=0.00845（旧值），B=0.00954（校准候选 0.00953644 的舍入值）。
保留旧实验默认 beta=0.00845，不修改旧 trace、图或运行记录。

## 套件

| Suite | 配置顺序 | 用途 |
|---|---|---|
| `dp-llama2-beta-pilot-6rps` | A | 单次负载试跑，判断是否已有排队压力 |
| `dp-llama2-beta-ab-6rps` | A → B | 第一个配对轮次 |
| `dp-llama2-beta-ba-6rps` | B → A | 交叉顺序的第二个配对轮次 |

均固定两个独占 GPU、100 个逻辑 adapter、180 秒/1080 请求、每卡 15000 cells，
使用同一份 `azure_llm_http_top100_6rps_180s_modelctx2048_v1.jsonl`，
`rwpt_active`、w1=1、w2=0.4、w3=0、LoRA 比例 0.2，不启用主动复制。
每个配置强制启动新服务，确认初始缓存重置成功，不复用 B→B 之类的前轮服务。
保留既有 Runner 的 45 秒实验间等待、占用检查、共享运行时锁与自身进程组清理。

**6 RPS 只是第一个试跑点，不预设它是 L40 的饱和点。** 先看 pilot，再确定正式
对照负载；若需要其他负载，另配相同 trace 协议，不挑选只对某个 beta 有利的点。
pilot 不充当正式 AB/BA 中的一轮，也不将单次最好结果作为结论。

## 第一步：Pilot

确认两个 GPU 空闲，没有其他 S-LoRA 服务占用共享文件。这里不得使用
`--allow-shared-gpu`，也不要加重型 `--validation-log`；两种设置均会被拒绝。
可用 `--gpu-ids 0,2` 替代 0,1，但四次正式采集须使用相同卡和相同顺序。

```bash
conda activate slora
cd /home/hzheng/S-LoRA/benchmarks

SLORA_REAL_MODEL=/disk14T_2/hzheng/models/llama2-7b-nousresearch \
SLORA_REAL_ADAPTER_DIRS=/disk14T_2/hzheng/models/llama2-adapters/rank16:/disk14T_2/hzheng/models/llama2-adapters/rank64:/disk14T_2/hzheng/models/llama2-adapters/rank128 \
TOKENIZERS_PARALLELISM=false \
python run_routing_comparison.py \
  --suite dp-llama2-beta-pilot-6rps \
  --gpu-ids 0,1 \
  --output-dir routing_comparison_results/llama2_l40_beta/pilot6_run1
```

命令末尾可加 `--dry-run`，只查看配置，不启动 Runner、校验资产或使用 GPU。
本地客户端 `trust_env=false`，无需更改全局代理。

## 第二步：确认负载后跑配对

若 pilot 说明 6 RPS 有代表性，再分别执行下列两轮；否则先讨论负载调整，不盲跑。
始终使用新的输出目录，保留原始数据。下面两个命令在 `benchmarks/` 下执行。

```bash
SLORA_REAL_MODEL=/disk14T_2/hzheng/models/llama2-7b-nousresearch \
SLORA_REAL_ADAPTER_DIRS=/disk14T_2/hzheng/models/llama2-adapters/rank16:/disk14T_2/hzheng/models/llama2-adapters/rank64:/disk14T_2/hzheng/models/llama2-adapters/rank128 \
TOKENIZERS_PARALLELISM=false \
python run_routing_comparison.py \
  --suite dp-llama2-beta-ab-6rps \
  --gpu-ids 0,1 \
  --output-dir routing_comparison_results/llama2_l40_beta/paired6_ab_run1
```

```bash
SLORA_REAL_MODEL=/disk14T_2/hzheng/models/llama2-7b-nousresearch \
SLORA_REAL_ADAPTER_DIRS=/disk14T_2/hzheng/models/llama2-adapters/rank16:/disk14T_2/hzheng/models/llama2-adapters/rank64:/disk14T_2/hzheng/models/llama2-adapters/rank128 \
TOKENIZERS_PARALLELISM=false \
python run_routing_comparison.py \
  --suite dp-llama2-beta-ba-6rps \
  --gpu-ids 0,1 \
  --output-dir routing_comparison_results/llama2_l40_beta/paired6_ba_run1
```

## 输入与客户端检查

- 启动前检查 LLaMA-2-7B 配置及三档 adapter 的声明、Q/K/V/O 结构与本地权重哈希，
  拒绝缺 rank、重复逻辑 alias、错误模型或超长请求；不声称认证训练质量。
- 沿用原 trace 的 adapter ID、到达时间、长度和输出长度。原 trace 不包含实际
  用户文本，仍使用既有 `Hello ` 重复的长度回放语义，不改称真实语义 prompt。
- 预先用本地 tokenizer 编码，保存名义/实际输入长度；请求最大实际总长为 2047，
  不用名义字符长度代替 Router 的 token 数。
- 每条请求通过同一个 HTTP 入口与原 DP 路由，不指定 Worker；检查 HTTP 状态、
  精确 SSE token 数、合法 token ID、有限 logprob 和唯一正确的结束标志。
  特殊 token 或未完成字节片段可能解码为空，性能回放不把空/空白文本当成失败，
  但仍保留原始 token 事件并统计这类输出，不评价回答质量。
- 路由记录须与请求 adapter、实际 prompt 长度、beta、w1/w2/w3、负载指标一致，
  且两个 Worker 均实际接到请求。此处不是另一次完整 GPU 生命周期验证。

当前模板顺序固定为 16/64/128，按旧 alias 构造方式循环映射 100 个逻辑 ID：
请求数分别为 **683 / 224 / 173**，约 **63.24% / 20.74% / 16.02%**。
这是实验指定的 rank 映射，不是 Azure 数据揭示的真实 rank 分布。启动器仍有
既有的注册 alias 尾部多注册行为，本套件只请求前 100 个，并完整保存所用映射。

## 保存与分析

每个配置在独立 `diagnostics/server_*/` 下保存：

- `beta_comparison_manifest.json`：输入、配置、初始缓存重置、GPU 占用快照与源码哈希。
- `beta_comparison_summary.json`：计数、Worker 请求分布、每 30 秒 TTFT、路由时负载
  压力和客户端调度延迟；`near_saturation_assumed=false`，不自动宣称近饱和。
- `request_latencies_beta-*.jsonl`：逐请求时间及原始 SSE token 事件。
- `route_decisions.jsonl`：实际派发与评分输入。

正常性能结果另存 suite 的 `results.jsonl`，其中 config 包含 beta。
CLI 不调用旧的只按 strategy 分组的自动图表，避免把两个 beta 合并成一个系列。
请求或路由检查失败/覆盖不足会非零退出，不保存成正常成功结果；原始证据仍保留。

四次正式运行的 `comparison_fingerprint` 应一致：它包括 trace、模型配置、adapter
权重与映射、GPU、池/路由参数及相关源码，只排除 beta 和试验标签。基座完整
权重不在每次启动前重哈希，依赖此前下载验证；也未持续监控其他 GPU 使用者。
同指纹是必要条件，不是时间/硬件条件完全一致的充分证明。

观察吞吐、P90 TTFT、总延迟、Worker 分配及 TTFT 是否随时间增长；同时检查
`schedule_delay_p90_s`，避免把客户端发送不及时误认为服务排队。路由压力是
beta 相关的代理量，不是 GPU 利用率或精确剩余执行时间。两轮配对只能用于
初步稳定性判断，不能宣称统计显著性或 beta 普遍最优。

## 开发验收

2026-11-10：相关 CPU 回归 **317 passed**。覆盖 AB/BA 顺序、逐配置 fresh server、
配对指纹、严格 token/路由检查、错误输入、失败证据保留及 dry-run。
本机真实资产和 1080 请求的 CPU 预检通过，A/B 输入指纹相同，未初始化 CUDA。
尚未实际启动该套件的 GPU 试跑或提交 Git。
