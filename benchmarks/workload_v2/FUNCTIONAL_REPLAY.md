# 新数据集全量功能回放

入口 `python -m benchmarks.workload_v2.functional_replay`，从仓库根目录启动。
复用既有 Runner 的 GPU 占用保护、共享许可、运行时锁和本次进程组清理；
复用严格 SSE token/结束标志/logprob 检查与 Router 派发确认检查。
独立入口不修改旧套件，不查询/写入实验数据库，也不生成性能汇总或图。

## 默认输入

- Release 1 的 `w00_seed2027_production_reference_6rps.jsonl`。
- **全部 1440 个请求**，100 个逻辑 adapter，rank 16/64/128。
- 保留原到达时间、输入/输出长度、adapter 标签；回放窗口 240 秒，不截短输出。
- 双卡数据并行，15000 cells/卡，RWPT Active，w1/w2/w3=1/0.4/0。
- 本入口 beta=0.00954 来自 L40/LLaMA-2 的候选校准值，不修改旧默认 beta。
- 通用 config 中的 alpha 是兼容占位，不参与本入口的请求生成；rank 内热度按
  冻结数据集的 Zipf-1 标签回放，不重新采样。
- 模型、tokenizer 与三档模板位置来自 manifest，不依赖外部 shell 的资产变量。
  启动时临时固定 PATH 至当前 Python 环境、PYTHONPATH 至仓库路径，退出后恢复。

## 命令

```bash
conda activate slora
cd /home/hzheng/S-LoRA

TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.functional_replay \
  --gpu-ids 0,1 \
  --allow-shared-gpu \
  --output-dir "/home/hzheng/rankflow-results/runs/workload-v2-functional-$(date +%Y%m%d_%H%M%S)"
```

去掉 `--allow-shared-gpu` 则要求所选卡没有其他计算进程。共享不预留显存，不保证
计算隔离，可能发生 OOM/超时，不能用于性能判断。入口不会结束外部进程。
`--dry-run` 只做 CPU 预检，不初始化 CUDA 或启动服务，不要求输出目录。
输出目录必须不存在，避免覆盖已有证据。`--request-timeout` 默认 600 秒/请求，
也是最终排空等待的上限；整个运行还包括模型加载、240 秒回放和尾部排空。

`--dataset` 可指定其他 release 目录；`--trace` 必须是其 manifest 中的 trace_path，
例如 `traces/w00_seed2027_balanced_8rps.jsonl`，不能只填文件名。速率和回放时长从
条目读取，不能沿用旧 180 秒配置。其他片段/场景尚未因此自动完成 GPU 验证。

## 检查范围

- 要求已有源数据审计通过且 manifest 匹配；重查全部冻结文件哈希。
- 三档 native 模板配置/权重、tokenizer 文件及模型配置身份一致。
- catalog 必须与启动器生成 alias 的顺序一致，100 个 adapter 均在 trace 中出现。
- 所有实际使用输入长度重新编码核对，精确 prompt_recipe，不使用旧 Hello 重复配方。
- 每个 HTTP 输出数量、末尾结束标志、合法 token ID、有限 sampled-token logprob。
- 每个请求的 token ID 由独立 tokenizer 解码，与流式文本逐字核对。
- 客户端、Router、Worker 接收和终止均无漏失/重复，rank/adapter/原始输入长度一致。
- 生命周期请求身份和接收位置一致；各 Worker 确实收到请求，全部派发账本最终排空。

纯空白/空文本作为质量警告保留；不因此绕过 token 数/解码/结束标志检查。
本工具不比较完整 logits，不证明语义质量、跨设备逐 token 等价或速度提升。
不要求每个 Worker 覆盖 100 adapter 或每档每个批次：完整 trace 正常派发，不强制
改变路由制造覆盖；本次覆盖报告按实际见证输出。

## 结果文件

```text
functional_replay_manifest.json   输入计划、配置、GPU 快照和源码指纹
functional_replay_summary.json    功能性通过/失败，performance_result=false
request_records.jsonl            全部请求及 SSE token 证据
logs/                           服务日志与 GPU 预检快照
diagnostics/server_*/            Router、Worker 生命周期与派发日志
```

不创建普通 `results.jsonl`，不打印吞吐/延迟排行榜。时间仅用于请求完整性检查，
不是性能结果。启动失败或中断也保存失败摘要，不覆写之前的运行。

## CPU 验证

新增 27 项测试：完整输入计划、精确长度、目录/文件身份、错投、丢失/重复请求、
token 截断/非有限 logprob/错误解码、配置漂移、生命周期身份，以及启动失败清理、
独立输出和子进程 Python 环境一致性。含现有数据集、trace、Runner、配置、推理、
beta 和 GPU 验证框架的 CPU 回归共 398 项通过；这些测试不启动 CUDA。

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  benchmarks/workload_v2/tests/test_functional_replay.py
```

## 首轮真实回放结果（2026-11-10）

双卡 GPU 0/1，共享许可开启，实际目录：

```text
/home/hzheng/rankflow-results/runs/workload-v2-functional-20261110_210332/
```

原始摘要直接 **passed**，1440/1440 请求完成，errors/missing_coverage 为空。
100 个逻辑 adapter 全覆盖，独立解码及精确输入/输出长度检查通过。

| Worker / GPU | rank-16 | rank-64 | rank-128 | 合计 |
|---|---:|---:|---:|---:|
| 0 / 0 | 56 | 418 | 255 | 729 |
| 1 / 1 | 59 | 338 | 314 | 711 |
| 总计 | 115 | 756 | 569 | 1440 |

两张卡均实际处理三档 rank，派发 sent/received=1440/1440，最终排空。
299 个请求输出纯空白/空文本，作为质量警告保留，不作为语义质量证明。
这来自固定 token 长度的构造 prompt，不能据此断言 adapter 已适合真实应用。

关闭服务后重新读取原始记录并独立检查，除 accepted_reports 从 9199 增至 9227
外，完整摘要一致；新增 28 次是原摘要保存后、进程退出前的上报。
最终派发检查仍无错误、无缺失，1218 次未确认水位下的 optimistic 贡献保留。
11 项运行源码指纹匹配。补充复核与产物哈希写入
`functional_replay_reanalysis.json`，未改写原始摘要。本次进程组 3941714 已清空。

此前 `workload-v2-functional-20261110_210217` 在发送请求前失败：启动器的裸
`python` 解析到 base 环境，无法导入 slora。失败证据保留。新入口已固定子进程
解释器 PATH 与仓库 PYTHONPATH，并增加环境一致性测试；未改动公共启动器。

本次只验证一个开发 trace 的功能链路，不代表其他 80 个 trace 已通过 GPU 回放，
也不是独占性能验证、完整 logits 对齐或缓存淘汰机制的专项验收。
数据库仍为 81 个数据集条目、0 个运行条目，没有自动关联或导入本轮结果。
旧套件、默认 beta、冻结数据集和历史图表均未修改。
