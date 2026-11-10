# CHECK-02：真实淘汰后的缓存集合一致性

这是独立的 GPU 正确性验证，不是性能实验。旧的 `dp-gpu-fix-validation`
不要求真实淘汰，不能替代本套件。2026-11-09 已通过 L40 单 Worker run2，
真实结果及范围见末尾；这里的运行方法保留以供复验。

## 运行

先检查配置，不启动模型、不创建结果目录：

```bash
conda activate slora
cd /home/hzheng/S-LoRA/benchmarks
python run_routing_comparison.py \
  --suite dp-cache-residency-validation --gpu-ids 2 --dry-run
```

确认 GPU 2 空闲、没有其他使用共享运行文件的 S-LoRA 服务后执行；若卡号
不同，仅替换 `--gpu-ids`。本套件必须使用一张卡、一个 Worker：

```bash
SLORA_MODEL_ROOT=/home/hzheng/models \
python run_routing_comparison.py \
  --suite dp-cache-residency-validation \
  --gpu-ids 2 \
  --output-dir routing_comparison_results/l40_check02_cache_validation/run1
```

保留 Runner 原有 GPU 占用检查、共享运行文件互斥及自身进程组清理逻辑。
不要为启动验证而结束其他人的服务。复验请使用新目录，不覆盖失败证据。

默认参数：32 个逻辑 adapter、4096-cell 内存池、`rwpt_active`、w1=1、
w2=0.4、beta=0.00845、max_lora_ratio=0.2，不启用主动复制，不调参。
`duration=120` 是每条控制操作/上报等待或短请求的超时，不是压测时长。
模型沿用 `$SLORA_MODEL_ROOT/llama-7b`；需要可加载的 rank-16、rank-64
adapter 模板。别名复用现有模型文件，不复制磁盘权重，但加载会占用 CPU/GPU 内存。

## 验证过程

1. 请求排空后重置缓存，确认后端、Worker、Router 三者均为空且有效。
2. 通过生产预加载入口逐一装入 rank-64 别名，保护时长为 0。4096-cell
   池需要 15 个别名，占 3840 cells；每步检查驻留、缓存目录和上报。
3. 通过普通 `_load_adapters()` 加载一个新的 rank-16 adapter，触发
   `InferAdapter.load_adapters()` 内部的真实阈值淘汰。比较操作前后的实际
   `adapter_cells_by_dir`，按真实集合差选择被淘汰的 A，不预先假定淘汰顺序。
4. 检查释放/分配 cells 的平衡，并等待相应 Worker 上报序号被 Router 应用。
   这不是固定睡眠后比较，也不要求预分配内存池的进程显存读数下降。
5. 对 A 发送短 HTTP 流式请求：必须是已知未命中、缓存奖励为 0，并完整收到
   16 个输出 token。排空后重新比较三个集合。
6. 再请求 A：验证已知命中/复用、缓存奖励及 16 个输出 token。排空后检查集合。
7. 最后重置，确认三个集合为空且有效。

底层普通加载的内部阈值当前以整个内存池的 90% 为基准；请求完成后的主动
淘汰则使用 max_lora_ratio 上限。本套件故意通过排空状态下的预加载填充内存，
触达前一条路径，不经过请求准入预算。这不代表普通 trace 下存在同样的驻留
比例或淘汰频率。实际池大小从后端读取，别名不足时不能记为通过。

控制文件仅位于本次启动的诊断目录。只有专用 workload 设置的
`SLORA_CACHE_VALIDATION=1` 与验证日志同时存在时，Worker 才处理控制命令；
普通 `--validation-log` 不开启它。没有增加公共 HTTP 控制接口。
命令带唯一 ID，只接受已注册 adapter，忙碌 Worker 拒绝操作，超时不自动重发。
观察探针只读取后端和现有 Worker 状态，**不会刷新缓存元数据来修补现场**。

## 输出与判定

套件下 `diagnostics/server_<时间>/` 中：

- `cache_validation_manifest.json`：参数、模型位置、16 份关键源码 SHA-256。
- `cache_validation_evidence.json`：各步后端/Worker 快照、Router 已应用上报、
  真实淘汰集合所需的前后证据，以及两次 HTTP 的逐 token 数量和路由决策。
- `cache_validation_summary.json`：`status`、错误、缺失覆盖、被淘汰的目录及检查数。
- `worker_0.jsonl`、`worker_router.jsonl`、`route_decisions.jsonl`：原始运行证据。
- `cache_command_0.json` / `cache_result_0.json`：控制命令与最近一次回执。

`passed` 要求真实内部淘汰、三方一致、正确未命中/复用、完整请求及清空均成立。
没有观察到淘汰、缺少复用等覆盖为 `incomplete`；集合不符、过期上报、请求失败
或账目损坏为 `failed`。后两者均以非零退出码结束并保留诊断。
若完成时的正常淘汰策略又移除了 A，不能声称验证了复用，结果为覆盖不足。

`performance_result=false`，CLI 跳过常规性能分析；结果中的吞吐/延迟只来自
少量诊断请求及控制步骤，不能用于论文曲线或宣称修复带来性能改善。
单 Worker 验证缓存信号的真实性，不证明多 Worker 派发收益，也不覆盖 BMM、
无内存池、故障恢复及任意网络时刻的强一致性。

## CPU 检查

```bash
cd /home/hzheng/S-LoRA
CUDA_VISIBLE_DEVICES='' python -m pytest -q -p no:cacheprovider \
  benchmarks/tests/test_routing_experiment/test_cache_gpu_validation.py
```

42 项协议测试通过，包括无真实淘汰不能通过、旧集合/虚假命中、缺失或过期
Router 上报、allocator 不守恒、少返回 token、重复命令不重放、忙碌拒绝、
观察不修补元数据、默认关闭，以及 CPU 替代存储的完整驱动流程。
这些测试不构成真实 GPU 淘汰的通过证据。

## 已完成的 GPU 验证（2026-11-09）

`l40_check02_cache_validation/run2`：GPU 0、原 LLaMA-7B、16/64 两档、
32 个逻辑 adapter、4096-cell 池、固定 w2=0.4，使用 `b1d6c77` 对应源码。
诊断目录时间标识 `server_20261109_214712_361106`；其 16 项源码哈希复核一致。

原始 summary 和不修改证据的离线重分析均 passed，20 个检查点、2/2 请求，
错误及缺失覆盖均为零。实际内部淘汰 3 个 rank-64（释放 768 cells）并装入
rank-16（64 cells），驻留由 3840 变为 3136，剩余由 256 变为 960。
20 个后端/Worker/Router 比较通过，水位已覆盖操作；被淘汰 -0 别名请求依次为
已知未命中/奖励 0、已知命中/奖励 1，各返回 16 tokens，最终清空验证通过。

本次只验收这一套件的单 Worker 正确性，performance_result=false。没有据两条
请求的吞吐/延迟推断性能，不覆盖多 Worker 收益、其他后端或所有故障情况。
