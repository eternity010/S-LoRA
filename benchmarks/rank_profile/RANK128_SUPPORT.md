# Rank-128：代码支持与真实权重接入状态

记录日期：2026-11-09。本轮没有启动 GPU、替换基础模型或改变旧实验默认配置。
当前第一代 LLaMA-7B 仍使用原来的 rank-16/64。另已下载 LLaMA-2 专用的
16/64/128 权重及 NousResearch 基础模型，并通过文件/结构检查；sentencepiece
已补齐、CPU tokenizer 编解码通过。GPU 内核与推理仍待验证，不能声称 rank-128
已完成端到端接入，也不能与第一代 LLaMA-7B 混用。

## 已核查的代码路径

- BGMV 的编译配置包含 8、16、32、64、128；推理临时缓冲区按批次最大 rank 分配，
  不是固定 64。长 prefill 走另一条 Triton 路径，也需要单独检查。
- Worker/Router 读取 adapter 配置中的 rank；RWPT 没有 64 截断。
- 默认内存池每 adapter 使用 `4 * rank` cells，因此 rank-128 为 512 cells，
  驻留复用仍只计一次，严格 KV 准入边界不变。
- 沿用 beta=0.00845 的算术测试中，1000 个输入 token、rank-128 得到 2081 RWPT。
  这只是代码算术验证，不是 L40/rank-128 的代价校准结论；正式实验前必须重测。
- `max_rank_diff=64` 是旧的 w3 差异惩罚归一化尺度，不是可加载 rank 上限。
  当前主线 w3=0，本轮不改这个默认值，也不改缓存/负载权重。

## 公开权重检索

用户选择优先使用兼容的公开已训练权重，不以随机权重、补零、拼接或截取
rank-64 来冒充已训练的 rank-128。本轮通过公开模型页面及 Hugging Face API
检索/读取配置，尚未找到与当前第一代 LLaMA-7B、Q/K/V/O 四投影同时匹配的候选。
这不证明这样的权重不存在，也不把搜索范围有限当作完整模型库调查。

已核实但没有接入的候选：

- 仓库：`CCDS-Scaling/llama2-7b-mmlu-mid-ppl-p0.025-lora-seed3-linear-1epoch`
- 修订：`d76ee7e006dac2228b76da4c1b3361c7a762e45b`
- 配置：rank=128、lora_alpha=512、Q/K/V/O，提供 `adapter_model.safetensors`。
- 声明的基础模型：`meta-llama/Llama-2-7b-hf`。
- 原因：它不是当前 LLaMA-7B 的 adapter；即使维度相同也不能无损替换。
  本轮只读取元数据，没有下载其权重。
- 配置来源：
  https://huggingface.co/CCDS-Scaling/llama2-7b-mmlu-mid-ppl-p0.025-lora-seed3-linear-1epoch/blob/d76ee7e006dac2228b76da4c1b3361c7a762e45b/adapter_config.json

如果后续决定整体迁移 LLaMA-2，现有 rank-16/64 的权重也要重新选择，旧数据
不能与新模型直接混用；本轮没有擅自进行这一迁移。

后续新增的 LLaMA-2 补充模型核查已找到独立的原生 rank-16/64/128 候选，
配置与远程头部通过检查，完整权重未下载，见
[LLAMA2_EXPERIMENT_PLAN.md](LLAMA2_EXPERIMENT_PLAN.md)。它们仍不是第一代
LLaMA-7B 的兼容权重，不改变本页关于当前本地模型的结论。
许可复核另找到声明 llama2 的 `EleutherAI/Llama-2-7b-hf-warmup/checkpoint-106`，
固定配置与张量头部通过检查，作为 LLaMA-2 rank-128 优先候选；CCDS 权重许可
仍不明确。后续该 EleutherAI 权重已完整下载并通过本地 SHA-256/形状复查，
GPU 验证仍未执行；完整修订/文件名及实际状态见上述方案和本地 receipt。

## CPU 结构检查

新增 `check_adapter.py`，检查声明的基础模型、模型结构、原生 rank、LoRA 变体、
Q/K/V/O 全层覆盖以及 A/B 张量形状，输出配置和权重 SHA-256。
不允许仅修改配置中的 r、缺失 K/O、额外 MLP、DoRA/rsLoRA 或部分层等情况
通过当前后端兼容性检查。当前 loader 不正确支持的分片格式也会拒绝。
Safetensors 只读形状；BIN 使用 CPU 上的 `weights_only=True` 读取。

取得真正匹配的本地权重后执行，下列目录只是预期位置，目前并不存在：

```bash
cd /home/hzheng/S-LoRA
CUDA_VISIBLE_DEVICES='' python benchmarks/rank_profile/check_adapter.py \
  --adapter-dir /home/hzheng/models/llama7b-native-rank128 \
  --model-dir /home/hzheng/models/llama-7b \
  --expected-rank 128
```

`compatible_structure` 只证明结构及声明匹配，不能认证训练质量、出处真实性，
也不能凭架构字段证明本地基础权重逐字节匹配。仍需核对可信训练来源、基础模型
及 tokenizer 版本，然后进行真实推理验证。本机原有 rank-16/64 权重已通过本检查。

## Profiling 工具

`prepare_rank_adapters.py` 新增读取 Safetensors 的能力，保留原 BIN 支持。
取得原生 rank-128 后可以显式指定 `--ranks 8 16 32 64 128`：低 rank 是截取变体，
128 链接到原始已训练来源。不能从 rank-64 扩张得到真实 rank-128，函数和 CLI
都会拒绝向上扩张。旧默认仍为 8/16/32/64。

后续可通过现有 `SLORA_REAL_ADAPTER_DIRS` 指定新模板，不需把 128 加进旧默认
实验。正式多 rank workload 的 ID 映射、各 rank 流量比例及参数校准另行设计。

## 验证

CPU 专项覆盖基础模型误配、rank/形状不符、Safetensors、512-cell 复用及边界、
混合 64/128 的 waiting/prefill/active 贡献和路由评分。

新增 `test/kernel/test_rank128_correctness.py`，包含 16 个 GPU 检查：五种混合
rank，Q/K/V/O、A/B，BGMV 及长 prefill Triton 两条路径与矩阵乘法参照比较。
这是内核正确性检查，不证明某个实际 adapter 的完整服务行为。

等 GPU 2 空闲后，由用户手动运行：

```bash
CUDA_VISIBLE_DEVICES=2 python -m pytest -q test/kernel/test_rank128_correctness.py
```

本轮隐藏 CUDA，仅收集并跳过这 16 项；不把 skipped 写成 GPU 通过。
即使内核通过，真实权重的单请求、混合批次推理及 CHECK-02 仍需各自验证。

专项 CPU 回归为 110 passed、16 skipped；包含既有路由/缓存/准入回归的主检查
为 570 passed、16 skipped、8 deselected。8 项排除均为此前已确认的历史失败，
没有新增排除。16 skipped 均为本页新 GPU 内核检查，没有运行任何 GPU 任务。
