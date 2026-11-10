# Rank-128：代码支持与真实权重接入状态

记录日期：2026-11-09。用户已完成 L40 混合 rank 内核复验；未替换旧默认模型或参数。
当前第一代 LLaMA-7B 仍使用原来的 rank-16/64。另已下载 LLaMA-2 专用的
16/64/128 权重及 NousResearch 基础模型，并通过文件/结构检查；sentencepiece
已补齐、CPU tokenizer 编解码通过。10 项 CPU 参照及 16 项 GPU 内核检查均通过；
真实模型推理仍待验证，不能声称 rank-128 已完成端到端接入，也不能与第一代
LLaMA-7B 混用。

## 已核查的代码路径

- BGMV 的编译配置包含 8、16、32、64、128；推理临时缓冲区按批次最大 rank 分配，
  不是固定 64。长 prefill 的 Triton 路径与 BGMV 已分别通过本页所述内核检查。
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

`test/kernel/test_rank128_correctness.py` 包含 16 个 GPU 检查：五种混合
rank，Q/K/V/O、A/B，BGMV 及长 prefill Triton 两条路径与矩阵乘法参照比较。
这是内核正确性检查，不证明某个实际 adapter 的完整服务行为。

确认所选 GPU 空闲后，由用户手动运行（下面示例使用 GPU 0）：

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest -v --tb=short test/kernel/test_rank128_correctness.py
```

测试准备阶段隐藏 CUDA，仅收集并跳过这 16 项，不把 skipped 写成 GPU 通过。
即使内核通过，真实权重的单请求和混合批次推理仍需各自验证；原模型上的
CHECK-02 已另行通过单 Worker 专项，不能据此替代 LLaMA-2/rank-128 的验收。

专项 CPU 回归为 110 passed、16 skipped；包含既有路由/缓存/准入回归的主检查
为 570 passed、16 skipped、8 deselected。8 项排除均为此前已确认的历史失败，
没有新增排除。16 skipped 均为本页新 GPU 内核检查，没有运行任何 GPU 任务。

### 首轮 GPU 结果与 CPU 参照修正（2026-11-09）

用户在 L40 GPU 0 实际执行后，结果为 8 passed、8 failed：四个投影的 BGMV/
Triton A 路径均通过；所有 B 用例在 CPU 参照计算处抛出维度不匹配异常，例如
`(1x8) @ (4096x8)`。失败发生在内核调用前，因此 B 内核尚未被本次验证，不能
把该结果记作 B 内核数值错误，也不能宣称 rank-128 端到端可用。

原因是新增测试漏写 B 参照矩阵的 `.T`。与已有多 rank 测试及实际 B 权重打包
核对后，正确参照为 `x[:, :rank] @ packed.reshape(hidden, rank).T * scale`。
仅修正测试参照，没有修改 CUDA/Triton 内核、模型打包、路由或 GPU 比较容差
（仍为 rtol=0.02、atol=0.003）。

抽取共用参照函数，并在同一文件新增 10 项 CPU 布局回归：五种 rank 的 A/B，
用非方阵逻辑权重打包后与独立 dense linear 结果比较，包括 B 的 scale 及只读
有效 rank 输入。GPU skip 标记仅作用于 GPU 函数，避免 CPU 参照错误也被跳过。
隐藏 CUDA 后相关下载/rank 专项为 92 passed、16 skipped；此时修正后的 GPU
验证仍未重跑。重跑完整文件应为 **26 passed = 10 CPU + 16 GPU**，任何
skipped 都不替代 GPU 通过；此 pytest 文件本身没有 GPU 占用保护，需用户先确认
卡空闲。本轮没有启动 GPU 或提交 Git，原始失败日志保留不覆盖。

### 修正后 L40 GPU 复验通过（2026-11-09）

用户使用 GPU 0、Python 3.9.25、pytest 8.4.2 重跑同一文件，日志显示
**26 passed in 6.71s**，没有 failed、skipped 或 deselected。

- 10 项 CPU 参照覆盖五种 rank 的 A/B 打包和计算方向。
- 16 项 GPU 用例全部实际运行，覆盖 BGMV/Triton prefill、Q/K/V/O、A/B。
  每项均含 8/16/32/64/128 混合 rank，并使用原定 GPU 容差与 CPU FP32 对照。
- 首轮 B 路径在 CPU 参照报错的问题已通过修正及真实重跑闭环，没有修改内核
  或放宽容差。先前 8 failed、8 passed 保留为历史失败记录，不覆盖为成功。

据用户提供的复验日志，rank-128 在这组形状、布局和随机输入下的两条内核路径
完成验收。它不是性能测试，也没有加载真实 LLaMA-2/adapter 权重，不证明
端到端推理、长时间运行或所有形状均正确。下一步为 LLaMA-2 单卡三档 LoRA
单请求、混合批次及加载/复用冒烟，再决定参数校准和性能实验。本轮只更新记录，
未再次启动 GPU 或提交 Git。

### 真实 LLaMA-2 三档推理冒烟复核（2026-11-10）

用户运行 `dp-llama2-inference-smoke`，真实 rank-16/64/128 冷加载、驻留复用、
包含三档的 active 批次及长 prefill 条件覆盖均已观测。原 run2 因两条 rank-64
长请求仅生成换行而被检查器判失败；独立 tokenizer 解码确认输出未丢失。
修订协议/解码标准的离线复核为 passed，保留两条输出质量警告，原 failed 不覆盖。
详细范围及证据位置见 [运行与复核记录](../LLAMA2_INFERENCE_SMOKE.md)。
这不是所有 logits 数值等价、回答语义质量、多卡正确性或性能收益的证明。
