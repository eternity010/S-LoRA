# Fixed-Batch Prefill Cost Diagnostic

This experiment checks whether the frozen beta=0.00954 workload estimate explains
mixed-rank prefill costs better than raw prompt tokens. It does not change beta,
routing weights, normalization capacity, datasets, production kernels or scheduling.
No new model/checkpoint or Python dependency is required in the existing slora env.

## Default Matrix

- Current LLaMA-2-7B and native rank-16/64/128 weights; not truncated profiling weights.
- One selected exclusive GPU, world_size=1, FP16, pooled swap backend, 15000 cells,
  batch_max_tokens=3072, max request length=2048, max LoRA ratio=0.2.
- Exactly two requests per batch, each using a different logical adapter alias.
- Six rank pairs: 16/16, 64/64, 128/128, 16/64, 16/128, 64/128.
- Each pair is measured at 256 and 512 input tokens per request: 12 cases.
- Five warmup blocks followed by 20 measured blocks: 60 warmup + 240 measured batches.
  Each block shuffles all cases; request order is also shuffled, with seed 2027.
- All six logical adapters are loaded before warmup, occupying 1664 pool cells.
  Every sample verifies unchanged residency and that KV cells are freed afterward.

The source prompt recipe is the same exact-length repeated ` a` recipe used by
workload-v2. This is a controlled cost microbenchmark, not an Azure trace replay
or a test of response semantics. Actual engine batch size, adapter identities,
rank order, input lengths and first-token outputs are checked, not inferred from
concurrent HTTP arrivals. Decode and long-lived active requests are not tested.

## Timing

The owned subprocess calls the same `ModelRpcServer.exposed_add_batch` and
`exposed_prefill_batch` methods used by a DP Worker. It does not start HTTP, a
router, an RPC network service or NCCL. It bypasses queue admission deliberately
to establish exact batches; it therefore cannot measure end-to-end routing gains.

A subprocess-local subclass wraps the production LoRA engine's unchanged forward
method. CUDA events measure that engine interval; synchronized host wall time is
recorded separately. Adapter loading, batch initialization, engine construction,
and first-token sampling lie outside the engine interval. The complete prefill
wall interval includes engine construction, sampling and diagnostic synchronization.
Initialization and batch cleanup have their own wall intervals.

CUDA event time includes launch gaps and the original forward's internal host/device
synchronization; it is not the sum of individual kernel durations. Kernel-branch
labels are derived from observed runtime dimensions and source conditions, not a
CUDA profiler trace. The diagnostic adds timing/synchronization overhead and is not
a maximum-throughput benchmark. No production source is monkeypatched on disk.

## Analysis

For each case, retain all samples and report median, P10/P90, CV and descriptive
raw-token/RWPT processing rates. Warmups are never used in fitting.

Fit two models with the same number of free parameters on pure-rank case medians:

```text
T_TC   = a_TC   + b_TC   * sum(input_len)
T_RWPT = a_RWPT + b_RWPT * sum(floor(input_len*(1+0.00954*rank)))
```

Beta remains frozen. Mixed-rank cases do not participate in either fit. Compare
per-case holdout predictions, MAE and MAPE; retain cases unfavorable to either model.
These are two-parameter linear proxy checks, not a proof that linear cost is correct.
A nonpositive prediction is reported explicitly, not clipped to make a model look
better. Within-session repeats do not establish cross-session significance.

Processing-rate values are descriptive for each warmed two-request case. They are
not universal GPU capacity C values, and no runtime C update is performed.

## Single/Double-Request Follow-Up

Use `--batch-sizes 1 2` to include native single-request references in the same
process and randomized blocks. At the default lengths this gives 18 cases,
90 warmup batches and 360 measured batches. The six resident aliases, actual
model, timing wrapper and token limits stay identical for both batch sizes.

Single-request cases are labeled `single_reference` and never enter the two-request
pure-rank scale fit. `analysis.json` adds `batch_size_comparison` for each pure rank
and length. Compare the rank-64/rank-128 cost relationship across batch sizes;
the double-to-single batch-time ratio is not a per-request latency comparison.
Single-only runs are permitted, but have no mixed holdout or scale-fit result.

Append `--batch-sizes 1 2` to the GPU command below for this follow-up. The default
remains `--batch-sizes 2`; previous output directories are not rewritten. This
follow-up still needs GPU acceptance and does not update beta/C/routing weights.

## CPU Preflight

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.rank_profile.mixed_prefill --dry-run --gpu-id 0 --cpu-adapter-cache
```

This verifies native adapter declarations/shapes/hashes, local tokenizer lengths,
pool limits, the prepared case matrix, and relevant source/binary identities.
It creates no result directory and does not query or initialize GPUs. Complete
base-model shards are not rehashed on every preparation; the model's configuration
and available tokenizer/index files are hashed, and prior download verification is
still required. The prepared identity records this boundary explicitly.

## GPU Run

Choose one idle physical GPU. Do not enable sharing during timing. With GPU 0 idle:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.rank_profile.mixed_prefill \
  --run --gpu-id 0 --cpu-adapter-cache \
  --model /disk14T_2/hzheng/models/llama2-7b-nousresearch \
  --adapter-root /disk14T_2/hzheng/models/llama2-adapters \
  --prompt-lengths 256 512 --warmups 5 --repetitions 20 \
  --beta 0.00954 --num-token 15000 --batch-max-tokens 3072
```

Only `--gpu-id` needs changing for another idle GPU. There is no HTTP port to set.
The entry point uses the existing conservative runtime lock and selected-GPU
preflight, refuses occupied selected devices, and never kills foreign processes.
The GPU subprocess has its own process group; cleanup signals only that group.
GPU ownership is sampled after model/residency readiness, during the experiment,
and at the final handshake. This is not an OS reservation and does not monitor
the full model-loading interval or exclude brief interference between samples.

## Outputs

New unique directories are created under:

```text
/home/hzheng/rankflow-results/diagnostics/mixed-prefill-<UUID>/
  plan.json                 fixed cases, sources/assets, beta and fingerprint
  manifest.json             Git/package identity, ownership and artifact hashes
  summary.json              final diagnostic status, never a performance result
  worker.log                model load and block progress
  worker_status.json        actual backend/adapter/GPU receipts
  measurements.jsonl        all warmup and measured batch records
  analysis.json             per-case statistics and pure-fit/mixed-holdout errors
  gpu_observations.json      sampled process ownership
```

No existing results are overwritten or automatically imported into the performance
database. Success requires full sample coverage, shape/output/residency/KV checks,
source and asset consistency, ownership checks, and confirmed cleanup.
`diagnostic_result=true` and `performance_result=false` are the expected success flags.
Failure/interruption preserves available records and logs. Abrupt termination or
disk failure may prevent complete evidence; incomplete data must not be called valid.

CPU mocks and asset checks alone cannot demonstrate valid CUDA timing, successful
model execution, or model accuracy. The first completed GPU sessions are recorded below.

CPU acceptance on 2026-11-16: 32 dedicated tests passed; the related regression set
passed 379 tests with RuntimeWarning treated as errors. Real native 16/64/128 assets,
256/512-token prompts and source/binary hashes passed read-only CPU preparation,
with CUDA initialization explicitly forbidden. The default plan retained 1664 adapter
cells and scheduled 60 warmup plus 240 measured batches. No GPU run was started.

## Initial GPU Sessions (2026-11-16)

Both user-run sessions completed with no errors, confirmed cleanup and
`diagnostic_result=true`, `performance_result=false`:

| Run | Batch sizes | Measured batches | TC mixed-holdout MAPE | RWPT mixed-holdout MAPE |
|---|---|---:|---:|---:|
| `mixed-prefill-a2296705c36046d3b22d894aa269d90b` | 2 | 240 | 3.05% | 8.29% |
| `mixed-prefill-bad03f03843146aab103497f78c3afc6` | 1, 2 | 360 | 1.93% | 6.66% |

Directories are under `/home/hzheng/rankflow-results/diagnostics/`. These controlled
mixed batches did not favor the frozen single-request rank weight. The sessions
used different GPUs and are not pooled as one calibration. This finding motivates
checking actual trace-driven batch shapes; it neither proves rank cost negligible
nor establishes a routing performance change.
