# Real-Trace Prefill Batch Diagnostics

## Purpose

Measure which prefill batch shapes actually occur under the frozen workload and
RWPT-Active routing, before extending the cost model from one/two-request probes.
Do not regenerate traces, tune beta/w2/C, or use diagnostic timing as a performance
improvement. Decode and remaining active-request work are outside this probe's scope.

## Collection Point

The GPU Worker attaches the logger after its startup model/alpha profiling. Each
actual `ModelRpcServer.exposed_prefill_batch` call captures CPU-side batch membership
before token generation grows lengths. It executes the real forward exactly once.
`exposed_decode_batch` is unchanged and never writes a record.

Recorded fields include request IDs, actual adapter identities and native ranks,
input lengths, batch size, total prompt tokens/RWPT, maximum/minimum input length,
maximum rank, distinct adapter count, and branch classification from the existing
runtime dimension rule. Prompt text and input token arrays are not logged.

`model_rpc_prefill_wall_ms` covers the existing full model-RPC forward: engine
construction, GPU forward, sampling and host/device transfers. It excludes queue
waiting, adapter loading and batch registration performed before prefill. The probe
adds no CUDA events, synchronization, per-token logs, second forward, or HTTP retry.
It is not the engine CUDA-event interval from the fixed-batch microbenchmark.

The branch label follows actual batch dimensions and current source conditions;
it is not a CUDA profiler trace. JSON serialization/file I/O and metadata work still
perturb scheduling and batching, so no claim of zero instrumentation overhead is made.
Summed Worker call durations can overlap across GPUs and are not global elapsed time
or a measurement of the critical path.

## Validation

- Separate per-Worker files have exclusive-create headers with run ID, PID, physical
  GPU, settings and backend limits. Before replay, headers must belong to distinct
  owned Worker processes on the configured GPUs.
- Every successful replay request must appear in exactly one prefill record, with
  matching adapter, rank and input length. Extra/missing/repeated IDs, incorrect
  dimensions/branch/workload, invalid timing, or sequence gaps fail the diagnostic.
- Per-Worker request totals must equal Router dispatch counts. Existing replay
  checks still require exact SSE/token delivery, actual config, cold cache, fresh
  drain receipts, exclusive-GPU observations, source identity and owned cleanup.
- No startup profiling requests are included. Logging failures do not resend or
  duplicate inference; missing evidence instead makes the final diagnostic invalid.
- Normal performance runs explicitly remove inherited probe environment settings.
  Batch diagnostics cannot be combined with routing shadow or a w2 sweep.

## CPU Preflight

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.batch_diagnostics \
  --dry-run --gpu-ids 0,1 --cpu-adapter-cache
```

This reads the frozen dataset and performs the existing asset/tokenizer checks.
It creates no run directory, starts no service, and does not query GPU occupancy.

## Diagnostic Replay

Use two idle GPUs, keeping the established w01/seed2027/production_reference/8 RPS
workload, model and parameters. The entry point uses RWPT-Active, w1/w3=1/0:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.batch_diagnostics \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --trace traces/w01_seed2027_production_reference_8rps.jsonl \
  --beta 0.00954 --w2 0.4 --num-token 15000
```

This starts a fresh server using the managed replay lifecycle. It does not change
the fixed workload's 1440 requests/180-second offered window. Do not run concurrent
experiments or share selected GPUs during this diagnostic.

## Results

Output is a new `/home/hzheng/rankflow-results/diagnostics/run-<UUID>/` directory:

```text
summary.json                       final status; performance_result always false
manifest.json                      managed-prefill-batch-diagnostics-v1 and hashes
batch_diagnostics_summary.json     complete grouping and timing summary
prefill_batches/worker_0.jsonl      header plus actual prefill batches
prefill_batches/worker_1.jsonl      header plus actual prefill batches
request_records.jsonl              successful client requests for exact ID joins
server_receipts.json               config/drain receipts and initial batch headers
gpu_observations.json              sampled GPU ownership
logs/                             server logs
```

Groups include single/multi-request batches, branch, maximum-input-length bin,
rank composition, uniform/heterogeneous request lengths, and microbenchmark shape
match. Batch-size and distinct-adapter-count histograms are also saved.

Each group separately reports batch share, request share, raw input tokens and
share of summed prefill RPC wall time. A high single-batch fraction does not imply
that most requests or processing time belongs to single-request batches.

Microbenchmark shape match means B=1 or 2, equal per-request lengths of 256 or 512,
and one distinct logical adapter per request. This is only shape coverage: real
cache working sets, memory layout and timing boundaries can differ.

Success is `diagnostic_result=true` with `performance_result=false`. Client latency
and throughput remain labeled `diagnostic_client_metrics`, not formal measurements.
No database import or model/coefficient update occurs. CPU tests cannot substitute
for real-GPU acceptance of the new observation path.

## Preparation Status (2026-11-16)

- CPU regression: 408 passed across workload-v2, fixed-batch profiling, dispatch
  accounting, request diagnostics, adapter-aware routing and DP routing tests.
  This includes 23 dedicated real-batch diagnostic checks.
- Real-asset preflight passed for w01/seed2027/production_reference/8 RPS:
  1440 requests over 180 seconds, two Workers, beta=0.00954 and w2=0.4.
  CUDA initialization was explicitly forbidden during this check and remained off.
- At preparation time, GPU replay of the new observation path was pending. No new beta, capacity,
  routing-weight recommendation or formal performance conclusion follows from
  these CPU checks.

## GPU Acceptance and Offline Analysis (2026-11-17)

The user completed diagnostic run `run-3666da69999b4bc2baadad034291fd32` on two L40
Workers. All 1440 requests completed, with 1022 prefill batches. Offline validation
matched the original summary, 29 recorded source hashes and all three recorded
batch-artifact hashes. All 41 GPU observations contained owned processes and no
reported conflicts. This is sampled ownership evidence, not a GPU reservation.

Single-request batches accounted for 66.9% of batches, 47.5% of requests and 62.7%
of summed prefill RPC time. Two-request batches accounted for 37.5% of requests;
larger batches covered the remaining 15%. Prompt lengths ranged from 22 to 2037
tokens, with a median of 570; 67.5% of requests exceeded 512 tokens. The earlier
fixed 256/512-token probes should not be assumed to cover all these execution shapes.

The separate CPU-only cost-analysis entry revalidates the evidence before comparing
two equally parameterized models: `intercept + slope * TC` and
`intercept + slope * RWPT`. Beta remains 0.00954, without a beta search. Each stratum
uses only its first 120 seconds for fitting, holding out later batches and final
drain. Batch start is approximated from completion time minus the recorded duration;
the one batch crossing the time boundary is excluded. Of 1022 batches, 710 train
and 311 are held out. Each stratum independently fits two parameters; strata overlap.

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' \
python -m benchmarks.workload_v2.batch_cost_analysis \
  --run-dir /home/hzheng/rankflow-results/diagnostics/run-3666da69999b4bc2baadad034291fd32
```

Outputs go to a new `analyses/prefill-cost-<UUID>/` child directory, preserving all
original run files. It contains `analysis.json`, `report.md` and
`holdout_predictions.jsonl`. Existing output directories are never overwritten.
Original diagnostic source drift is rejected; use the matching source version
when reanalyzing this evidence.

| Subset | Training / holdout batches | TC MAPE | RWPT MAPE | TC MAE | RWPT MAE |
|---|---:|---:|---:|---:|---:|
| All batches | 710 / 311 | 19.92% | 17.47% | 35.27 ms | 32.88 ms |
| Single request | 502 / 181 | 16.31% | 3.98% | 27.16 ms | 5.73 ms |
| Multiple requests | 208 / 130 | 4.07% | 9.68% | 7.62 ms | 17.51 ms |
| BGMV branch by dimensions | 508 / 181 | 16.12% | 3.97% | 26.77 ms | 5.72 ms |
| Triton prefill branch by dimensions | 202 / 130 | 4.02% | 9.48% | 7.52 ms | 17.34 ms |

The single/multi-request direction also holds when scoring each Worker's holdout
separately. Both Workers still belong to one session, not independent replications.
In this holdout, every single-request batch is BGMV and every multi-request batch
is Triton; the batch-size and branch comparisons are therefore confounded, not
independent confirmations of the mechanism. No standalone kernel trace was taken.

This supports a limited finding: the existing fixed rank weight predicts observed
single-request prefill wall time better than token count, but transfers less well
to multi-request prefill. It does not establish causal kernel effects, a universally
correct beta, or a routing speedup. The holdout did not fit coefficients, but the
same run was already examined before this exploratory analysis was designed.

The saved analysis is `analyses/prefill-cost-56c21586ea51448fa91fcd14c9681f4f/`.
CPU regression after adding the analyzer: 428 passed, including 20 new dedicated
checks. Actual analysis ran with CUDA initialization forbidden and remained CPU-only.
No routing parameters, capacity, original evidence or database entries were changed.

## Frozen Cross-Window Check (Prepared 2026-11-17)

The next diagnostic uses `w02_seed2027_production_reference_8rps.jsonl`, keeping
seed 2027, native adapters, both GPUs, beta=0.00954, w2=0.4 and the pool limit
unchanged. The frozen trace SHA-256 is
`992d2dbf378eb1adfcde5a1631c274e64a000ee747420df009f0e47b6a82db82`.
This is a different Azure source window, not a fresh label assignment on w01.
Actual-asset CPU preflight passed for 1440 requests/180 seconds without CUDA
initialization. GPU replay was pending at preparation; the completed result is
recorded below.

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.batch_diagnostics \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --trace traces/w02_seed2027_production_reference_8rps.jsonl \
  --beta 0.00954 --w2 0.4 --num-token 15000
```

After replay, use `batch_cost_validation` with `--reference-analysis` pointing to
the w01 analysis above and `--run-dir` pointing to the new w02 run directory.
Unlike `batch_cost_analysis`, this entry does not fit the target window. It verifies
the reference evidence and reproducibility, then copies only the original
first-120-second coefficients and applies them to every target batch, including
final drain. Different source windows are required; topology, settings, model,
adapter mapping, scenario and seed must match.

The prior directional finding is classified as `reproduced` only if both MAPE and
MAE favor RWPT for single-request batches and TC for multi-request batches. Missing
sample coverage is `insufficient_samples`; a reversed direction is
`not_reproduced`, not an invalid run to discard. All-batch and branch-group errors
are also retained. No target beta, intercept or slope may be fitted or selected.
The same hardware and shared rank templates remain limits on generalization.
Results are saved under a new `analyses/frozen-cost-<UUID>/` directory without
overwriting the reference or target evidence. No automatic GPU launch occurs.

The reference `analysis.json` SHA-256, checked before the target replay, is
`351efa8a8c596e0b92f087ce1229c33058cccdde866167d9f7ace1bf745f1014`.
Its original training coefficients were reproduced successfully on CPU. Regression
after adding the frozen-validation entry: 442 passed, including 14 new checks.

## Frozen Cross-Window Result (2026-11-17)

User run `run-f1bd8a16d81748588833e7487f0c2626` completed w02 with 1440/1440 requests,
zero failures and 1008 prefill batches. Worker 0/1 received 734/706 requests. Batch
sizes 1/2/3/4/5/6 occurred 670/262/61/13/1/1 times. The model, adapter mapping,
seed, scenario, resource settings, beta and routing weights match the reference;
the source window and frozen trace differ as planned. Both runs' original
diagnostic summaries were independently reproduced, source/artifact hashes passed,
and all 41 target GPU observations had no reported ownership errors.

The frozen w01 first-120-second fits were applied to every w02 batch. No beta,
intercept, slope or other parameter was fitted on w02. Results:

| Subset | Target batches | TC MAPE | RWPT MAPE | TC MAE | RWPT MAE |
|---|---:|---:|---:|---:|---:|
| All batches | 1008 | 19.16% | 16.70% | 32.50 ms | 29.63 ms |
| Single request | 670 | 15.25% | 4.34% | 24.58 ms | 5.62 ms |
| Multiple requests | 338 | 4.72% | 10.11% | 8.05 ms | 17.46 ms |
| BGMV branch by dimensions | 675 | 15.16% | 4.34% | 24.45 ms | 5.60 ms |
| Triton prefill branch by dimensions | 333 | 4.67% | 9.71% | 8.10 ms | 17.08 ms |

Both predeclared MAPE and MAE directions reproduced, including when each Worker's
target predictions are scored separately. This is evidence that the fixed RWPT
feature transfers better for single-request than multi-request prefill under this
setup. It is not a TC-vs-RWPT routing performance comparison. Batch size and kernel
branch remain largely confounded, so the causal mechanism is not established.
Two windows/sessions using one GPU family and the same three native adapter
templates do not establish hardware-independent validity or universal beta values.

Saved validation:
`run-f1bd8a16d81748588833e7487f0c2626/analyses/frozen-cost-6b939d06148b48b49616061d71b153c8/`
under `/home/hzheng/rankflow-results/diagnostics/`. It contains `validation.json`,
`validation_predictions.jsonl` and `report.md`. Verification ran CPU-only with
CUDA initialization forbidden. Original run/reference artifacts remain unchanged;
no routing parameters, capacity or database entries were updated.
