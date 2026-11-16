# Same-State TC/RWPT Routing Diagnostics

## Question and Scope

Determine whether scale-matched TC-Active and RWPT-Active choose different workers
on the same observed state, and whether cache affinity masks load-only differences.
This is not a method for selecting favorable traces or measuring counterfactual latency.
Keep the frozen `production_reference` workload and existing parameters first.

The dedicated entry point reuses managed replay: exclusive GPU ownership checks,
fresh server, confirmed config and cold cache, full trace, strict SSE/token checks,
drain receipts, source identities, and cleanup. It does not enable verbose Worker
lifecycle logs. The normal performance entry point remains uninstrumented by default
and removes any inherited `SLORA_ROUTING_SHADOW` variable during its server session.

## Comparison

- Capture before calling the real selector, before reserving the new request, without
  an intervening await. The production selector executes exactly once per attempt.
- Preserve both reported load and outstanding dispatches. Live optimistic counters
  are metric-specific; reconstruct both TC and RWPT reservations from the same ledger
  rather than treating the unused live counter as zero workload.
- Reuse production `calculate_score` on detached snapshots with w3=0. Use the same
  healthy workers, queue limit, all-over-limit fallback, score/queue tie-break and
  original Worker iteration order. Do not call the selector a second time or change
  live config, statistics, caches, reservations, or hotspot counters.
- Evaluate load-only choices as well as complete cache-plus-load choices. A masked
  disagreement means load-only choices differ but the full utility choices agree;
  it does not establish that cache affinity harms performance.
- Record cache validity, stage-specific load, optimistic counts, report sequence,
  epoch/ACK, report age, candidate IDs, per-policy score components and score margin.
- Exclude hotspot-RR, missing/stale reports, wrong epochs and unknown caches from
  comparable rates. Report exclusions and single-candidate decisions separately.
- Check the executed policy's snapshot prediction against the actual selected worker.
  Offline analysis repeats the calculation and verifies unique full request coverage.
  Missing/corrupt rows, mismatches and retry attempts fail diagnostics; they do not
  trigger new POSTs or alter normal dispatch retry handling.

TC scale is calculated only from the corresponding w00 training trace:

```text
tc_w2 = round(rwpt_w2 * sum(floor(input_len*(1+beta*rank))) / sum(input_len), 6)
```

Training and replay must have the same dataset, catalog, scenario and seed, but
different source windows. This rule matches aggregate input scale, not instantaneous
active workload and not optimal TC tuning. For production_reference/seed2027 at
beta=0.00954 and rwpt_w2=0.4, tc_w2 should be 0.725012. The training trace hash,
totals, rule and settings are bound to the prepared identity and saved in the manifest.

## CPU Preflight

From the repository root, in the `slora` environment:

```bash
CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.routing_shadow \
  --dry-run --gpu-ids 0,1 --cpu-adapter-cache
```

This checks frozen data, assets, tokenizer lengths, scale calculation and configuration;
it creates no result directory, starts no server and does not query GPU occupancy.

## GPU Diagnostic Replay

Choose two idle GPUs. Execute RWPT-Active, calculate TC-Active in shadow:

```bash
env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.routing_shadow \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --actual-metric rwpt_active \
  --trace traces/w01_seed2027_production_reference_8rps.jsonl \
  --training-trace traces/w00_seed2027_production_reference_8rps.jsonl \
  --beta 0.00954 --rwpt-w2 0.4 --num-token 15000
```

To observe the other policy's state trajectory, run the same command later with
`--actual-metric token_count_active`. Its actual w2 is derived automatically, not 0.4.
For another scenario, explicitly supply matching training/replay traces. No data is
regenerated and no weights are searched. Do not run the two GPU sessions concurrently.

## Evidence and Interpretation

Default output: `/home/hzheng/rankflow-results/diagnostics/run-<UUID>/`.

```text
manifest.json                 managed-routing-shadow-v1; settings and source hashes
summary.json                  final diagnostic status, never a performance result
routing_shadow.jsonl          one pre-reservation snapshot/comparison per request
routing_shadow_summary.json   recomputed counts, rates, exclusions and limitations
request_records.jsonl         strict client records for coverage and identity checks
server_receipts.json           actual config, instrumentation and drain receipts
gpu_observations.json          exclusive-GPU observations
logs/                         actual server log
```

All rates use comparable decisions with at least two eligible workers as denominator.
A run with no such decisions is incomplete, not successful evidence of equivalence.
Raw snapshots remain available for stage, rank and report-age analysis.

On success, `diagnostic_result=true`, `performance_result=false`. Client timing metrics
are labeled `diagnostic_client_metrics`; do not pool them with normal performance runs
or import them as valid performance measurements. Per-request snapshot construction,
extra scoring and file I/O perturb timing. Compute overhead is recorded, but does not
include all file-I/O/scheduling effects and does not prove negligible interference.

Both hypothetical choices see a state history generated by the executed policy.
Disagreement rate is conditional on that history, not an unbiased measure across all
possible states. A different shadow choice says nothing about the unselected worker's
actual waiting time or whether the choice would improve end-to-end performance.

## CPU Tests

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  benchmarks/workload_v2/tests/test_routing_shadow.py \
  benchmarks/workload_v2/tests/test_performance_run.py \
  -W error::RuntimeWarning
```

These use mock servers/GPU observers and temporary files; they do not validate real
GPU replay or measure the diagnostic's performance overhead.

CPU acceptance on 2026-11-15: 347 relevant tests passed (including 25 new shadow
tests), RuntimeWarning treated as errors. The frozen w00/w01 production_reference
assets also passed real-tokenizer CPU preflight, with CUDA initialization forbidden;
the calculated TC weight was 0.725012. No GPU diagnostic session was started.

## GPU Acceptance: 2026-11-16

The user ran both executed-policy variants on L40 GPUs 0,1. Each replay used
w01/seed2027/production_reference/8 RPS, beta=0.00954, RWPT w2=0.4 and
w00-derived TC w2=0.725012. Each completed all 1440 requests with no failures,
1440 comparable two-candidate decisions, no exclusions, and confirmed cleanup.
Each run saved 41 GPU observations without ownership errors. Offline recomputation
matched the saved summary, all actual-policy predictions matched actual selections,
and source/artifact hashes passed. Both runs used identical requests and source code.

| Executed policy | Run ID | Full-utility disagreements | Load-only disagreements | Cache-masked load disagreements |
|---|---|---:|---:|---:|
| RWPT-Active | `run-9f5cce5351954b6d8815be5af7f5720c` | 169 (11.74%) | 278 (19.31%) | 128 |
| TC-Active | `run-30aec6278ba3441bb9226e85b8845acc` | 173 (12.01%) | 294 (20.42%) | 142 |

Raw evidence remains under `/home/hzheng/rankflow-results/diagnostics/<run-id>/`,
outside Git. The combined observations have 342/2880 full-utility disagreements
(11.875%); 270/572 load-only disagreements were masked by cache affinity (47.20%).
These are descriptive observations from two different policy-generated trajectories,
not 2880 independent experiments or evidence that the alternative choice was faster.
The runs validate this diagnostic configuration, not the rank cost model or the
method's performance advantage. Both keep `performance_result=false`; diagnostic
latency values must not replace the existing uninstrumented performance results.
