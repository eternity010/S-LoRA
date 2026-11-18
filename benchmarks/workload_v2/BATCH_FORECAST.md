# Next-Prefill Shadow Validation

Research scope, observable information, prediction targets and evaluation are
defined separately in [the modeling note](../../docs/research/batch-aware-prefill-cost-model.md).

## Scope

This is a default-off observation path, not a routing policy. Production RWPT-Active
selects a Worker exactly as before. After selection and before reserving/sending
the new request, the Router predicts only that selected Worker's next admission
opportunity. It never selects another Worker, delays a request to form a batch,
changes the real queue, or sends a diagnostic inference request.

The actual Worker remains authoritative. Reporting/forecasting/file I/O can still
perturb scheduling, so this probe is not an end-to-end performance measurement.
No GPU experiment is launched automatically by preparation or tests.

## Prediction

Worker state reports optionally carry CPU metadata for up to 64 waiting and 64
active requests: IDs, ordered dispatch sequences, original input lengths, native
ranks, adapter paths, requested generation limits, output counts and finish/abort
flags. No prompt text, token arrays, hidden states or observed future output
lengths are included. The report also carries the verified resident adapter cells,
the real pool/token/concurrency limits, and preparation/prefill activity.

The metadata shares the existing report sequence, routing epoch and dispatch
acknowledgement. The Router combines that **reported** waiting queue with only
still-unacknowledged dispatches and the incoming request. It does not add
optimistic contributions already covered by the report. Active requests are used
for admission budgeting, never inserted into the predicted prefill membership.

The predictor reuses `ReqQueue.generate_new_batch` on detached CPU objects with
separate lists and a copied resident map. This preserves the real FIFO prefix,
strict KV boundary, resident/new adapter accounting, batch-token limit and running
request limit without copying scheduling logic or mutating the live queue.

It abstains on missing/old reports (maximum age 0.5 s), incomplete bounded metadata,
unknown residency, current prefill/preparation, finishing active batches, uncertain
dispatches, missing pending metadata, or an incoming request not admitted into the
next batch. In v1 it does not simulate later batches or invent future arrivals/decode
progress. All abstentions stay in the full-replay coverage denominator.

## Busy-Prefill Extension (v2)

`--busy-prefill` explicitly selects `next-prefill-shadow-v2`. Omitting it retains
the v1 algorithm and wire protocol. Actual routing and cost coefficients do not
change. Each v2 record contains both `prediction` and `baseline_prediction`,
computed from the same selected Worker snapshot before dispatch reservation.

The optional v2 report also carries up to 64 prefilling request descriptors and
an explicit phase: `preparing`, `ready`, `executing`, `prefilled`, or `finishing`.
The bounded completeness flag covers waiting, active and prefilling lists. The
existing preparation lock, verified residency, report age, epoch and watermark
remain authoritative. No new RPC, GPU synchronization or cooperative yield is added.

Only `ready`, `executing` and `prefilled` are projectable: adapter loading and
batch registration have finished, and first-token results have not yet been
applied to request metadata. Local model calls are synchronous, so the ordinary
checkpoints before and after the call are important observable boundaries; an
`executing` snapshot alone is not assumed to be available. Loading, merge/cleanup,
unverified residency, incomplete reports and finishing requests still abstain.

On detached metadata only, the projection assumes successful current prefill,
promotes its first-token results to active, then advances one decode step, as
the actual Worker does before its next admission. Requests reaching their
requested generation ceiling are removed; earlier EOS and future arrivals are
unknown and are not invented. Prefilling/active requests consume admission
resources, but never become members of the predicted new prefill batch.
Verified cached adapters remain reserved even if their request finishes.

The same real admission function then attempts one batch from reported waiting,
unacknowledged dispatches and the incoming request. If the incoming request still
cannot enter, v2 abstains; it does not simulate repeated decode or later batches.
The predicted duration is still just that new batch's prefill RPC wall time,
not the current prefill, intervening decode, loading, queue delay or total TTFT.
This is an explicitly approximate state projection, not an accurate decode model.

## Cost and Historical Reference

Frozen w01 first-120-second fits are the initial cost estimator:

- BGMV branch: `10.509980907249458 + 0.09599037460942056 * RWPT` milliseconds.
- Triton prefill branch: `13.391746018056882 + 0.11276337445858199 * TC` milliseconds.
- `beta=0.00954`; actual source branch dimensions determine which fit is used.
- No beta, w2, capacity, intercept or slope is fitted on this replay.

Preparation reads the original reference `analysis.json`, verifies its recorded
input/artifact hashes, revalidates batch/request membership and reproduces the
training fits. Historical source hashes remain attached as provenance; they are
not rewritten to claim that the newly instrumented runtime is the old runtime.
Current instrumentation and replay source hashes are recorded separately in the
new plan/run. Old raw reports and analysis outputs are not overwritten.

The target is existing prefill RPC wall time, including engine construction,
GPU computation, sampling and transfers. It excludes adapter loading, queue
waiting and initial batch registration. This is neither full TTFT nor remaining
decode pressure. No active-load or cache-affinity formula is replaced.

## Commands

CPU preflight only (no service, GPU occupancy query or run directory):

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.batch_forecast \
  --dry-run --gpu-ids 0,1 --cpu-adapter-cache --busy-prefill
```

The user can run one paired v2 diagnostic replay on two idle GPUs:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.batch_forecast \
  --run --gpu-ids 0,1 --cpu-adapter-cache --busy-prefill \
  --trace traces/w02_seed2027_production_reference_8rps.jsonl
```

The default reference is the immutable w01 analysis at
`run-3666da69999b4bc2baadad034291fd32/analyses/prefill-cost-56c21586ea51448fa91fcd14c9681f4f/analysis.json`
under `/home/hzheng/rankflow-results/diagnostics/`. Its SHA-256 is
`351efa8a8c596e0b92f087ce1229c33058cccdde866167d9f7ace1bf745f1014`.
The full w02 workload remains 1440 requests, 180 seconds and 8 RPS, with the same
seed, native adapters, model, pool, GPUs and actual routing parameters as before.
The entry rejects changes to these reference configuration/asset identities.
Do not share selected GPUs or run another experiment concurrently.
Omit `--busy-prefill` from either command to use the original v1 probe.

## Evidence and Interpretation

Outputs go into a new `/home/hzheng/rankflow-results/diagnostics/run-<UUID>/`:

```text
batch_forecast.jsonl                Router header and every dispatch-time prediction/abstention
batch_forecast_summary.json         Coverage, membership/branch accuracy and cost errors
batch_forecast_comparisons.jsonl    Post-hoc joins for predictable requests
prefill_batches/worker_*.jsonl      Actual prefill batches, from the existing recorder
batch_diagnostics_summary.json     Independent full-batch/request validation
request_records.jsonl              Client-side exact request and SSE evidence
manifest.json                     Current source/settings/artifact identities
server_receipts.json               Owned Router and Worker/config/drain evidence
summary.json                      Final diagnostic status; performance_result=false
```

Offline analysis reproduces every prediction from its original snapshot and
requires one decision per client request, matching IDs, ranks, adapters, lengths
and requested generation limits. Actual prefill must occur after prediction on
the selected Worker. Wrong/missing headers, missing/retried/duplicate decisions,
changed predictions or actual-batch coverage failures invalidate the run.
Observation failures never resend requests; normal managed performance runs
explicitly suppress and restore inherited forecast environment settings.

Inspect these separately:

1. `coverage` and `abstention_reasons`: how much of real routing can be predicted?
2. `coarse_forecast`: single-versus-multi classification, batch size within one
   request, and time within 20%, 30% and 50% of observed RPC wall time. These are
   descriptive tolerance bands, not automatic readiness thresholds. Rates among
   predictions and coverage among **all** requests are reported separately.
3. `branch_accuracy`, batch-size error and membership Jaccard: what was guessed
   wrong? Exact membership is secondary debugging information, not a requirement
   for useful coarse estimates. The exact-member rates remain in the report.
4. `per_dispatch_forecast_error`: RPC-time error including wrong batch guesses.
5. `per_dispatch_exact_membership_error`: cost-model error conditional on correct membership.
6. `earliest_dispatch_per_batch`: use only the earliest request's dispatch-time
   forecast for each actual batch. If that forecast abstained, a later successful
   forecast is not substituted. This avoids selecting later, easier forecasts and
   avoids repeatedly weighting large batches in the primary batch-level view.
   The same coarse metrics use all actual batches as their overall denominator.
7. `oracle_shape_error` uses true future membership only for post-hoc diagnosis,
   never the live forecast. It is not a routing-time capability.
8. In v2, `baseline` contains the same full metrics for the original algorithm.
   `paired_comparison` reports retained/lost/new forecasts, new forecasts grouped
   by observed phase, their conditional errors and coarse metrics, and the change
   in correct-within-30% coverage over **all** requests. Missing/corrupt baseline
   records or changed/lost usable baseline predictions invalidate the run. Each
   algorithm independently uses its earliest dispatch per actual batch; an
   earlier abstention is never replaced by a later favorable prediction.

For v2 `compute_ms` includes both predictors on the shared snapshot; it is not a
separate runtime overhead comparison of v1 and v2. Neither predictor changes the
actual policy, so paired metrics compare predictions, not two routing policies.

Summary `status=passed` means complete, reproducible evidence, **not** sufficient
prediction accuracy or routing readiness. A valid run with zero usable forecasts
still reports coverage zero, null accuracy/errors and its abstention reasons.
There is no automatic accuracy pass, performance-result promotion, database
registration, policy update or claim of zero instrumentation overhead.

## First GPU Replay (v1, 2026-11-17)

Run: `/home/hzheng/rankflow-results/diagnostics/run-5adfd8e0c8bb4985a5d80df7278f8d14`.
All 1440 requests completed, zero failures; 984 actual prefill batches. Offline
reproduction, 32 current source hashes and six batch/forecast artifact hashes
matched; 41 GPU samples contained no errors or foreign processes.

- Prediction coverage: 254/1440 (17.64%). Single/multi accuracy: 76.38% among predictions.
- Timing within 30%: 196/254 (77.17% conditional), 196/1440 (13.61% overall).
- Earliest-per-batch timing within 30%: 153/200 (76.5% conditional), 153/984 overall.
- Abstentions: 900 prefill/preparation in progress; 286 not admitted into the next batch.
- On the same 200 earliest predictable batches, forecast MAPE was 23.25%, versus
  5.85% using future true shape only for post-hoc cost diagnosis.

This motivates evaluating coverage, not retuning the frozen cost model. Original
evidence remains unchanged. Busy request metadata was not present in v1 logs, so
v2 coverage cannot be honestly reconstructed from this run.

## Current CPU Acceptance (2026-11-17)

Related CPU regression: 635 passed, including 76 dedicated forecast checks.
Coverage includes the default-off/v1 paths, v2 phase boundaries on synchronous
prefill, copied/bounded metadata, strict memory limits, prefill/active accounting,
generation ceilings, failure/cancellation cleanup, paired offline corruption
checks and managed diagnostic-only lifecycle. The historical v1 summary and all
comparison rows still reproduce identically. Native model/LoRA preflight uses
CUDA initialization guards. At this preparation checkpoint v2 GPU acceptance was
pending; the subsequent user-run result is recorded below.

## Paired v2 GPU Replay (2026-11-17)

Run `run-12faddb435f8463a8e7b2510c7dd4cb4` completed 1440/1440 requests, zero failures,
978 batches and owned cleanup. Independent offline reproduction matched the paired
report and details; the then-current 32 source hashes and six artifact hashes
matched. All 42 GPU samples had no errors or foreign processes. Original evidence
was not rewritten when later instrumentation changed source identity.

| Same-run metric | Baseline | Busy extension |
|---|---:|---:|
| Predictable requests | 273 | 292 |
| Coverage | 18.96% | 20.28% |
| Timing within 30%, conditional | 79.49% | 78.42% |
| Timing within 30%, all requests | 15.07% | 15.90% |

Only 19 forecasts were added; 12 were within 30%, a gain of 0.83 percentage points
over the full replay. Of the 876 originally busy requests, 524 remained in
preparation, 261 in finishing, and 91 were projectable; 72 of those still failed
the next-admission budget. On the same 223 earliest predictable batches, forecast
MAPE was 24.02% versus 5.25% using future actual shape for post-hoc diagnosis only.

This small exploratory gain does not establish routing readiness. The next
research prototype deliberately narrows its target to resource-constrained
post-dispatch pressure/ordering, without exact future batch reconstruction; see
[RESOURCE_SHADOW.md](RESOURCE_SHADOW.md). Actual routing and frozen parameters stay unchanged.
