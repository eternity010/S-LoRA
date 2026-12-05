# Resource-Pressure Shadow Diagnostic

Date: 2026-11-18. Without an explicit A/B arm this is a default-off observation path.
Original RWPT-Active routing selects and dispatches every real request. A CPU
comparison, captured before selection/reservation, records what a resource-budget
rule would choose from the same states. It never sends another request, changes
admission, waits to form a batch, evicts adapters or modifies beta/w2/C.

## Frozen Scope

The entry uses LLaMA-2-7B, native rank-16/64/128 adapters, two exclusive GPUs,
100 logical adapters, 15000 cells per Worker, beta=0.00954, w1/w2/w3=1/0.4/0 and
the existing production-reference w02/seed2027/8-RPS trace. Existing asset/tokenizer,
client/SSE, cold-cache, configuration receipt, sampled GPU ownership, source hashes
and owned cleanup checks remain in force.

The target is resource pressure and candidate ordering, not future batch members,
kernel timing, remaining decode time or TTFT. Earlier BGMV/Triton fits remain
separate diagnostics; whole-batch milliseconds are not a request's marginal cost
and are not added to RWPT.

## Trusted Resource Reports

Opt-in reports add `resource_snapshot` under the existing atomic report sequence,
routing epoch and dispatch acknowledgement. Up to 64 unfinished requests in total
carry IDs, adapter/rank, input lengths, requested generation ceilings, output counts,
lifecycle flags and dispatch sequences. No prompt text, token arrays, tensors or
future true output lengths are sent.

Counters come from the local unified allocator shared by the base model and
`InferAdapter`: Python `tot_size`, `can_use_mem_size` and verified resident cells.
Capture adds no RPC, CUDA query, tensor copy or synchronization. Global free GPU
bytes and the legacy `pool_used_ratio` field are not used as pool substitutes.

```text
allocated cells = total cells - available cells
live KV cells = allocated cells - verified resident adapter cells
```

Unknown residency, memory preparation under lock, split/nonlocal/unsupported
allocators, truncated metadata and finishing requests invalidate the snapshot.
Active/prefilling adapters must be resident. The Router checks freshness (0.5 s),
pool/cell layout, counters and metadata against the acknowledgement watermark.
Still-unacknowledged requests join in dispatch order; adapter reservations are
deduplicated against residency and all known requests. Unknown data is never zero.

## Conservative Budget Model

Budget all known unfinished work plus the incoming request together, using the
real `ReqQueue` budget helpers on detached CPU objects. Do not call
`generate_new_batch`, invent future arrivals, advance decode or predict batch
membership. This simultaneous-reservation model is conservative: queued requests
need not really execute together. Requested generation ceilings are budget inputs.

Preserve the strict `<` KV boundary and running-request limit. The estimated KV
peak is at least observed live KV allocation: use `max`, not a sum that counts
current work twice. Each unique required native adapter reserves `4 * rank` cells
only if not already resident; sharing an adapter adds no duplicate reservation.

Compare two budgets: keep all resident cache, or optimistically reclaim resident
adapters unused by any known request and not protected by current adapter counts
or unexpired leases. Reclaimable space is an upper bound, not guaranteed eviction.

| Risk | Meaning |
|---|---|
| `lower` | Conservative peak and concurrency fit without idle-cache reclamation |
| `eviction_dependent` | They fit only with optimistic reclamation |
| `higher` | Conservative peak/concurrency still fails the optimistic budget |
| `unknown` | Snapshot or pending state does not support a comparison |

`higher` does not prove the real next admission will fail: requests can complete,
state can advance and the model budgets all known queued work together.

## Shadow Choice

Reproduce the production scorer, healthy candidates, queue-limit fallback, cache
affinity and tie breaking. Hot-adapter round-robin is marked noncomparable.
Hypothetical post-dispatch pressure is `(current RWPT + incoming RWPT)/C`.
`C` remains the existing 3072-token normalization, not measured GPU compute speed.
The common incoming term cancels from homogeneous candidate score ordering;
sort by the original score to avoid subtraction changing floating-point ties.

If all candidate risks are known, compare the lowest risk tier and retain the
original score within it. Any unknown candidate or all-`higher` budgets fall back
to the original choice. This never alters the real selected Worker. All fallbacks
remain in the full-request denominator. `comparable_coverage` includes known-state
all-tight comparisons; `actionable_coverage` excludes every fallback. Neither is
a prediction-accuracy or performance-success rate.

## Actual Admission Evidence

Per successful request, record only:

- `received`: native request metadata and dispatch sequence after enqueue/ack.
- `first_attempt`: first actual candidate-budget check, resident/new cells, KV
  peak/budget, candidate count, batch-token prefix and three eligibility flags.
- `admitted`: selected into a real new batch, before loading, registration,
  prefill or first-token emission.

Repeated checks are not logged. Logging errors never retry/cancel inference;
missing/corrupt evidence fails final validation. At the running-request cap, the
real queue may return before checking any candidate. Thus time to first attempt
includes FIFO/scheduling/cap delays; no first memory rejection does not establish
the absence of all resource waiting. Admission delay is not TTFT.

## Commands

CPU preparation only, without a service, GPU occupancy query or run directory:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.resource_shadow \
  --dry-run --gpu-ids 0,1 --cpu-adapter-cache
```

User-run diagnostic on two idle GPUs:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.resource_shadow \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --trace traces/w02_seed2027_production_reference_8rps.jsonl
```

Normal managed runs suppress/restore inherited `SLORA_RESOURCE_SHADOW`. Do not
combine this probe with TC/RWPT routing shadow, batch diagnostics, next-prefill
forecasting or a w2 sweep. No database import or policy update occurs.

## Outputs and Acceptance

A new `/home/hzheng/rankflow-results/diagnostics/run-<UUID>/` contains:

```text
resource_shadow.jsonl           Router header and every paired decision
admissions/worker_*.jsonl       Worker headers and bounded admission events
resource_shadow_summary.json   Coverage, risk variation, choice changes and cohorts
resource_shadow_outcomes.jsonl Per-request actual admission outcomes
request_records.jsonl          Full client/SSE evidence
server_receipts.json           Config, owned log headers and drain receipts
manifest.json                  Source/settings/asset and resource-artifact hashes
summary.json                   Diagnostic status; performance_result=false
```

Reproduce every comparison and check full request/Worker/metadata coverage,
ownership, header stability, event sequence and causal times. Recompute the actual
first-attempt memory, concurrency and batch-token predicates using recorded limits.
Report comparable/actionable coverage, risk variation, choice changes, unknown/fallback
reasons and actual selected-Worker admission-delay/rejection cohorts.

Outcome cohorts are descriptive, not classification accuracy: snapshot age,
conservative simultaneous budgeting, intervening work and eviction separate the
shadow budget from later real admission. The unselected Worker's counterfactual
outcome is unobserved; these logs alone cannot prove ranking accuracy or speedup.
Instrumentation can perturb scheduling. `compute_ms` excludes reporting/file I/O.

`passed` means reproducible evidence, not model usefulness. Zero comparable
decisions may pass evidence checks but must be reported as coverage zero. If
resource differences or choice changes are rare, pause rather than add complexity
just to force differences. Meaningful signals justify a later real-policy A/B.

CPU acceptance: 702 related tests passed, including 67 dedicated resource checks.
Native model/LoRA and all 1440 w02 requests passed preparation with CUDA init and
memory queries forbidden; CUDA remained uninitialized.

## First GPU Replay (2026-11-18)

Run `run-b569c8077d474906abe6ffd62c360b25` used physical L40 GPUs 1 and 2
and the frozen w02/8-RPS trace. All 1440 requests completed with zero failures
and confirmed cleanup. The summary and all admission outcomes reproduced offline;
31 source hashes matched the historical working tree, and all five resource
artifact hashes matched. The historical manifest includes uncommitted legacy
beta-suite edits in `routing_experiment/config.py` and `runner.py`; those edits
are outside this resource-shadow snapshot. The 41 sampled GPU observations
reported no errors or foreign processes on the selected devices.

| Metric | Result |
|---|---:|
| Comparable decisions | 602/1440 (41.81%) |
| Actionable decisions | 382/1440 (26.53%) |
| Candidate risk differs | 83/1440 (5.76%) |
| Proposed Worker differs | 19/1440 (1.32%) |

Of the 1058 fallbacks, 838 had unknown candidate state and 220 had all budgets
classified higher risk. Every unknown candidate observation was due to memory
preparation in progress. Router snapshot capture and evaluation took 0.80 ms
on average (P90 1.33 ms), excluding Worker reporting and log I/O.

Among comparable requests, the actual lower-risk Worker cohort had no first
memory-budget rejections (0/363) and median admission delay 28.7 ms. The actual
higher-risk cohort had 142/239 such rejections (59.4%) and median admission delay
905.9 ms. For the 19 proposed switches, 12 actual baseline selections failed
the first memory-budget check, and 13 switches would trade a reported adapter
cache hit for a miss. These are descriptive observations under original routing.
No proposed switch was executed. This run is not a performance result, does not
measure the counterfactual, and is not the A arm of the experiment below.

## Live A/B (Opt-In)

- `--policy baseline` keeps every original choice. `--policy resource` changes a
  choice only if all live candidates have known risk, the original winner is
  `higher`, and an eligible candidate is `lower`. Among lower-risk candidates,
  use the original score and tie breaking.
- Neither arm overrides hot-adapter routing, unhealthy/queue-limit fallbacks,
  unknown states or all-tight budgets. An eviction-dependent alternative alone
  is not enough. No new weight, beta, capacity or cache setting is introduced.
- Both arms record the same snapshots and admission events. `policy_decision`
  records the original choice, guarded proposal and expected dispatch separately
  from the observed `actual_worker`. An analysis checks the policy, Worker
  admission events and actual router cache counts. Evaluation errors retain the
  original dispatch and leave an evidence gap, making the trial invalid.
- Use the same two idle physical GPUs and frozen input for both arms. Each
  invocation starts and cleans up its own server with a verified cold cache.
  Run the commands sequentially; preserve the two output paths. Repeat in
  reverse order before drawing a conclusion.

```bash
conda activate slora
cd /home/hzheng/S-LoRA

for policy in baseline resource; do
  env -u CUDA_VISIBLE_DEVICES \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -m benchmarks.workload_v2.resource_shadow \
      --run --gpu-ids 1,2 --cpu-adapter-cache --policy "$policy" \
      --trace traces/w02_seed2027_production_reference_8rps.jsonl || break
done
```

Use `--dry-run` instead of `--run` to preflight either arm without starting a
server. To compare completed arms, pass the printed run directories, always
baseline first regardless of execution order:

```bash
python -m benchmarks.workload_v2.resource_shadow --compare "$baseline_dir" "$resource_dir"
```

The offline comparison checks the frozen plan excluding the arm flag, recorded
source and packages, physical GPU identities, instrumentation and completed
evidence. It reports whole-run P90 TTFT as the primary metric, plus throughput,
cache hit rate, P90 admission delay and first memory-budget rejection rate.
Deltas are resource minus baseline; rates are fractions. Switch cohorts explain
the mechanism but the populations may differ across arms. These are instrumented
diagnostics, still marked `performance_result=false`, not uninstrumented
performance results. A single pair is exploratory.

## Two Matched Pairs (2026-11-22)

Both pairs replayed the same w02/8-RPS trace on physical GPUs 1 and 2. Each arm
completed 1440/1440 requests with zero failures, cold-cache reset and owned
cleanup. The offline comparator validated the arm manifests and resource evidence.

| Pair | Baseline P90 TTFT | Resource P90 TTFT | Delta | Resource switches | Cache-hit delta |
|---|---:|---:|---:|---:|---:|
| A -> B | 2.347 s | 1.866 s | -20.5% | 16 | -1.53 pp |
| B -> A | 2.324 s | 1.927 s | -17.1% | 11 | -0.28 pp |

The corresponding resource-policy arms reduced P90 admission delay by 23.3%
and 19.3%, reduced first memory-budget rejection by 3.96 and 2.64 percentage
points, and changed throughput by +0.24% and +0.50%. Across the two pairs, the
mean P90 TTFT was 2.335 s for baseline and 1.897 s for resource policy, a
descriptive -18.8% difference; mean cache hit rate fell from 48.54% to 47.64%.

The resource policy applied 16 and 11 guarded switches. Across the pairs, most
switches traded a cache hit for a cache miss (13 in A -> B and 9 in B -> A).
The consistent direction suggests that avoiding resource-risk admission delays
can outweigh a small locality loss on this trace, but these are two exploratory
instrumented pairs, not confidence intervals or an uninstrumented performance
claim. The next check should be another matched pair or a higher-load point
before freezing the policy or claiming a general improvement.

## 2026-12-04 Generalization Probe Setup (Before Production Promotion)

Before promoting the guarded policy out of `SLORA_RESOURCE_SHADOW` (stripping
per-request disk I/O and serialization into a production `--resource-routing-mode`
CLI flag), run a minimal generalization A/B at 10 RPS under the current
`batch_max_tokens = 8192` runtime:

- Updated `benchmarks/workload_v2/resource_shadow.py` and `performance_run.py`
  so `read_headers()` validates `limits['batch_max_tokens']` against the actual
  server receipt (`serving_limits`) instead of hardcoding `3072`.
- Added optional `--num-token` (default `15000`), `--w2` (default `0.4`), and
  `--routing-capacity` (default `None`, using `batch_max_tokens`) CLI flags.
- CPU regression (`test_resource_shadow.py` + workload_v2 suite: 237 passed) and
  10 RPS `--dry-run` preflight passed.

10 RPS exploratory A/B command:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

for policy in baseline resource; do
  env -u CUDA_VISIBLE_DEVICES \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -m benchmarks.workload_v2.resource_shadow \
      --run --gpu-ids 1,2 --cpu-adapter-cache --policy "$policy" \
      --num-token 15000 --w2 0.4 \
      --trace traces/w00_seed2027_production_reference_10rps.jsonl || break
done
```

Decision gate for promoting to production (`--resource-routing-mode {off,guard,tiered}`):
check `applied_switches`, `fallback_reasons['all_budgets_tight']`, P90 TTFT,
admission delay, and cache hit rate via `--compare`. If `15000` cells is overly
tight at 10 RPS (excessive `all_budgets_tight`), re-test with `--num-token 20000`
or `24000`.
