# Experimental CPU Adapter Preparation Cache

Implemented on 2026-11-14. Default **off**. The first complete GPU replay passed
as recorded below; a same-version paired startup timing experiment is still pending.

## Scope

The current 100 logical adapters use three real checkpoint directories. The
launcher registers 102 aliases, and originally prepared every alias separately.
With this option each Worker prepares a physical checkpoint once and reuses its
CPU FP16 projection/packed tensors for later aliases. The cache is local to one
model initialization, not persisted to disk or shared across Worker processes.

Each alias retains separate adapter/layer objects, GPU handles, pool allocation,
residency and eviction state. CPU tensors are shared under a read-only contract;
PyTorch does not make tensor storage physically immutable. Current inference
only reads them. In-place version changes detected during initialization reject
reuse; no expensive tensor validation is added to the request path.

Only real local, single-file Safetensors, FP16 Q/K/V/O adapters in the single-GPU
per-Worker DP swap/default-pool path are supported. Dummy weights, BMM, no-pool,
no-swap, no-LoRA-swap and TP modes retain their original loader. GQA layouts have
not been validated by this cache and fall back too; current LLaMA-2-7B is MHA.

The cache identity includes canonical directory, config/weight SHA-256, parsed
adapter/base-model config and packing-layout version. File device/inode/size and
mtime/ctime signatures are rechecked to invalidate digests when files change.
Within a Worker each unchanged physical checkpoint is hashed once, not per alias.
This is a trusted local cache, not an adversarial file-integrity guarantee.

## Opt-In and Rollback

Use the existing performance command with one additional flag:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.performance_replay \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --trace traces/w00_seed2027_production_reference_6rps.jsonl \
  --routing-strategy adapter-aware --load-metric rwpt_active \
  --beta 0.00954 --num-token 15000 --w1 1 --w2 0.4 --w3 0
```

This command launches a real GPU experiment. The user completed the first run
recorded below; the agent only analyzed its saved evidence. For CPU preflight
only replace `--run` with `--dry-run` and hide GPUs.

Rollback: omit `--cpu-adapter-cache` on the next invocation. The managed entry
explicitly sets the server option to 0, even if its parent shell has inherited
`SLORA_CPU_ADAPTER_CACHE=1`. No Git reset or deletion of unrelated work is needed.
The direct backend environment switch is `SLORA_CPU_ADAPTER_CACHE=1`; do not set
it globally. Only the new managed entry offers identity/receipt tracking.

Cache identity, validation or binding failures log a warning, disable reuse for
the remainder of that Worker's initialization, and fall back to the original
loader. Partial bindings on the current fresh adapter are cleared first. A failed
cache publication keeps the already-loaded original weights without reloading.
Existing aliases retain their valid tensors. The original loader's own failure
propagates without silent retries; CUDA execution errors and OOM during requests
are **not** swallowed or automatically retried by this startup optimization.

## Evidence and Acceptance

Server logs print base-model and adapter preparation seconds separately. When
requested, each Worker also reports cache hits, misses, original loads, fallback
count/reason, unique template count and source fingerprints. The plan/manifest
record the switch and changed source hashes. Worker startup receipts travel over
the existing reporter to `server_receipts.json` and `summary.adapter_startup`.
`summary.cpu_cache_fallback_workers` lists workers that disabled reuse or could
not support the requested mode. A successful fallback may still complete a valid
inference run; it is not evidence of successful cache acceleration.

Expected for this dataset without fallback: per Worker `misses=3`, `hits=99`,
`legacy_loads=3`, `unique_templates=3`, `fallbacks=0`. The initial GPU cache must
still be empty and the run must pass all existing output/drain/isolation checks.
Server startup, profiling and source verification remain outside replay timing.

CPU regression on 2026-11-14: **653 passed**, with existing dependency warnings;
RuntimeWarning was treated as an error. Tests cover true tiny Safetensors/FP16
packing, all three native ranks, 102 logical aliases, original-weight equality,
alias-local GPU handle behavior with CPU stand-ins, changed inputs, damaged cache,
partial binding failure, fallback, unsupported modes and managed receipts.

Actual native checkpoints were also checked on CPU: each rank had 288 tensor
fields compared exactly to an independently prepared original instance, for 864
fields across ranks 16/64/128. A second cached alias matched as well. Pinned memory
was simulated with CPU clones, CUDA initialization was forbidden, and neither
GPU transfers nor startup performance were validated. Receipt:
`/home/hzheng/rankflow-results/cpu-validation/adapter-cache-20261114/native_weights_check.json`.

The CPU preparation timings above are not real server startup measurements.
Host memory usage/layout changes, so do not mix optimized and earlier unoptimized
RR/RWPT samples; collect matched comparisons on the same code and option.
No change is made to routing weights, beta, memory budget, Worker startup order,
profiling, datasets, the original S-LoRA baseline or the unfinished beta suite.

## First Full GPU Replay (2026-11-14)

Run: `/home/hzheng/rankflow-results/runs/run-00d7679c813146629912eb990c4d00e6`.
Two L40 Workers on GPU 0,1; LLaMA-2-7B; 100 logical rank-16/64/128 adapters;
`w00_seed2027_production_reference_6rps`, 1440 requests / 240-second offered window;
RWPT-Active, beta=0.00954, w1/w2/w3=1/0.4/0, 15000 cells per Worker.

- Final status `completed`, `performance_result=true`, no errors, cleanup confirmed.
- Both Workers: 3 misses/preparations, 99 hits, 3 unique templates, no fallback.
- Worker 0: base preparation 19.630 s, adapter preparation 2.818 s, reported model
  initialization 22.45 s. Worker 1: 19.965 s / 2.788 s / 22.76 s respectively.
- Initial GPU adapter caches empty; final waiting/prefilling/active and dispatch
  ledgers all drained. GPU ownership sampling: 51 snapshots, no observation errors.
- All 1440 requests completed, all 100 logical IDs exercised; rank counts 115/756/569.
- Throughput 5.9204 req/s; average/P90 TTFT 0.30645/0.51138 s;
  average/P90 total latency 2.12977/4.12189 s; cache hit rate 43.33%.
- Offline strict client reanalysis passed with identical metrics; all 23 recorded
  source-file hashes matched at reanalysis. No new GPU run was started by the agent.
- 300 outputs were empty/whitespace, a retained quality warning. Exact token counts,
  valid protocol and independent decoding passed; this is not a semantic quality
  test or token-for-token equivalence with the previous unoptimized run (299 such outputs).

This validates the cached startup and full replay for the listed configuration,
not all execution modes, controlled alias-logit equivalence or GPU fault recovery.
Cache-error fallback was covered by CPU fault injection, not forced GPU failures.
Previous runs spent roughly 72 seconds per Worker on adapter preparation; the new
2.8-second observation is encouraging but not a controlled overall speedup claim.
Next perform same-code off/on timing under comparable file-cache conditions and
collect matched RR/RWPT performance runs with the same startup option.
