# Reused-server w2 search

Implemented 2026-11-15. CPU acceptance passed; real consecutive GPU trials remain
to be validated by the first run. No beta hot update or routing formula change.

## Run

The original single `--w2` entry still launches one fresh server per invocation.
Use `--w2-values` to launch once and update weights between drained trials:

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.performance_replay \
  --run --gpu-ids 0,1 --cpu-adapter-cache \
  --trace traces/w00_seed2027_production_reference_8rps.jsonl \
  --routing-strategy adapter-aware --load-metric rwpt_active \
  --beta 0.00954 --num-token 15000 --w1 1 --w3 0 \
  --w2-values 0.1 0.2 0.4 0.8 1.6
```

Replace `--run` with `--dry-run` and hide CUDA devices for CPU preflight only.
`--w2` and `--w2-values` are mutually exclusive. At least two distinct finite,
nonnegative weights are required. RR cannot use this entry. Repeating the full
sweep in reverse order is a separate batch; no automatic best-run selection.

## Isolation and lifecycle

- Asset checks, GPU preflight, shared-runtime lock and server startup happen once.
  Beta, model, adapter aliases, requests, GPU topology and pool budget stay fixed.
- Before changing the next weight, require a fresh receipt that the previous
  trial's requests and dispatch ledger have drained under its previous config.
- Apply w2 with the existing acknowledged config API. Reset stats, clear all
  Worker adapter caches with reset acknowledgments, and require fresh zero-count,
  cold-cache, healthy/drained Worker receipts under the requested new weights.
- Router PID, routing epoch and server run identity must stay unchanged for the
  entire batch. Worker beta metadata must match the fixed Router beta.
- Reuse the strict HTTP/SSE client, independent decode checks, request timings,
  source/Git identity checks and sampled exclusive-GPU ownership checks.
- Only shutdown and owned-process cleanup happen after all trials, or immediately
  on failure/interruption. No external process is killed. Partial records remain.

This is **reused-server-reset-adapter-cache**, not fresh-server equivalence:
GPU kernels, allocator/runtime and host caches may remain warm. Do not silently
mix these trials with earlier fresh-server measurements. Startup, reset, config
updates, validation and file persistence stay outside each replay's timed window.

## Evidence

Default layout (the top ID belongs to the long-lived server):

```text
/home/hzheng/rankflow-results/runs/run-<batch-id>/
  manifest.json            managed-w2-sweep-v1, ordered weights/child paths
  summary.json             authoritative final batch status and per-trial metrics
  gpu_observations.json    full session observations
  server_log.txt           closed shared server log, also under logs/
  logs/
  trials/run-<trial-id>/
    manifest.json          trial config/fingerprint, server_run_id and parent links
    summary.json           own validation/metrics, cleanup and batch status
    request_records.jsonl  own 1440 requests; no merged time origin
    server_receipts.json   own before/after weights, counters and drain evidence
    gpu_observations.json  observations covering this trial
```

Parent and child IDs differ intentionally: receipts retain the actual server ID,
while every weight has its own trial ID. The parent manifest indexes hashes and
sizes of closed shared log/preflight files. The first w2 is used at startup, and
every trial, including the first, still executes the same acknowledged reset.

The parent `summary.json` is the authority. For conservative acceptance, all
trials must complete and the owned server must be cleaned before any child has
`performance_result=true`. On batch failure even completed earlier children
remain diagnostic evidence, not finalized performance results. Unstarted trials
are `not_run`. A persistence failure or missing valid parent invalidates the batch;
a child flag alone is insufficient. No averaging across candidate weights occurs.

No automatic database registration is added. The independent result store's
existing `import-managed` supports the old single-run protocol only; it must not
be used to disguise this new protocol as a fresh-server result. A batch-aware
manual import needs to verify the parent and register shared evidence separately.

## CPU acceptance

22 new sweep checks cover one startup/one shutdown, hot-update order, independent
counter resets/request evidence, immutable beta/resources/request plans, invalid
or duplicate weights, mutually exclusive CLI flags, CPU-only dry-run, unconfirmed
updates, failed resets, leftover counters, non-drained prior trials, changed server
identity, GPU interference, cancellation, failed cleanup and persistence errors.

All workload-v2 CPU regression: **220 passed**, RuntimeWarning treated as error.
Existing dependency deprecation warnings remain. Tests use fake GPU observations
and tiny CPU fixtures; they do not prove actual multi-trial GPU performance.

```bash
CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
python -m pytest -q benchmarks/workload_v2/tests -W error::RuntimeWarning
```
