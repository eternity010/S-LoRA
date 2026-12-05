# Routing Capacity Calibration

This document records the first routing-capacity profile for RankFlow. The
capacity is an empirically calibrated RWPT pressure guardrail; it is not the
same quantity as `batch_max_tokens`, and it is not assumed to transfer across
GPU models or serving configurations without re-calibration.

## Calibration protocol

`capacity_sweep` runs a fixed-rate, stepwise pressure sweep on one server:

1. Start one server and keep it alive for all rate points.
2. Reset the GPU adapter cache between rate points.
3. Run a short warmup at the target rate so adapter loading and request state
   reach a steady regime.
4. Clear the capacity-sample file after warmup.
5. Run the measured window and retain only its worker snapshots and request
   latency metrics.

For each snapshot, the pressure of a worker is defined as:

```text
worker_pressure = pending_prefill_tokens
                + prefilling_rwpt_tokens
                + active_rwpt_tokens
```

The pressure point for a rate is the P95 of the maximum worker pressure over
the measured snapshots. The response metric is P90 time-to-first-token (TTFT)
over the requests in that measured window.

The `last-stable` rule is intentionally simple and auditable:

```text
baseline = median(P90 TTFT of the two lowest-pressure points)
limit    = baseline * (1 + 0.20)
```

The first two consecutive points above `limit` are treated as confirmed
overload. The capacity is the pressure at the last point before that pair.
The 20% band and two-point confirmation rule are protocol parameters, not
hardware constants.

## First L40 profile

The first profile used:

```text
Hardware:       2 x NVIDIA L40
Base model:     NousResearch Llama-2-7B
Rank weights:    beta = 0.00954
Batch limit:    batch_max_tokens = 3072
KV token limit:  num_token = 15000
Routing:        round-robin during calibration
Trace:          w00_seed2027_production_reference_8rps.jsonl
Dataset:        azure_llama2_v2_release1
```

The local fine sweep produced the following measured points:

| Offered rate | P95 max-worker RWPT | P90 TTFT | Throughput |
|---:|---:|---:|---:|
| 5.5 RPS | 101,433 | 18.30 s | 6.64 RPS |
| 6.0 RPS | 121,781 | 20.45 s | 6.83 RPS |
| 6.5 RPS | 132,284 | 21.79 s | 7.13 RPS |
| 7.0 RPS | 148,354 | 24.32 s | 7.27 RPS |
| 7.5 RPS | 138,028 | 26.58 s | 6.75 RPS |
| 8.0 RPS | 145,832 | 28.80 s | 6.65 RPS |

The two lowest-pressure TTFT values give a baseline of approximately
`19.37 s`, and the 20% limit is approximately `23.25 s`. The 7.0 and 7.5
RPS points are the first consecutive violations. Therefore the first
machine-specific parameter is:

```text
routing_capacity = 132,284 RWPT
```

This value corresponds to the 6.5 RPS point. It should be treated as an
initial routing guardrail for this exact hardware/model/runtime combination,
not as a universal capacity constant. The 7.5 RPS pressure point is slightly
below the 7.0 RPS point because each 45-second phase contains only a small
number of server snapshots; the latency and throughput trends still confirm
the transition region around 6.5--7.0 RPS.

## Reproduction

The sweep entry point is:

```bash
python -m benchmarks.workload_v2.capacity_sweep \
  --dataset benchmarks/workload_v2/outputs/azure_llama2_v2_release1 \
  --trace traces/w00_seed2027_production_reference_8rps.jsonl \
  --gpu-ids 1,2 \
  --rates 5.5 6 6.5 7 7.5 8 \
  --warmup-seconds 15 \
  --measure-seconds 45 \
  --output /home/hzheng/rankflow-results/capacity-sweep/simple-l40-v8
```

The machine-readable result is emitted as
`phase_points.json`; `capacity_calibration` converts it into an auditable
profile using `--method last-stable`.

To enable this profile in a RankFlow replay, pass it explicitly:

```bash
python -m benchmarks.workload_v2.performance_replay \
  --run \
  --routing-strategy adapter-aware \
  --load-metric rwpt_active \
  --beta 0.00954 \
  --w1 1.0 --w2 0.4 \
  --routing-capacity 132284 \
  ...
```

When the option is omitted, the implementation keeps the legacy
`batch_max_tokens` normalization so existing TC and RWPT experiments remain
reproducible.

## 2026-12-04 Erratum and Single-GPU Re-Calibration Fix

Code inspection on 2026-12-04 confirmed two issues in the first profile above
(`routing_capacity = 132,284` RWPT):

1. **Timestamp compression bug in `capacity_sweep.py`**: `make_phase_trace()`
   previously divided sliced request timestamps (`source[:count]`, spanning
   ~31–45 s) by the full 180 s source trace duration before scaling to 45 s.
   Nominal 5.5–8.0 RPS phases were therefore compressed into the first 7.7–11.3 s
   (~32 RPS burst), explaining the 18.30 s baseline P90 TTFT and inflated
   `132,284` RWPT figure.
2. **Scale mismatch with `w2 = 0.4` and outdated `batch_max_tokens`**: pairing
   `C = 132,284` with `w2 = 0.4` raised the cache-affinity break-even threshold
   to `ΔRWPT* = (w1 / w2) * C = 330,710`, suppressing load balancing even under
   heavy overload. `capacity_sweep.py` also did not forward
   `SLORA_REPLAY_BATCH_MAX_TOKENS` (`8192`) or accept `--num-token`.

**Fixes applied (2026-12-04)**:
- Fixed `make_phase_trace()` to normalize by the slice's own span into
  `duration_s * (N - 1) / N`, with input/length validation and unit tests in
  `benchmarks/workload_v2/tests/test_capacity_calibration.py`.
- Added `--num-token` (default `15000`) and forwarded
  `SLORA_REPLAY_BATCH_MAX_TOKENS` from `plan['startup']['batch_max_tokens']`.
- Because `C` is a per-worker stability knee, single-GPU calibration is cleaner
  (no cross-worker RR jitter or max-worker bias) and faster; halve `--rates`
  relative to 2-GPU sweeps.
- Once `C` is properly calibrated as 1.0 single-worker stable capacity unit
  (with `w1 = 1.0`), `w2` acts as an explicit, tuning-free **policy preference
  knob** rather than a per-trace searched hyperparameter: `1 / w2` is the maximum
  extra load (in units of `C`) tolerated on a cached worker before sacrificing a
  cache hit (`w2 = 1.0` is the neutral default; `0.5 / 1.0 / 2.0` can be shown as
  a preference/sensitivity curve).

Lightweight (~3 min) single-GPU L40 re-calibration command (4 points straddling
the single-worker knee; `--measure-seconds 25` guarantees multiple 10 s server
snapshots without code changes):

```bash
conda activate slora
cd /home/hzheng/S-LoRA

env -u CUDA_VISIBLE_DEVICES \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.capacity_sweep \
    --dataset benchmarks/workload_v2/outputs/azure_llama2_v2_release1 \
    --trace traces/w00_seed2027_production_reference_8rps.jsonl \
    --gpu-ids 1 \
    --num-token 15000 \
    --rates 2.5 3.5 4.5 5.5 \
    --warmup-seconds 8 \
    --measure-seconds 25 \
    --output /home/hzheng/rankflow-results/capacity-sweep/l40-1gpu-15000-fast
```

### Measured Single-GPU L40 Profile (2026-12-05, `batch_max_tokens = 8192`, `num_token = 15000`)

Output directory: `/home/hzheng/rankflow-results/capacity-sweep/l40-1gpu-15000-fast`
(`capacity_profile_last_stable.json`, GPU 1):

| Single-GPU rate | Requests | P95 `RWPT_active` | P90 TTFT | Throughput | Note |
|---:|---:|---:|---:|---:|---|
| 2.5 RPS | 62 / 62 | 4,817.4 | 0.494 s | 2.36 RPS | `pending = 0` |
| 3.5 RPS | 88 / 88 | **8,993.4** | **0.563 s** | 2.29 RPS | Last stable (`< 0.634 s` band, `pending = 0`) |
| 4.5 RPS | 112 / 112 | 25,658.0 | 1.406 s | 2.90 RPS | Violation #1 (`active` hits ~16k pool cap, `pending > 0`) |
| 5.5 RPS | 138 / 138 | 36,684.1 | 6.000 s | 3.41 RPS | Violation #2 (confirmed overload) |

- Emitted parameter (`last-stable`): **`routing_capacity = 8,993.4` RWPT** (paired with neutral `w1 = 1.0, w2 = 1.0`).
- Methodological boundaries: (1) `C` reflects effective single-worker capacity under the configured `num_token = 15000` unified pool quota rather than pure compute saturation; (2) 25 s phases with 10 s server snapshots yield 2–4 samples per point (sufficient for exploratory calibration; use 45 s or 1 s sampling + 0.5 RPS steps around 3.0–5.0 RPS for final publication tables).
