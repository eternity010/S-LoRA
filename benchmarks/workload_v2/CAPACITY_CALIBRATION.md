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
