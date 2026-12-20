import json

import pytest

from benchmarks.workload_v2.capacity_calibration import build_profile, fit_capacity, fit_last_stable
from benchmarks.workload_v2.capacity_sweep import make_phase_trace


def points():
    return [
        {'pressure_rwpt': 500, 'p90_ttft_ms': 100},
        {'pressure_rwpt': 1000, 'p90_ttft_ms': 110},
        {'pressure_rwpt': 2000, 'p90_ttft_ms': 125},
        {'pressure_rwpt': 3000, 'p90_ttft_ms': 180},
        {'pressure_rwpt': 4000, 'p90_ttft_ms': 300},
        {'pressure_rwpt': 5000, 'p90_ttft_ms': 500},
    ]


def test_fit_detects_positive_knee_and_safety_margin():
    result = fit_capacity(points(), safety_factor=.9)
    assert result['knee_supported']
    assert 2000 < result['knee_rwpt'] < 4000
    assert result['capacity_rwpt'] == pytest.approx(result['knee_rwpt'] * .9)
    assert result['fit']['slope_gain_ms_per_rwpt'] > 0


def test_profile_binds_hardware_and_limits():
    result = build_profile(points(), gpu='NVIDIA L40', model='llama2-7b', beta=.00954,
                           batch_max_tokens=3072, num_token=15000)
    assert result['protocol'] == 'routing-capacity-v1'
    assert result['identity']['batch_max_tokens'] == 3072
    assert result['workers']['0']['capacity_rwpt'] < result['workers']['0']['knee_rwpt']


def test_last_stable_uses_predeclared_ttft_band():
    points = [
        {'pressure_rwpt': 100, 'p90_ttft_ms': 100},
        {'pressure_rwpt': 200, 'p90_ttft_ms': 110},
        {'pressure_rwpt': 300, 'p90_ttft_ms': 115},
        {'pressure_rwpt': 400, 'p90_ttft_ms': 150},
        {'pressure_rwpt': 500, 'p90_ttft_ms': 170},
    ]
    result = fit_last_stable(points, ttft_tolerance=.2, consecutive_violations=2)
    assert result['capacity_rwpt'] == 300
    assert result['overload_confirmed']
    assert result['ttft_limit_ms'] == pytest.approx(126)


@pytest.mark.parametrize('bad', [[], [{'pressure_rwpt': 1, 'p90_ttft_ms': 2}],
                                 [{'pressure_rwpt': 1, 'p90_ttft_ms': 2},
                                  {'pressure_rwpt': 1, 'p90_ttft_ms': 3},
                                  {'pressure_rwpt': 2, 'p90_ttft_ms': 4},
                                  {'pressure_rwpt': 3, 'p90_ttft_ms': 5}]])
def test_fit_rejects_insufficient_or_duplicate_points(bad):
    with pytest.raises(ValueError):
        fit_capacity(bad)


def test_make_phase_trace_preserves_target_rate_and_duration(tmp_path):
    source = tmp_path / 'source.jsonl'
    # 180s trace at 8 RPS (1440 requests)
    source.write_text(''.join(
        json.dumps({'req_id': i, 'req_time': i / 8.0, 'input_len': 512, 'output_len': 32}) + '\n'
        for i in range(1440)
    ))
    out = tmp_path / 'phase.jsonl'
    rows = make_phase_trace(source, out, rate=5.5, duration_s=45)
    assert len(rows) == 248
    assert rows[0]['req_time'] == pytest.approx(0.0)
    # Last request should land near duration_s * (N - 1) / N, NOT compressed to ~7.7s
    assert rows[-1]['req_time'] == pytest.approx(45.0 * 247 / 248, rel=1e-6)
    inter_arrivals = [b['req_time'] - a['req_time'] for a, b in zip(rows, rows[1:])]
    assert sum(inter_arrivals) / len(inter_arrivals) == pytest.approx(45.0 / 248, rel=1e-6)


def test_make_phase_trace_rejects_oversized_or_nonpositive_request(tmp_path):
    source = tmp_path / 'small.jsonl'
    source.write_text(''.join(
        json.dumps({'req_id': i, 'req_time': float(i)}) + '\n' for i in range(10)
    ))
    with pytest.raises(ValueError):
        make_phase_trace(source, tmp_path / 'o1.jsonl', rate=2.0, duration_s=10)
    with pytest.raises(ValueError):
        make_phase_trace(source, tmp_path / 'o2.jsonl', rate=0, duration_s=10)
    with pytest.raises(ValueError):
        make_phase_trace(source, tmp_path / 'o3.jsonl', rate=1.0, duration_s=0)


def test_capacity_sampler_interval_and_append(tmp_path, monkeypatch):
    from slora.server.router.dp_manager import DataParallelRouterManager
    from benchmarks.workload_v2.capacity_sweep import phase_pressure

    mgr = object.__new__(DataParallelRouterManager)
    monkeypatch.delenv('SLORA_CAPACITY_SAMPLE_INTERVAL_S', raising=False)
    assert mgr._resolve_capacity_sample_interval() == pytest.approx(0.5)
    monkeypatch.setenv('SLORA_CAPACITY_SAMPLE_INTERVAL_S', '0.25')
    assert mgr._resolve_capacity_sample_interval() == pytest.approx(0.25)
    monkeypatch.setenv('SLORA_CAPACITY_SAMPLE_INTERVAL_S', '0.01')
    assert mgr._resolve_capacity_sample_interval() == pytest.approx(0.1)
    monkeypatch.setenv('SLORA_CAPACITY_SAMPLE_INTERVAL_S', 'bad')
    assert mgr._resolve_capacity_sample_interval() == pytest.approx(0.5)

    sample_file = tmp_path / 'samples.jsonl'
    monkeypatch.setenv('SLORA_PERFORMANCE_RUN_ID', 'test-cap-run')
    vals = [1000, 2000, 3000, 4000, 5000]
    it = iter(vals)
    mgr._performance_snapshot = lambda run_id: {
        'run_id': run_id,
        'workers': {'0': {'pending_prefill_tokens': 0, 'prefilling_rwpt_tokens': 0, 'active_rwpt_tokens': next(it)}},
    }
    for _ in vals:
        assert mgr._append_capacity_sample(str(sample_file)) is True
    stats = phase_pressure(sample_file)
    assert stats['samples'] == 5
    assert stats['pressure_p50_rwpt'] == pytest.approx(3000.0)
    assert stats['pressure_rwpt'] == pytest.approx(4800.0)

