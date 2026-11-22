import json

import pytest

from benchmarks.workload_v2.capacity_calibration import build_profile, fit_capacity, fit_last_stable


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
