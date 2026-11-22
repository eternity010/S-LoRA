import pytest

from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.worker_state import RoutingConfig, WorkerState
from benchmarks.routing_experiment.config import ExperimentConfig


def test_calibrated_capacity_only_changes_rwpt_normalization():
    config = RoutingConfig(
        load_metric='rwpt_active',
        batch_max_tokens=3072,
        routing_capacity=132284,
        w1=0.0,
        w2=1.0,
    )
    router = AdapterAwareRouter(1, config)

    assert router.capacity_for_metric('rwpt_active') == pytest.approx(132284.0)
    assert router.capacity_for_metric('rwpt') == pytest.approx(132284.0)
    assert router.capacity_for_metric('token_count_active') == pytest.approx(3072.0)
    assert config.rwpt_capacity == pytest.approx(132284.0)

    router.update_worker_state(0, WorkerState(worker_id=0, active_rwpt_tokens=132284))
    assert router.calculate_score(0, '/missing-adapter') == pytest.approx(-1.0)


def test_routing_capacity_round_trips_and_legacy_default_is_preserved():
    calibrated = RoutingConfig(batch_max_tokens=3072, routing_capacity=132284)
    restored = RoutingConfig.from_dict(calibrated.to_dict())
    assert restored == calibrated

    legacy = RoutingConfig(batch_max_tokens=3072)
    assert legacy.rwpt_capacity == pytest.approx(3072.0)


def test_experiment_config_forwards_capacity_to_server():
    config = ExperimentConfig(
        routing_strategy='adapter-aware', num_adapters=10, alpha=.1,
        req_rate=1.0, duration=1, gpu_ids='1,2', num_workers=2,
        routing_capacity=132284,
    )
    args = config.to_server_args()
    assert args[args.index('--routing-capacity') + 1] == '132284'


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_routing_capacity_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        RoutingConfig(routing_capacity=value)
