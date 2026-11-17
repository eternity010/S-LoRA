"""CPU acceptance of controlled batch planning, timing boundaries and ownership."""

import copy
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.rank_profile import mixed_prefill as profile
from benchmarks.rank_profile import mixed_prefill_worker as worker


class Tokenizer:
    def encode(self, text):
        return [1, 2] + [3] * text.count(' a')


@pytest.fixture
def plan(tmp_path, monkeypatch):
    model, adapters = tmp_path / 'model', tmp_path / 'adapters'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps(dict(rms_norm_eps=1e-5, max_position_embeddings=4096)))
    for rank in profile.RANKS:
        directory = adapters / f'rank{rank}'
        directory.mkdir(parents=True)
        (directory / 'adapter_config.json').write_text(json.dumps(dict(r=rank)))
        (directory / 'weights.fixture').write_bytes(str(rank).encode())
    def inspect(directory, base, expected, rank):
        return dict(adapter_dir=str(directory), rank=rank,
            config_sha256=profile.sha256(directory / 'adapter_config.json'),
            weight_sha256={'weights.fixture': profile.sha256(directory / 'weights.fixture')})
    monkeypatch.setattr(profile, 'inspect_adapter', inspect)
    return profile.prepare(model, adapters, tokenizer=Tokenizer(), warmups=2, repetitions=5)


def rows_for(plan):
    rows = []
    for phase, repetition, case, order in profile.schedule(plan):
        cost = 2 + case['rwpt'] * .02 + repetition * .001
        rows.append(dict(case_id=case['case_id'], phase=phase, repetition=repetition,
            rank_order=[case['ranks'][i] for i in order], adapter_order=[case['adapter_dirs'][i] for i in order],
            batch_size=case['batch_size'], input_lengths=[case['input_len']] * case['batch_size'], total_tokens=case['raw_tokens'],
            runtime_max_rank=max(case['ranks']), runtime_max_input_len=case['input_len'],
            branch_from_runtime_dimensions=('triton_prefill' if case['batch_size'] >= 2 and case['input_len'] >= 200
                and max(case['ranks']) >= 64 else 'bgmv'),
            request_ids=[f'{phase}-{repetition}-{case["case_id"]}-{j}' for j in range(case['batch_size'])],
            resident_before=plan['resident_cells'], resident_after=plan['resident_cells'],
            free_cells_before=plan['num_token'] - sum(plan['resident_cells'].values()),
            free_cells_after=plan['num_token'] - sum(plan['resident_cells'].values()),
            engine_cuda_ms=cost, engine_wall_ms=cost + 1, prefill_wall_ms=cost + 2,
            init_batch_wall_ms=.1, cleanup_wall_ms=.1,
            output_tokens=[dict(id=i + 1, logprob=-.1) for i in range(case['batch_size'])]))
    return rows


def test_plan_controls_shape_native_aliases_and_pure_holdout_split(plan):
    assert len(plan['cases']) == 12
    assert Counter(c['split'] for c in plan['cases']) == {'pure_training': 6, 'mixed_holdout': 6}
    assert sum(plan['resident_cells'].values()) == 1664
    assert all(len(set(c['adapter_dirs'])) == 2 for c in plan['cases'])
    assert all(len(ids) == int(n) for n, ids in plan['prompts'].items())
    assert plan['fingerprint'] == profile.json_digest({k:v for k,v in plan.items() if k != 'fingerprint'})
    assert not plan['performance_result'] and not plan['base_weight_identity_rechecked']


@pytest.mark.parametrize('option,value', [('gpu_id', -1), ('beta', float('nan')), ('beta', -1),
    ('warmups', 0), ('repetitions', 1), ('lengths', [512]), ('lengths', [256, 256]),
    ('lengths', [256, 2048]), ('lengths', [256, 1600]), ('num_token', 1000),
    ('batch_sizes', []), ('batch_sizes', [1, 1]), ('batch_sizes', [3])])
def test_invalid_plans_rejected_before_gpu_or_assets(plan, option, value):
    kwargs = dict(tokenizer=Tokenizer(), warmups=2, repetitions=5)
    kwargs[option] = value
    with pytest.raises(ValueError):
        profile.prepare(plan['model'], plan['adapter_root'], **kwargs)


def test_schedule_is_seeded_complete_and_randomizes_request_order(plan):
    a, b = list(profile.schedule(plan)), list(profile.schedule(plan))
    assert a == b and len(a) == 84
    assert {tuple(order) for _, _, _, order in a} == {(0, 1), (1, 0)}
    assert len({(phase, rep, case['case_id']) for phase, rep, case, _ in a}) == len(a)


def test_analysis_uses_same_parameter_count_and_does_not_fit_beta(plan):
    report = profile.analyze(plan, rows_for(plan))
    assert report['measured_batches'] == 60 and len(report['cases']) == 12
    assert report['scale_fits']['rwpt']['holdout_mape_pct'] < .001
    assert report['scale_fits']['tc']['holdout_mape_pct'] > .1
    assert all(f['fitted_parameters'] == 2 for f in report['scale_fits'].values())
    assert not report['beta_fitted'] and not report['routing_capacity_updated'] and not report['performance_result']


def test_holdout_never_changes_scale_coefficients(plan):
    rows = rows_for(plan)
    original = profile.analyze(plan, rows)
    ids = {c['case_id'] for c in plan['cases'] if c['split'] == 'mixed_holdout'}
    for row in rows:
        if row['case_id'] in ids:
            row['engine_cuda_ms'] += 50
            row['engine_wall_ms'] += 50
            row['prefill_wall_ms'] += 50
    altered = profile.analyze(plan, rows)
    for name in ('tc', 'rwpt'):
        for coefficient in ('intercept_ms', 'ms_per_work_unit'):
            assert altered['scale_fits'][name][coefficient] == original['scale_fits'][name][coefficient]


def test_single_references_never_change_double_batch_scale_fit(plan):
    expanded = profile.prepare(plan['model'], plan['adapter_root'], tokenizer=Tokenizer(),
        warmups=2, repetitions=5, batch_sizes=(1, 2))
    assert len(expanded['cases']) == 18
    assert Counter(c['split'] for c in expanded['cases']) == {
        'single_reference': 6, 'pure_training': 6, 'mixed_holdout': 6}
    rows = rows_for(expanded)
    original = profile.analyze(expanded, rows)
    assert original['measured_batches'] == 90 and len(original['batch_size_comparison']) == 6
    assert original['scale_fit_batch_size'] == 2
    for row in rows:
        if row['batch_size'] == 1:
            assert row['branch_from_runtime_dimensions'] == 'bgmv'
            for key in ('engine_cuda_ms', 'engine_wall_ms', 'prefill_wall_ms'):
                row[key] += 1000
    altered = profile.analyze(expanded, rows)
    assert altered['scale_fits'] == original['scale_fits']


def test_single_only_has_no_empty_holdout_fit(plan):
    single = profile.prepare(plan['model'], plan['adapter_root'], tokenizer=Tokenizer(),
        warmups=2, repetitions=5, batch_sizes=(1,))
    report = profile.analyze(single, rows_for(single))
    assert len(report['cases']) == 6 and report['measured_batches'] == 30
    assert report['scale_fits'] == {} and report['scale_fit_batch_size'] is None


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'rank', 'length', 'adapter', 'resident',
                                  'kv', 'time', 'nested_time', 'token', 'request_id'])
def test_bad_measurements_never_pass_analysis(plan, damage):
    rows = copy.deepcopy(rows_for(plan))
    row = rows[0]
    if damage == 'missing':
        rows.pop()
    elif damage == 'duplicate':
        rows.append(copy.deepcopy(row))
    elif damage == 'rank':
        row['rank_order'][0] = 8
    elif damage == 'length':
        row['input_lengths'][0] += 1
    elif damage == 'adapter':
        row['adapter_order'][0] = 'another'
    elif damage == 'resident':
        row['resident_after'] = {}
    elif damage == 'kv':
        row['free_cells_after'] -= 1
    elif damage == 'time':
        row['engine_cuda_ms'] = float('nan')
    elif damage == 'nested_time':
        row['prefill_wall_ms'] = .0001
    elif damage == 'token':
        row['output_tokens'][0]['id'] = 32000
    else:
        row['request_ids'][0] = row['request_ids'][1]
    with pytest.raises(ValueError):
        profile.analyze(plan, rows)


def test_identity_detects_asset_and_plan_changes(plan):
    altered = copy.deepcopy(plan)
    altered['beta'] = .5
    with pytest.raises(ValueError, match='plan changed'):
        profile.validate_plan(altered)
    path = Path(next(iter(plan['asset_sha256'])))
    path.write_text('{}')
    with pytest.raises(ValueError, match='Asset changed'):
        profile.validate_plan(plan)


def test_timer_wraps_the_real_forward_once_and_keeps_result():
    result = object()
    class Engine:
        def __init__(self, model, adapters, **kwargs):
            pass
        def forward(self, **kwargs):
            self.max_lora_dim, self.max_b_seq_len = 128, 256
            return result
    module = SimpleNamespace(LoraUnorderedBatchInfer=Engine)
    event = lambda **kwargs: SimpleNamespace(record=Mock(), synchronize=Mock(), elapsed_time=lambda end: 2.5)
    torch = SimpleNamespace(cuda=SimpleNamespace(Event=event, synchronize=Mock()),
        isfinite=lambda x: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)))
    observations = []
    assert worker.install_engine_timer(module, torch, observations) is Engine
    engine = module.LoraUnorderedBatchInfer(None, [SimpleNamespace(r=16), SimpleNamespace(r=128)])
    assert engine.forward(batch_size=2, total_token_num=512) is result
    assert len(observations) == 1 and observations[0]['engine_cuda_ms'] == 2.5
    assert observations[0]['branch_from_runtime_dimensions'] == 'triton_prefill'


@pytest.mark.parametrize('batch_size', [1, 2])
def test_measurement_constructs_one_batch_and_frees_kv(plan, batch_size):
    case = dict(plan['cases'][0])
    case.update(batch_size=batch_size, ranks=case['ranks'][:batch_size],
                adapter_dirs=case['adapter_dirs'][:batch_size], raw_tokens=case['input_len'] * batch_size)
    observations = []
    manager = SimpleNamespace(can_use_mem_size=plan['num_token'] - sum(plan['resident_cells'].values()))
    server = SimpleNamespace(cache={}, model=SimpleNamespace(mem_manager=manager),
        exposed_check_lora_memory=lambda: dict(adapter_cells_by_dir=plan['resident_cells']))
    def add(bid, requests, dtype):
        assert dtype == 'fp16' and len(requests) == batch_size
        server.cache[bid] = SimpleNamespace(input_lengths=[len(r['input_id']) for r in requests],
            adapter_dirs=[r['adapter_dir'] for r in requests], nopad_total_token_num=case['raw_tokens'], requests=requests)
        manager.can_use_mem_size -= case['raw_tokens']
    def prefill(bid):
        observations.append(dict(engine_cuda_ms=1., engine_wall_ms=.000001, rank_order=case['ranks'],
                                 batch_size=batch_size, total_tokens=case['raw_tokens']))
        return {r['request_id']: (1, {'logprob': -.1}) for r in server.cache[bid].requests}
    def remove(bid):
        server.cache.pop(bid)
        manager.can_use_mem_size += case['raw_tokens']
    server.exposed_add_batch, server.exposed_prefill_batch, server.exposed_remove_batch = add, prefill, remove
    row = worker.measure_one(server, SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock())),
        observations, plan, case, list(range(batch_size)), 'measured', 0)
    assert row['free_cells_before'] == row['free_cells_after'] and not server.cache
    assert row['resident_before'] == row['resident_after'] == plan['resident_cells']


class FakeObserver:
    def __init__(self, *args):
        self.inventory, self.samples = [], []
    def sample(self):
        self.samples.append(dict(errors=[]))


def execute_parent(plan, tmp_path, *, failure=None):
    runner = SimpleNamespace(_acquire_runtime_lock=Mock(), _check_gpu_availability=Mock(return_value={}),
        _local_http=SimpleNamespace(close=Mock()), _stop_server=Mock(), server_process=None)
    calls = []
    def popen(command, **kwargs):
        calls.append(command)
        assert kwargs['start_new_session'] and kwargs['env']['CUDA_VISIBLE_DEVICES'] == str(plan['gpu_id'])
        assert 'SLORA_ROUTING_SHADOW' not in kwargs['env']
        output = Path(command[-1]).parent
        profile.atomic_write(output / 'worker_status.json', dict(status='completed', fingerprint=plan['fingerprint'],
            registered_adapter_cells=plan['resident_cells'], input_params=dict(max_total_token_num=plan['num_token'],
                batch_max_tokens=plan['batch_max_tokens'], max_req_total_len=2048, max_lora_ratio=.2,
                swap=True, no_kernel=False, no_lora=False, bmm=False, no_mem_pool=False)))
        profile.atomic_write(output / 'measurements.jsonl', rows_for(plan), jsonl=True)
        return SimpleNamespace(pid=12345, poll=lambda: None, wait=Mock(return_value=0))
    if failure == 'occupied':
        runner._check_gpu_availability.side_effect = RuntimeError('Selected GPU is occupied')
    if failure == 'cleanup':
        runner._stop_server.side_effect = RuntimeError('Owned process remains')
    def stop():
        if getattr(runner, 'server_log', None):
            runner.server_log.close()
    if failure != 'cleanup':
        runner._stop_server.side_effect = stop
    result, code = profile.run(plan, output_root=tmp_path, runner_factory=lambda **kwargs: runner,
                               observer_factory=FakeObserver, popen=popen)
    if getattr(runner, 'server_log', None):
        runner.server_log.close()
    return result, code, calls


def test_owned_cpu_lifecycle_never_becomes_a_routing_performance_result(plan, tmp_path, monkeypatch):
    monkeypatch.setenv('SLORA_ROUTING_SHADOW', 'inherited')
    result, code, calls = execute_parent(plan, tmp_path / 'results')
    assert code == 0 and result['diagnostic_result'] and not result['performance_result']
    assert len(calls) == 1 and os.environ['SLORA_ROUTING_SHADOW'] == 'inherited'
    directory = tmp_path / 'results' / result['run_id']
    assert (directory / 'release.json').is_file() and (directory / 'analysis.json').is_file()


@pytest.mark.parametrize('failure', ['occupied', 'cleanup'])
def test_failure_cannot_be_saved_as_a_valid_diagnostic(plan, tmp_path, failure):
    result, code, calls = execute_parent(plan, tmp_path / 'results', failure=failure)
    assert code == 1 and not result['diagnostic_result'] and not result['performance_result']
    if failure == 'occupied':
        assert not calls


def test_cli_dry_run_never_starts_a_worker(plan, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(profile, 'prepare', lambda *a, **kw: plan)
    monkeypatch.setattr(profile, 'run', Mock(side_effect=AssertionError('GPU runner forbidden')))
    assert profile.main(['--dry-run', '--output-root', str(tmp_path / 'not-created')]) == 0
    assert not (tmp_path / 'not-created').exists()
    report = json.loads(capsys.readouterr().out)
    assert report['measured_batches'] == 60 and not report['gpu_initialized']
