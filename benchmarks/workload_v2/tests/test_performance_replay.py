"""CPU-only preflight, local HTTP streaming, cancellation and metric contracts."""

import asyncio
import copy
import json
from unittest.mock import Mock

from aiohttp import web
import pytest

from benchmarks.workload_v2 import performance_replay as perf
from benchmarks.workload_v2.common import render_prompt, sha256, write_json, write_jsonl
# The performance preflight deliberately reuses the completed functional preflight.
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer


def test_prepare_is_repeatable_and_does_not_claim_a_run(assets):
    config, plan, _ = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer())
    _, again, _ = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer())
    assert plan['input_fingerprint'] == again['input_fingerprint']
    assert not config.allow_shared_gpu and not plan['validation_log_required']
    assert config.alpha == 1.0 and len(plan['requests']) == 100
    assert plan['stage'] == perf.STAGE and not plan['performance_result']
    assert 'full_trace_replayed' not in plan
    assert plan['requests'][98]['adapter_dir'].endswith('rank128-32')
    assert plan['startup']['batch_max_tokens'] == 8192


def test_prepare_uses_model_context_for_long_requests(assets):
    dataset, manifest, rows = assets
    model_config = dataset.parent / 'model' / 'config.json'
    write_json(model_config, {'max_position_embeddings': 4096})
    manifest['tokenizer']['file_sha256']['config.json'] = sha256(model_config)
    manifest['max_total_tokens'] = 4096
    rows[0].update(input_len=4000, output_len=96)
    write_jsonl(dataset / 'trace.jsonl', rows)
    manifest['file_sha256']['trace.jsonl'] = sha256(dataset / 'trace.jsonl')
    manifest_path = dataset / 'dataset_manifest.json'
    write_json(manifest_path, manifest)
    write_json(dataset / 'audit_report.json', dict(status='passed', errors=[], warnings=[], source_verified=True,
               manifest_sha256=sha256(manifest_path)))
    _, plan, _ = perf.prepare_plan(dataset, 'trace.jsonl', tokenizer=Tokenizer())
    assert plan['identity']['request_limits'] == {'input': 4095, 'total': 4096}
    assert plan['requests'][0]['input_len'] == 4000
    with pytest.raises(ValueError, match='Invalid request length/rank'):
        perf.prepare_plan(dataset, 'trace.jsonl', num_token=4000, tokenizer=Tokenizer())


@pytest.mark.parametrize('options', [dict(beta=float('nan')), dict(w2=float('inf')), dict(w1=-1),
                                    dict(num_token=0), dict(num_token=1.5), dict(beta=True),
                                    dict(routing_strategy='invalid'), dict(load_metric='invalid')])
def test_prepare_rejects_invalid_options(assets, options):
    with pytest.raises(ValueError):
        perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer(), **options)


@pytest.mark.parametrize('options', [dict(beta=.00845), dict(w2=.5), dict(routing_strategy='round-robin'),
                                    dict(load_metric='token_count_active'), dict(cpu_adapter_cache=True)])
def test_method_options_change_identity_not_the_requests(assets, options):
    _, first, _ = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer())
    _, other, _ = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer(), **options)
    assert first['requests'] == other['requests']
    assert first['input_fingerprint'] != other['input_fingerprint']


def test_cpu_cache_switch_is_default_off_and_sealed_in_identity(assets):
    _, plan, _ = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer())
    assert plan['startup'] == {'cpu_adapter_cache': False, 'batch_max_tokens': 8192}
    plan['startup']['cpu_adapter_cache'] = True
    with pytest.raises(ValueError, match='identity changed'):
        perf.validate_plan(plan)


def test_cpu_cache_switch_must_be_boolean(assets):
    with pytest.raises(ValueError, match='boolean'):
        perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer(), cpu_adapter_cache=1)


def test_identity_mutation_is_detected(assets):
    _, plan, _ = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer())
    plan['identity']['config']['profiled_rank_beta'] = 1
    with pytest.raises(ValueError, match='identity changed'):
        perf.validate_plan(plan)


def test_cli_dry_run_does_not_launch_services(assets, monkeypatch, capsys):
    forbidden = Mock(side_effect=AssertionError('HTTP replay must not start'))
    monkeypatch.setattr(perf, 'replay_requests', forbidden)
    with pytest.raises(SystemExit) as error:
        perf.main([])
    assert error.value.code == 2
    real_prepare = perf.prepare_plan
    monkeypatch.setattr(perf, 'prepare_plan', lambda *a, **kw:
                        real_prepare(*a, **kw, tokenizer=Tokenizer()))
    assert perf.main(['--dry-run', '--dataset', str(assets[0]), '--trace', 'trace.jsonl']) == 0
    output = json.loads(capsys.readouterr().out)
    assert output['server_started'] is False and output['performance_result'] is False
    forbidden.assert_not_called()


def small_plan(duration=.04):
    rows = [dict(trace_req_id=i, req_time=i * duration / 4, adapter_id=i,
                 rank=16 if i == 0 else 128, input_len=7 + i, output_len=2,
                 adapter_dir=f'/fixture/rank{i}-0') for i in range(2)]
    return dict(protocol=perf.PROTOCOL, cpu_preflight_passed=True, requests=rows,
                request_plan_sha256=perf.json_digest(rows),
                trace=dict(duration_s=duration, requests=2, target_rps=2 / duration))


class Decoder:
    def decode(self, ids, **kwargs):
        return ''.join({1: '', 13: '\n', 14: '汉'}[token] for token in ids)


def events(blank=False):
    return [dict(token=dict(id=13, text='\n', logprob=-.1), finished=False),
            dict(token=dict(id=13 if blank else 14, text='\n' if blank else '汉', logprob=-.2), finished=True)]


async def local_replay(kind='valid', *, only_fail_first=False, duration=.04, timeout=.5, buffer=None):
    plan, bodies, count = small_plan(duration), [], 0

    async def handler(request):
        nonlocal count
        body = await request.json()
        body['_connection_id'] = id(request.transport)
        bodies.append(body)
        index = count
        count += 1
        mode = kind if not only_fail_first or index == 0 else 'valid'
        if mode == 'http500':
            return web.Response(status=500, text='test failure')
        if mode == 'redirect':
            return web.Response(status=302, headers={'Location': '/must-not-follow'})
        if mode == 'timeout':
            await asyncio.sleep(.08)
        data = events(mode == 'blank')
        if mode == 'early_finish':
            data[0]['finished'] = True
        elif mode == 'missing_finish':
            data[-1]['finished'] = False
        elif mode == 'abort':
            data[-1]['finished'] = -1
        elif mode == 'bad_id':
            data[0]['token']['id'] = 32000
        elif mode == 'nan':
            data[0]['token']['logprob'] = float('nan')
        elif mode == 'too_many':
            data.append(data[-1])
        elif mode == 'too_few':
            data.pop()
        elif mode == 'wrong_text':
            data[-1]['token']['text'] = 'wrong'
        elif mode == 'empty':
            for event in data:
                event['token'].update(id=1, text='')
        elif mode == 'extra_metadata':
            data[0]['unused'] = float('nan')
        payload = b': heartbeat\n\nevent: message\n' + b''.join(
            b'data:' + json.dumps(event, ensure_ascii=False).encode() + b'\n\n' for event in data)
        if mode == 'bad_json':
            payload = b'data: {invalid}\n\n'
        elif mode == 'missing_delimiter':
            payload = payload[:-1]
        elif mode == 'truncated_line':
            payload = payload[:-2]
        elif mode == 'multiple_data_lines':
            payload = payload.replace(b'\n\ndata:', b'\ndata:')
        elif mode == 'crlf':
            payload = payload.replace(b'\n', b'\r\n')
        if mode == 'slow':
            await asyncio.sleep(.07)
        response = web.StreamResponse(headers={'Content-Type': 'text/plain' if mode == 'bad_type' else 'text/event-stream'})
        try:
            await response.prepare(request)
            if mode == 'preamble_delay':
                await response.write(b': preamble\n\n')
                await asyncio.sleep(.03)
            if mode == 'fragmented':
                for start in range(0, len(payload), 3):
                    await response.write(payload[start:start + 3])
                    await asyncio.sleep(0)
            else:
                await response.write(payload)
            await response.write_eof()
        except ConnectionResetError:
            pass  # Expected when the deliberately malformed/slow peer loses its client.
        return response

    app = web.Application()
    app.router.add_post('/generate_stream', handler)

    async def redirect_target(request):
        raise AssertionError('redirect followed')

    app.router.add_route('*', '/must-not-follow', redirect_target)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    try:
        await site.start()
        port = runner.addresses[0][1]
        result = await perf.replay_requests(f'http://127.0.0.1:{port}', plan, timeout_s=timeout, records=buffer)
        summary = perf.summarize(plan, result['records'], result['elapsed_s'], Decoder())
        return plan, result, summary, bodies
    finally:
        await runner.cleanup()


@pytest.mark.parametrize('kind', ['valid', 'fragmented', 'blank', 'empty', 'extra_metadata', 'crlf'])
def test_local_http_success_fragmentation_and_exact_inputs(kind):
    plan, result, summary, bodies = asyncio.run(local_replay(kind))
    assert summary['status'] == 'passed', summary
    assert summary['completed_requests'] == 2 and not summary['performance_result']
    assert summary['metrics']['benchmark_time_s'] >= plan['trace']['duration_s']
    assert summary['metrics']['throughput_rps'] <= plan['trace']['target_rps']
    for body in bodies:
        row = next(row for row in plan['requests'] if row['adapter_dir'] == body['lora_dir'])
        assert body['inputs'] == render_prompt(row['input_len'])
        assert body['parameters'] == dict(do_sample=False, ignore_eos=True, max_new_tokens=2)
    if kind in ('blank', 'empty'):
        assert summary['empty_or_whitespace_requests'] == 2 and summary['warnings']
    assert len({row['request_id'] for row in result['records']}) == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('kind', ['http500', 'redirect', 'early_finish', 'missing_finish', 'abort', 'bad_id',
                                 'nan', 'too_many', 'too_few', 'bad_json', 'missing_delimiter',
                                 'truncated_line', 'multiple_data_lines', 'bad_type', 'wrong_text'])
def test_local_http_failures_are_not_successes(kind):
    _, result, summary, _ = asyncio.run(local_replay(kind))
    assert summary['status'] == 'failed' and summary['completed_requests'] == 0
    assert summary['failed_requests'] == 2 and summary['metrics']['throughput_rps'] == 0
    assert summary['metrics']['avg_ttft_s'] is None
    assert summary['schedule_delay_samples'] == 2
    json.dumps(result, allow_nan=False)


def test_timeout_is_recorded_without_retry_and_partial_success_is_visible():
    _, result, summary, bodies = asyncio.run(local_replay('timeout', only_fail_first=True, timeout=.02))
    assert len(bodies) == 2 and len(result['records']) == 2
    assert summary['status'] == 'failed' and summary['completed_requests'] == 1
    assert summary['failed_requests'] == 1 and summary['schedule_delay_samples'] == 2
    assert any('Timeout' in (row['error'] or '') for row in result['records'])


def test_tail_drain_is_included_in_denominator():
    plan, result, summary, _ = asyncio.run(local_replay('slow', duration=.01))
    assert result['elapsed_s'] > .07 > plan['trace']['duration_s']
    assert summary['metrics']['throughput_rps'] == 2 / result['elapsed_s']


def test_requests_overlap_instead_of_waiting_for_previous_response():
    _, result, summary, _ = asyncio.run(local_replay('slow', only_fail_first=True))
    first, second = result['records']
    assert summary['status'] == 'passed'
    assert second['sent_s'] < first['finished_s']
    assert second['finished_s'] < first['finished_s']


def test_heartbeat_is_not_counted_as_first_token():
    _, result, summary, _ = asyncio.run(local_replay('preamble_delay'))
    assert summary['status'] == 'passed'
    assert all(row['ttft_s'] >= .025 for row in result['records'])


def test_connection_pool_reuses_an_idle_connection():
    _, _, summary, bodies = asyncio.run(local_replay(duration=.2))
    assert summary['status'] == 'passed'
    assert len({body['_connection_id'] for body in bodies}) == 1


def test_proxy_environment_is_ignored(monkeypatch):
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        monkeypatch.setenv(key, 'http://127.0.0.1:1')
    for key in ('no_proxy', 'NO_PROXY'):
        monkeypatch.delenv(key, raising=False)
    _, _, summary, _ = asyncio.run(local_replay())
    assert summary['status'] == 'passed'


def synthetic_records(plan):
    records = []
    for i, row in enumerate(plan['requests']):
        sent = row['req_time'] + .01 * (i + 1)
        ttft, latency = .1 * (i + 1), .2 * (i + 1)
        records.append(dict(row, request_id=f'fixture-{i}', scheduled_s=row['req_time'], sent_s=sent,
                            send_delay_s=sent - row['req_time'], first_token_s=sent + ttft,
                            finished_s=sent + latency, ttft_s=ttft, latency_s=latency,
                            success=True, error=None, http_status=200, tokens=events()))
    return records


def test_metric_values_units_and_percentile_contract():
    plan = small_plan(1)
    summary = perf.summarize(plan, synthetic_records(plan), 1.2, Decoder())
    assert summary['status'] == 'passed', summary
    metrics = summary['metrics']
    assert metrics['throughput_rps'] == pytest.approx(2 / 1.2)
    assert metrics['avg_ttft_s'] == pytest.approx(.15)
    assert metrics['p90_ttft_s'] == pytest.approx(.19)
    assert metrics['avg_latency_s'] == pytest.approx(.3)
    assert metrics['p90_latency_s'] == pytest.approx(.38)
    assert metrics['p90_send_delay_s'] == pytest.approx(.019)
    assert summary['metric_definitions']['time_unit'] == 's'
    assert not summary['performance_result'] and 'strip_throughput' not in metrics


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'unknown', 'runtime_id', 'rank', 'ttft',
                                   'delta', 'early_send', 'late_finish', 'bool_id', 'decode',
                                   'unhashable_trace_id', 'unhashable_runtime_id'])
def test_bad_offline_records_cannot_produce_a_pass(damage):
    plan = small_plan(1)
    rows = synthetic_records(plan)
    if damage == 'missing':
        rows.pop()
    elif damage == 'duplicate':
        rows.append(copy.deepcopy(rows[0]))
    elif damage == 'unknown':
        rows[0]['trace_req_id'] = 99
    elif damage == 'runtime_id':
        rows[0]['request_id'] = rows[1]['request_id']
    elif damage == 'rank':
        rows[0]['rank'] = 64
    elif damage == 'ttft':
        rows[0]['ttft_s'] = float('nan')
    elif damage == 'delta':
        rows[0]['latency_s'] = .001
    elif damage == 'early_send':
        rows[1]['sent_s'] = 0
    elif damage == 'late_finish':
        rows[0]['finished_s'] = 9
    elif damage == 'bool_id':
        rows[1]['trace_req_id'] = True
    elif damage == 'unhashable_trace_id':
        rows[0]['trace_req_id'] = {}
    elif damage == 'unhashable_runtime_id':
        rows[0]['request_id'] = []
    else:
        rows[0]['tokens'][-1]['token']['text'] = 'wrong'
    assert perf.summarize(plan, rows, 1.2, Decoder())['status'] == 'failed'


@pytest.mark.parametrize('elapsed', [0, .5, float('nan'), float('inf')])
def test_invalid_measurement_window_has_no_throughput(elapsed):
    plan = small_plan(1)
    result = perf.summarize(plan, synthetic_records(plan), elapsed, Decoder())
    assert result['status'] == 'failed' and result['metrics']['throughput_rps'] is None
    json.dumps(result, allow_nan=False)


def test_modified_plan_is_rejected_before_network(monkeypatch):
    plan = small_plan()
    plan['requests'][0]['output_len'] = 3
    with pytest.raises(ValueError, match='plan changed'):
        asyncio.run(perf.replay_requests('http://127.0.0.1:1', plan))


def test_cancellation_retains_attempts_and_closes_client_tasks(monkeypatch):
    entered = None

    async def scenario():
        nonlocal entered
        entered = asyncio.Event()

        class FakeResponse:
            async def __aenter__(self):
                entered.set()
                await asyncio.sleep(60)

            async def __aexit__(self, *args):
                return False

        class Session:
            def post(self, *a, **kw):
                return FakeResponse()

        import aiohttp
        closed = []

        class Context:
            def __init__(self, **kw):
                assert kw['trust_env'] is False
                self.connector = kw['connector']

            async def __aenter__(self):
                return Session()

            async def __aexit__(self, *args):
                await self.connector.close()
                closed.append(True)

        monkeypatch.setattr(aiohttp, 'ClientSession', Context)
        records = []
        task = asyncio.create_task(perf.replay_requests('http://unused', small_plan(), records=records))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed == [True]
        assert records and all(row['error'].startswith('CancelledError') for row in records)
        assert all(row['finished_s'] is not None and not row['success'] for row in records)
        assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]

    asyncio.run(scenario())
