"""Real tiny Safetensors/FP16 packing on CPU, with pinned memory and CUDA mocked."""

import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from slora.models.peft import lora_adapter
from slora.models.peft.cpu_adapter_cache import CPUAdapterCache, HOME_FIELDS
from slora.server.router.model_infer import model_rpc
from slora.server.router.worker_state_reporter import WorkerStateReporter


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU test must not initialize CUDA')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.Tensor, 'cuda', forbidden)
    monkeypatch.setattr(torch.Tensor, 'pin_memory', lambda self: self.clone())
    monkeypatch.setattr(torch.Tensor, 'is_pinned', lambda self: True)


@pytest.fixture
def assets(tmp_path, monkeypatch):
    network = dict(hidden_size=8, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=2)

    def create(name='native', rank=2, offset=0):
        directory = tmp_path / name
        directory.mkdir()
        config = dict(r=rank, lora_alpha=rank * 2, target_modules=['q_proj','k_proj','v_proj','o_proj'])
        (directory / 'adapter_config.json').write_text(json.dumps(config))
        weights = {}
        for layer in range(2):
            for projection in ('q','k','v','o'):
                for side in ('A','B'):
                    shape = (rank, 8) if side == 'A' else (8, rank)
                    weights[f'base_model.model.model.layers.{layer}.self_attn.{projection}_proj.lora_{side}.weight'] = (
                        torch.arange(rank * 8, dtype=torch.float32).reshape(shape) / 100 + offset)
        save_file(weights, directory / 'adapter_model.safetensors')
        return directory

    original = lora_adapter.load_hf_weights
    loader = Mock(wraps=original)
    monkeypatch.setattr(lora_adapter, 'load_hf_weights', loader)

    def load(directory, index=0, cache=None, **kwargs):
        return lora_adapter.LoraTpPartAdapter(0, 1, f'{directory}-{index}', network,
                                             swap=True, cpu_cache=cache, **kwargs)
    return create, load, loader, network


def assert_same_weights(left, right):
    for a, b in zip(left.layers, right.layers):
        for name in HOME_FIELDS:
            assert torch.equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize('rank', [16, 64, 128])
def test_alias_reuse_preserves_original_packing_and_is_cold(assets, rank):
    create, load, loader, _ = assets
    path = create(rank=rank)
    reference = load(path)
    cache = CPUAdapterCache()
    first = load(path, 1, cache)
    second = load(path, 2, cache)
    assert loader.call_count == 2  # Reference and one physical preparation.
    assert first is not second and first.lora_dir != second.lora_dir
    assert not first.is_on_gpu() and not second.is_on_gpu()
    assert_same_weights(reference, first)
    assert_same_weights(reference, second)
    for a, b in zip(first.layers, second.layers):
        assert a is not b
        assert a.w_combined_home is b.w_combined_home
    assert cache.report()['hits'] == 1 and cache.report()['misses'] == 1


def test_102_aliases_only_prepare_three_sources(assets):
    create, load, loader, _ = assets
    paths = [create('small',16), create('medium',64), create('large',128)]
    cache = CPUAdapterCache()
    adapters = [load(path, i, cache) for i in range(34) for path in paths]
    assert loader.call_count == 3
    assert len({id(a) for a in adapters}) == 102
    assert cache.report()['hits'] == 99 and cache.report()['unique_templates'] == 3


def test_gpu_load_and_offload_remain_alias_local(assets, monkeypatch):
    create, load, _, _ = assets
    path, cache = create(), CPUAdapterCache()
    a, b = load(path, 0, cache), load(path, 1, cache)
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, *args, **kw:
                        self.clone() if args and args[0] == 'cuda' else original_to(self, *args, **kw))
    home = a.layers[0].w_combined_home.clone()
    a.load_to_gpu()
    assert a.is_on_gpu() and not b.is_on_gpu()
    b.load_to_gpu()
    assert a.layers[0].w_combined is not b.layers[0].w_combined
    a.layers[0].w_combined.zero_()
    assert torch.equal(b.layers[0].w_combined, home)
    assert torch.equal(b.layers[0].w_combined_home, home)
    a.offload_from_gpu()
    assert not a.is_on_gpu() and b.is_on_gpu()
    a.load_to_gpu()
    assert torch.equal(a.layers[0].w_combined, home)


def test_same_rank_different_physical_weights_do_not_alias(assets):
    create, load, loader, _ = assets
    cache = CPUAdapterCache()
    a = load(create('first'), 0, cache)
    b = load(create('second', offset=1), 0, cache)
    assert loader.call_count == 2 and cache.report()['hits'] == 0
    assert not torch.equal(a.layers[0].w_combined_home, b.layers[0].w_combined_home)


@pytest.mark.parametrize('change', ['config','weights','network'])
def test_changed_inputs_invalidate_identity(assets, change):
    create, load, loader, network = assets
    path, cache = create(), CPUAdapterCache()
    first = load(path, 0, cache)
    if change == 'config':
        config = json.loads((path/'adapter_config.json').read_text())
        config['lora_alpha'] = 10
        (path/'adapter_config.json').write_text(json.dumps(config))
    elif change == 'weights':
        from safetensors.torch import load_file
        weights = load_file(path/'adapter_model.safetensors')
        save_file({k:v+1 for k,v in weights.items()}, path/'adapter_model.safetensors')
    else:
        network['num_hidden_layers'] = 1
    second = load(path, 1, cache)
    assert loader.call_count == 2 and cache.report()['hits'] == 0
    if change == 'config':
        assert first.scaling == 2 and second.scaling == 5


def test_invalid_cached_tensor_falls_back_and_disables_remaining_reuse(assets):
    create, load, loader, _ = assets
    path, cache = create(), CPUAdapterCache()
    reference = load(path, 0, cache)
    key, prepared = next(iter(cache.entries.items()))
    broken = (prepared.layers[0][0].float(),) + prepared.layers[0][1:]
    cache.entries[key] = replace(prepared, layers=(broken,) + prepared.layers[1:])
    second = load(path, 1, cache)
    third = load(path, 2, cache)
    assert loader.call_count == 3 and cache.disabled
    assert cache.report()['fallbacks'] == 1 and cache.report()['hits'] == 0
    assert_same_weights(reference, second)
    assert_same_weights(reference, third)


def test_partial_binding_is_cleared_before_original_loader(assets, monkeypatch):
    create, load, loader, _ = assets
    path, cache = create(), CPUAdapterCache()
    reference = load(path, 0, cache)
    signature = cache._signature
    calls = 0
    def fail_after_binding(paths):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('injected post-bind failure')
        return signature(paths)
    monkeypatch.setattr(cache, '_signature', fail_after_binding)
    target = load(path, 1, cache)
    assert loader.call_count == 2 and cache.disabled
    assert_same_weights(reference, target)
    assert target.layers[0].w_combined_home is not reference.layers[0].w_combined_home


def test_publish_failure_keeps_already_loaded_original_weights(assets, monkeypatch):
    create, load, loader, _ = assets
    path, cache = create(), CPUAdapterCache()
    monkeypatch.setattr(cache, '_validate', Mock(side_effect=RuntimeError('publish rejected')))
    first = load(path, 0, cache)
    assert loader.call_count == 1 and cache.disabled
    second = load(path, 1, cache)
    assert loader.call_count == 2
    assert_same_weights(first, second)


def test_identity_error_falls_back(assets, monkeypatch):
    create, load, loader, _ = assets
    cache = CPUAdapterCache()
    monkeypatch.setattr(cache, '_identity', Mock(side_effect=OSError('cannot hash')))
    adapter = load(create(), 0, cache)
    assert loader.call_count == 1 and cache.disabled and not adapter.is_on_gpu()


def test_original_loader_failure_is_not_swallowed_or_retried(assets):
    create, load, loader, _ = assets
    path, cache = create(), CPUAdapterCache()
    loader.side_effect = RuntimeError('original load failed')
    with pytest.raises(RuntimeError, match='original load failed'):
        load(path, 0, cache)
    assert loader.call_count == 1 and not cache.disabled


def test_rpc_initialization_uses_opt_in_and_keeps_registered_aliases(assets, monkeypatch):
    create, _, loader, network = assets
    path = create()
    monkeypatch.setenv('SLORA_CPU_ADAPTER_CACHE', '1')
    monkeypatch.setattr(model_rpc.torch.cuda, 'set_device', Mock())
    monkeypatch.setattr(model_rpc, 'get_model_config', lambda *a, **kw: dict(network, model_type='llama'))
    monkeypatch.setattr(model_rpc, 'Llama2TpPartModel', lambda *a, **kw: SimpleNamespace(mem_manager=None))
    monkeypatch.setattr(model_rpc.InferAdapter, 'init', Mock(return_value=SimpleNamespace()))
    monkeypatch.setattr(model_rpc, 'set_random_seed', Mock())
    params = SimpleNamespace(swap=True, dummy=False, no_lora_swap=False, no_mem_pool=False,
                             bmm=False, pool_size_lora=0)
    server = model_rpc.ModelRpcServer()
    aliases = [f'{path}-0', f'{path}-1']
    report = server.exposed_init_model(0, 1, '/unused', aliases, 1000, 'HF', [], params, None)
    assert loader.call_count == 1 and report['cpu_adapter_cache']['hits'] == 1
    assert server.adapter_id == {aliases[0]:0, aliases[1]:1, None:2}
    assert len(server.adapters) == 3 and server.adapters[-1] is None
    assert all(not a.is_on_gpu() for a in server.adapters[:-1])


def test_local_rpc_returns_startup_receipt():
    client = model_rpc.ModelRpcClient.__new__(model_rpc.ModelRpcClient)
    client.use_rpc = False
    receipt = {'cpu_adapter_cache': {'hits':99}}
    client._init_model = Mock(return_value=receipt)
    result = asyncio.run(client.init_model(0,1,'model',[],1000,'HF',[],None,None))
    assert result is receipt


def test_reporter_retains_actual_startup_metadata():
    startup = dict(requested=True, hits=99, misses=3)
    reporter = WorkerStateReporter(0, state_getter=lambda:dict(profiled_alpha=1, adapter_startup=startup))
    state = reporter.get_current_state()
    assert reporter._create_state_message(state)['adapter_startup'] == startup
    assert reporter._create_state_message(state)['adapter_startup'] == startup


def test_in_place_cpu_mutation_disables_cache(assets):
    create, load, loader, _ = assets
    path, cache = create(), CPUAdapterCache()
    first = load(path, 0, cache)
    first.layers[0].w_combined_home.zero_()
    second = load(path, 1, cache)
    assert cache.disabled and loader.call_count == 2
    assert not torch.equal(first.layers[0].w_combined_home, second.layers[0].w_combined_home)


@pytest.mark.parametrize('mode', ['off','bmm','no_mem_pool','no_lora_swap','dummy','no_lora','no_swap'])
def test_disabled_or_unsupported_modes_keep_original_constructor(monkeypatch, mode):
    monkeypatch.setenv('SLORA_CPU_ADAPTER_CACHE', '0' if mode == 'off' else '1')
    monkeypatch.setattr(model_rpc.torch.cuda, 'set_device', Mock())
    network = dict(model_type='llama', num_key_value_heads=2, num_attention_heads=2,
                   num_hidden_layers=2, hidden_size=8)
    monkeypatch.setattr(model_rpc, 'get_model_config', lambda *a, **kw: network)
    monkeypatch.setattr(model_rpc, 'Llama2TpPartModel', lambda *a, **kw:
                        SimpleNamespace(mem_manager=None, config=network))
    monkeypatch.setattr(model_rpc.InferAdapter, 'init', Mock())
    monkeypatch.setattr(model_rpc.NaiveInferAdapter, 'init', Mock())
    monkeypatch.setattr(model_rpc, 'set_random_seed', Mock())
    constructor = Mock(return_value=object())
    monkeypatch.setattr(model_rpc, 'LoraTpPartAdapter', constructor)
    flags = dict(swap=True, dummy=False, no_lora_swap=False, no_mem_pool=False,
                 bmm=False, no_lora=False, pool_size_lora=0)
    if mode == 'no_swap':
        flags['swap'] = False
    elif mode != 'off':
        flags[mode] = True
    report = model_rpc.ModelRpcServer().exposed_init_model(
        0,1,'unused',['/alias-0','/alias-1'],1000,'HF',[],SimpleNamespace(**flags),None)
    assert constructor.call_count == 2
    assert all('cpu_cache' not in call.kwargs for call in constructor.call_args_list)
    assert report is None if mode == 'off' else report['cpu_adapter_cache']['supported'] is False
