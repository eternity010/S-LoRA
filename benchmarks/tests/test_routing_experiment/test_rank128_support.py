"""Rank-128 support and rejecting mismatched public checkpoints, CPU only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.rank_profile.check_adapter import check_config, check_shapes
from benchmarks.rank_profile.prepare_rank_adapters import slice_state_dict
from slora.models.peft.lora_adapter import get_lora_config
from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.worker_state import RoutingConfig, WorkerState


@pytest.fixture
def config():
    return dict(base_model_name_or_path='huggyllama/llama-7b', peft_type='LORA',
                r=128, lora_alpha=256, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'])


@pytest.fixture
def model():
    return dict(model_type='llama', hidden_size=4096, num_hidden_layers=32,
                num_attention_heads=32, vocab_size=32000)


def test_current_llama1_structure_accepts_native_rank128(config, model):
    assert check_config(config, model, 'decapoda-research/llama-7b-hf') == 128


@pytest.mark.parametrize('base', ['meta-llama/Llama-2-7b-hf', 'meta-llama/Meta-Llama-3-8B',
                                  'unknown/llama-7b', None])
def test_other_base_models_are_not_silently_used(config, model, base):
    config['base_model_name_or_path'] = base
    with pytest.raises(ValueError, match='Base model mismatch'):
        check_config(config, model, 'huggyllama/llama-7b')


@pytest.mark.parametrize('field,value', [
    ('r', 256), ('r', True), ('target_modules', ['q_proj', 'v_proj']),
    ('target_modules', ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj']),
    ('use_dora', True), ('use_rslora', True), ('rank_pattern', {'q_proj': 64}),
    ('modules_to_save', ['embed_tokens']), ('layers_to_transform', [0]),
    ('fan_in_fan_out', True), ('lora_alpha', float('nan')),
])
def test_unsupported_variants_are_rejected(config, model, field, value):
    config[field] = value
    with pytest.raises(ValueError):
        check_config(config, model, 'huggyllama/llama-7b')


def shapes(rank=128, hidden=8, layers=2):
    return {f'base_model.model.model.layers.{layer}.self_attn.{module}.lora_{side}.weight':
            (rank, hidden) if side == 'A' else (hidden, rank)
            for layer in range(layers) for module in ('q_proj', 'k_proj', 'v_proj', 'o_proj')
            for side in ('A', 'B')}


def test_full_rank128_weight_shapes():
    check_shapes(shapes(), 128, hidden_size=8, layers=2)


@pytest.mark.parametrize('damage', ['missing', 'rank64', 'default_key', 'extra', 'out_of_range'])
def test_weight_shapes_cannot_be_faked_by_changing_config_rank(damage):
    state = shapes()
    key = next(iter(state))
    if damage == 'missing':
        del state[key]
    elif damage == 'rank64':
        state[key] = (64, 8)
    elif damage == 'default_key':
        state[key.replace('.weight', '.default.weight')] = state.pop(key)
    elif damage == 'extra':
        state['lm_head.weight'] = (8, 8)
    else:
        state[key.replace('layers.0', 'layers.2')] = state.pop(key)
    with pytest.raises(ValueError):
        check_shapes(state, 128, hidden_size=8, layers=2)


def test_native128_can_be_sliced_down_not_padded_up():
    import torch
    source = {'q.lora_A.weight': torch.randn(128, 8), 'q.lora_B.weight': torch.randn(8, 128)}
    for rank in (8, 16, 32, 64, 128):
        state = slice_state_dict(source, rank, 128)
        assert state['q.lora_A.weight'].shape == (rank, 8)
        assert state['q.lora_B.weight'].shape == (8, rank)
    with pytest.raises(ValueError, match='Cannot expand rank'):
        slice_state_dict(source, 256, 128)


def test_native_safetensors_source_is_supported_for_rank_profiling(tmp_path, monkeypatch):
    import json
    import torch
    from safetensors.torch import save_file
    from benchmarks.rank_profile import prepare_rank_adapters

    source, target = tmp_path / 'source', tmp_path / 'output'
    source.mkdir()
    (source / 'adapter_config.json').write_text(json.dumps(dict(r=128, lora_alpha=256)))
    save_file({'q.lora_A.weight': torch.randn(128, 8),
               'q.lora_B.weight': torch.randn(8, 128)}, str(source / 'adapter_model.safetensors'))
    monkeypatch.setattr(sys, 'argv', ['prepare_rank_adapters.py', '--source-adapter', str(source),
                                     '--output-root', str(target), '--ranks', '64', '128'])
    prepare_rank_adapters.main()
    assert (target / 'rank128').resolve() == source
    state = torch.load(target / 'rank64/adapter_model.bin', map_location='cpu', weights_only=True)
    assert state['q.lora_A.weight'].shape == (64, 8)


def test_config_rank128_reaches_adapter_loader(tmp_path):
    import json
    path = tmp_path / 'native-rank128'
    path.mkdir()
    (path / 'adapter_config.json').write_text(json.dumps(dict(r=128)))
    config, resolved = get_lora_config(str(path) + '-0', False)
    assert config['r'] == 128 and resolved == str(path)


def test_rank128_changes_router_load_without_clamping_to64():
    router = AdapterAwareRouter(2, RoutingConfig(load_metric='rwpt_active', w1=1, w2=.4, w3=0))
    for worker, rwpt in ((0, 2081), (1, 1540)):
        router.update_worker_state(worker, WorkerState(
            worker_id=worker, cached_adapters={'a'}, active_rwpt_tokens=rwpt,
            cache_state_valid=True, is_healthy=True))
    assert router.calculate_score(0, 'a') < router.calculate_score(1, 'a')
    assert router.select_worker('a') == 1
