#!/usr/bin/env python3
"""CPU-only compatibility checks for the current Q/K/V/O RankFlow backend."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


SUPPORTED_RANKS = (8, 16, 32, 64, 128)
TARGETS = {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
LLAMA1_7B_IDS = {'huggyllama/llama-7b', 'decapoda-research/llama-7b-hf'}


def check_config(config, model, expected_base):
    rank = config.get('r')
    if type(rank) is not int or rank not in SUPPORTED_RANKS:
        raise ValueError(f'Unsupported rank: {rank}; expected {SUPPORTED_RANKS}')
    actual_base = config.get('base_model_name_or_path')
    accepted = LLAMA1_7B_IDS if expected_base in LLAMA1_7B_IDS else {expected_base}
    if actual_base not in accepted:
        raise ValueError(f'Base model mismatch: adapter={actual_base}, expected={expected_base}')
    if config.get('peft_type') != 'LORA' or set(config.get('target_modules') or []) != TARGETS:
        raise ValueError('This backend requires standard LoRA on exactly Q/K/V/O projections')
    if (config.get('bias', 'none') != 'none' or config.get('fan_in_fan_out')
            or config.get('modules_to_save') or config.get('rank_pattern')
            or config.get('alpha_pattern') or config.get('layers_to_transform')
            or config.get('layer_replication') or config.get('use_dora')
            or config.get('use_rslora') or config.get('use_qalora')
            or config.get('lora_bias') or config.get('target_parameters')
            or config.get('alora_invocation_tokens')):
        raise ValueError('Adapter uses unsupported LoRA variants, saved modules, or partial layers')
    alpha = config.get('lora_alpha')
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('lora_alpha must be finite and positive')
    if (model.get('model_type') != 'llama' or model.get('hidden_size') != 4096
            or model.get('num_hidden_layers') != 32
            or model.get('num_attention_heads') != 32 or model.get('vocab_size') != 32000
            or model.get('num_key_value_heads', 32) != 32):
        raise ValueError('Expected the current LLaMA-7B MHA architecture')
    return rank


def check_shapes(shapes, rank, hidden_size=4096, layers=32):
    seen = set()
    for name, shape in shapes.items():
        match = re.fullmatch(
            r'base_model\.model\.model\.layers\.(\d+)\.self_attn\.'
            r'(q_proj|k_proj|v_proj|o_proj)\.lora_([AB])\.weight', name)
        if match is None:
            raise ValueError(f'Unsupported weight key: {name}')
        layer, module, side = match.groups()
        identity = (int(layer), module, side)
        expected = (rank, hidden_size) if side == 'A' else (hidden_size, rank)
        if tuple(shape) != expected or int(layer) >= layers or identity in seen:
            raise ValueError(f'Wrong shape/layer or duplicate tensor: {name}: {shape}')
        seen.add(identity)
    if len(seen) != layers * 8:
        raise ValueError(f'Incomplete Q/K/V/O weights: {len(seen)} tensors, expected {layers * 8}')


def inspect_adapter(adapter_dir, model_dir, expected_base, expected_rank=None):
    from safetensors import safe_open

    directory, model_dir = Path(adapter_dir), Path(model_dir)
    config_path = directory / 'adapter_config.json'
    model_path = model_dir / 'config.json'
    config = json.loads(config_path.read_text())
    model = json.loads(model_path.read_text())
    rank = check_config(config, model, expected_base)
    if expected_rank is not None and rank != expected_rank:
        raise ValueError(f'Rank mismatch: expected {expected_rank}, got {rank}')
    paths = sorted(directory.glob('*.safetensors')) or sorted(directory.glob('*.bin'))
    if not paths:
        raise ValueError('No adapter checkpoint found')
    if len(paths) != 1:
        raise ValueError('The current loader requires a single unsharded adapter checkpoint')
    shapes, hashes = {}, {}
    for path in paths:
        if path.suffix == '.safetensors':
            with safe_open(path, framework='pt', device='cpu') as weights:
                entries = {name: weights.get_slice(name).get_shape() for name in weights.keys()}
        else:
            import torch
            weights = torch.load(path, map_location='cpu', weights_only=True)
            entries = {name: list(tensor.shape) for name, tensor in weights.items()}
            del weights
        if set(entries) & set(shapes):
            raise ValueError('Duplicate tensors across checkpoint shards')
        shapes.update(entries)
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
    check_shapes(shapes, rank)
    return dict(status='compatible_structure', adapter_dir=str(directory.resolve()),
                expected_base=expected_base, declared_base=config['base_model_name_or_path'],
                rank=rank, adapter_cells=rank * 4, tensors=len(shapes), weight_sha256=hashes,
                config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                model_config_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                gpu_validated=False, base_weight_identity_verified=False,
                note='Structure and declared base checked; training claims/base weight identity are not certified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--expected-base-model', default='huggyllama/llama-7b')
    parser.add_argument('--expected-rank', type=int, choices=SUPPORTED_RANKS)
    args = parser.parse_args()
    print(json.dumps(inspect_adapter(args.adapter_dir, args.model_dir,
                                    args.expected_base_model, args.expected_rank), indent=2))


if __name__ == '__main__':
    main()
