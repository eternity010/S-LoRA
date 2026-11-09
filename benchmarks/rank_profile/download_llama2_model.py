#!/usr/bin/env python3
"""Download pinned LLaMA-2-7B from an explicitly selected, verified source."""

import argparse
import fcntl
import getpass
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

if __package__:
    from .download_llama2_adapters import MANIFEST, fetch_file
else:
    from download_llama2_adapters import MANIFEST, fetch_file


BASE_METADATA = Path(__file__).with_name('llama2_base_download.json')
NOUS_METADATA = Path(__file__).with_name('llama2_nousresearch_download.json')
DEFAULT_DIR = Path('/disk14T_2/hzheng/models/llama2-7b')


def build_plan(assets, metadata, source='official'):
    canonical = assets['base_model']
    if source not in ('official', 'nousresearch'):
        raise ValueError(f'Unsupported model source: {source}')
    expected = canonical if source == 'official' else canonical['metadata_mirror']
    if (expected['repo_id'], expected['revision']) != (metadata['repo_id'], metadata['revision']):
        raise ValueError('Base metadata does not match pinned model source')
    if source == 'nousresearch' and metadata['weights'] != canonical['weights']:
        raise ValueError('Mirror weight sizes/hashes do not match official manifest')
    base = dict(canonical, repo_id=expected['repo_id'], revision=expected['revision'],
                canonical_repo_id=canonical['repo_id'], source=source)
    files = [dict(row) for row in metadata['metadata']]
    files.extend(dict(filename=w['filename'], bytes=w['bytes'], sha256=w['publisher_lfs_sha256'])
                 for w in base['weights'])
    for row in files:
        row['remote_filename'] = row['local_filename'] = row.pop('filename')
    return base, files


def expected_shapes():
    shapes = {'model.embed_tokens.weight': [32000, 4096],
              'lm_head.weight': [32000, 4096], 'model.norm.weight': [4096]}
    for layer in range(32):
        prefix = f'model.layers.{layer}.'
        for proj in ('q', 'k', 'v', 'o'):
            shapes[prefix + f'self_attn.{proj}_proj.weight'] = [4096, 4096]
        shapes[prefix + 'self_attn.rotary_emb.inv_freq'] = [64]
        for proj in ('gate', 'up'):
            shapes[prefix + f'mlp.{proj}_proj.weight'] = [11008, 4096]
        shapes[prefix + 'mlp.down_proj.weight'] = [4096, 11008]
        for norm in ('input_layernorm', 'post_attention_layernorm'):
            shapes[prefix + norm + '.weight'] = [4096]
    return shapes


def verify_metadata(directory, base):
    config = json.loads((directory / 'config.json').read_text())
    expected = dict(base['architecture_from_mirror_config'], intermediate_size=11008)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Model config mismatch: {key}: {config.get(key)!r} != {value!r}')
    index = json.loads((directory / 'model.safetensors.index.json').read_text())
    mapping = index['weight_map']
    if set(mapping) != set(expected_shapes()):
        raise ValueError('Unexpected or missing LLaMA-2-7B weight keys in index')
    if set(mapping.values()) != {w['filename'] for w in base['weights']}:
        raise ValueError('Index must refer to exactly the two pinned Safetensors shards')
    return index


def verify_shard_headers(directory, base, index):
    found, payload_bytes = {}, 0
    shapes = expected_shapes()
    for weight in base['weights']:
        with (directory / weight['filename']).open('rb') as handle:
            length_bytes = handle.read(8)
            if len(length_bytes) != 8:
                raise ValueError('Truncated Safetensors file')
            length = struct.unpack('<Q', length_bytes)[0]
            if not 0 < length <= 4 * 1024**2:
                raise ValueError('Unexpected Safetensors header length')
            tensors = json.loads(handle.read(length))
        payload_bytes += weight['bytes'] - 8 - length
        for name, tensor in tensors.items():
            if name == '__metadata__':
                continue
            if name in found or index['weight_map'].get(name) != weight['filename']:
                raise ValueError(f'Duplicate tensor or shard/index mismatch: {name}')
            dtype = 'F32' if name.endswith('.rotary_emb.inv_freq') else 'F16'
            if tensor['dtype'] != dtype or tensor['shape'] != shapes.get(name):
                raise ValueError(f'Unexpected shape/dtype: {name}')
            found[name] = weight['filename']
    if found != index['weight_map'] or payload_bytes != index['metadata']['total_size']:
        raise ValueError('Safetensors tensor coverage/payload size does not match index')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('official', 'nousresearch'), default='official',
                        help='Explicit source selection; never automatically falls back')
    parser.add_argument('--output-dir', type=Path, help='Defaults to a separate directory for each source')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='No network, token prompts or writes')
    mode.add_argument('--verify-only', action='store_true', help='Offline full-file verification; no writes')
    mode.add_argument('--metadata-only', action='store_true', help='Download only ~2.3 MiB config/tokenizer/license files')
    parser.add_argument('--license-confirmed', action='store_true',
                        help='Confirm you have reviewed Llama 2 terms and selected-source access conditions')
    parser.add_argument('--prompt-token', action='store_true',
                        help='Read token using a hidden terminal prompt; otherwise use HF_TOKEN')
    args = parser.parse_args(argv)
    if args.source == 'nousresearch' and args.prompt_token:
        parser.error('Public NousResearch source needs no token; omit --prompt-token')
    metadata_path = BASE_METADATA if args.source == 'official' else NOUS_METADATA
    base, files = build_plan(json.loads(MANIFEST.read_text()),
                             json.loads(metadata_path.read_text()), args.source)
    if args.metadata_only:
        files = [f for f in files if not f['local_filename'].endswith('.safetensors')]
    default = DEFAULT_DIR if args.source == 'official' else DEFAULT_DIR.with_name('llama2-7b-nousresearch')
    directory = (args.output_dir or default).expanduser().resolve()
    total = sum(f['bytes'] for f in files)
    print(f'Source {args.source}: {base["repo_id"]} @ {base["revision"]}', flush=True)
    print(f'{total / 1024**3:.3f} GiB -> {directory}; no LoRA downloads or GPU use', flush=True)
    if args.dry_run:
        print(json.dumps(files, indent=2))
        return 0
    token = None
    if not args.verify_only:
        if not args.license_confirmed:
            parser.error('Review model terms and source access conditions, then pass --license-confirmed')
        if not shutil.which('curl'):
            raise RuntimeError('curl is required')
        if args.source == 'official':
            if args.prompt_token and not sys.stdin.isatty():
                parser.error('--prompt-token requires an interactive terminal; otherwise set HF_TOKEN privately')
            token = getpass.getpass('Hugging Face read token (hidden): ') if args.prompt_token else os.environ.get('HF_TOKEN')
            if not token or any(c.isspace() for c in token):
                parser.error('Use --prompt-token or set HF_TOKEN privately; never put tokens in command arguments')
        directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / '.download.lock'
    if lock_path.is_symlink():
        raise ValueError(f'Refusing symlink lock: {lock_path}')
    # Offline verification does not create a lock or modify an existing directory.
    lock = None
    try:
        if not args.verify_only:
            lock = lock_path.open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another downloader holds the output-directory lock')
            remaining = 0
            for spec in files:
                target = directory / spec['local_filename']
                partial = target.with_name(target.name + '.part')
                present = target.stat().st_size if target.is_file() else (
                    partial.stat().st_size if partial.is_file() else 0)
                remaining += max(0, spec['bytes'] - present)
            if shutil.disk_usage(directory).free < remaining + 256 * 1024**2:
                raise RuntimeError('Not enough filesystem free space (including 256 MiB headroom)')
        extra_weights = {p.name for pattern in ('*.safetensors', '*.bin')
                         for p in directory.glob(pattern)} - {w['filename'] for w in base['weights']}
        if extra_weights:
            raise ValueError(f'Refusing mixed model directory with unexpected weights: {sorted(extra_weights)}')
        if args.source == 'nousresearch' and (directory / 'generation_config.json').exists():
            raise ValueError('Mirror route excludes generation_config.json; use a clean source-specific directory')
        index = None
        for spec in files:
            if spec['local_filename'].endswith('.safetensors') and index is None:
                index = verify_metadata(directory, base)
            fetch_file(base, spec, directory, verify_only=args.verify_only, auth_token=token)
        if index is None:
            index = verify_metadata(directory, base)
        if not args.metadata_only:
            verify_shard_headers(directory, base, index)
        if not args.verify_only:
            receipt = dict(status='metadata_checked' if args.metadata_only else 'downloaded_and_structurally_checked',
                           repo_id=base['repo_id'], revision=base['revision'], files=files,
                           source=args.source, canonical_repo_id=base['canonical_repo_id'],
                           weights_sha256_match_official_manifest=not args.metadata_only,
                           auxiliary_files_from_selected_source=True,
                           complete_weights_verified=not args.metadata_only, gpu_validated=False)
            name = 'metadata_receipt.json' if args.metadata_only else 'download_receipt.json'
            target = directory / name
            temporary = directory / (name + '.tmp')
            if target.is_symlink() or temporary.is_symlink():
                raise ValueError('Refusing symlink receipt')
            temporary.write_text(json.dumps(receipt, indent=2) + '\n')
            temporary.replace(target)
    finally:
        if lock is not None:
            lock.close()
    if args.metadata_only:
        print('PASS: metadata checked only; complete weights and GPU validation remain pending.', flush=True)
    else:
        print('PASS: pinned files and model structure checked; GPU inference remains untested.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nInterrupted; rerun the same command to resume .part files.', file=sys.stderr)
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        if error.returncode == 22:
            print('HTTP download failed. Check selected-source access; official 401/403 may require account approval or read-token permissions. No fallback source is used.', file=sys.stderr)
        else:
            print(f'curl failed (exit {error.returncode}); partial files retained for resumption.', file=sys.stderr)
        sys.exit(1)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'ERROR: {error}\nExisting/partial files retained.', file=sys.stderr)
        sys.exit(1)
