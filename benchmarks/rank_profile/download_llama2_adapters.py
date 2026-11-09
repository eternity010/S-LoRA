#!/usr/bin/env python3
"""Download only pinned LLaMA-2 LoRAs with curl; no base weights or GPU needed."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

if __package__:
    from .check_adapter import check_config, check_shapes
else:
    from check_adapter import check_config, check_shapes


MANIFEST = Path(__file__).with_name('llama2_assets.json')
DEFAULT_ROOT = Path('/disk14T_2/hzheng/models/llama2-adapters')


def build_plan(manifest, ranks):
    candidates = {a['rank']: a for a in manifest['adapters'] if a['rank'] in (16, 64)}
    candidates[128] = manifest['license_and_storage_review']['preferred_rank128_alternative']
    metadata = {a['rank']: a for a in manifest['adapter_download_metadata']}
    plan = []
    for rank in sorted(set(ranks)):
        asset, small = candidates[rank], metadata[rank]
        if (asset['repo_id'], asset['revision']) != (small['repo_id'], small['revision']):
            raise ValueError(f'rank {rank}: metadata does not match pinned weight source')
        files = [dict(f) for f in small['files']]
        files.append(dict(remote_filename=asset['filename'],
                          local_filename='adapter_model.safetensors',
                          bytes=asset['bytes'], sha256=asset['publisher_lfs_sha256']))
        plan.append(dict(asset, files=files))
    return plan


def validate_file(path, spec):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular non-symlink file: {path}')
    if path.stat().st_size != spec['bytes']:
        raise ValueError(f'Wrong file size: {path}; expected {spec["bytes"]} bytes')
    digest = hashlib.sha256()
    git_digest = hashlib.sha1(f'blob {spec["bytes"]}\0'.encode()) if 'git_blob_sha1' in spec else None
    if 'sha256' not in spec and git_digest is None:
        raise ValueError(f'No pinned checksum for {path}')
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
            if git_digest is not None:
                git_digest.update(chunk)
    if 'sha256' in spec and digest.hexdigest() != spec['sha256']:
        raise ValueError(f'SHA-256 mismatch: {path}; file retained, not overwritten')
    if git_digest is not None and git_digest.hexdigest() != spec['git_blob_sha1']:
        raise ValueError(f'Git blob checksum mismatch: {path}; file retained, not overwritten')


def fetch_file(asset, spec, directory, verify_only=False, auth_token=None):
    if auth_token is not None and (not auth_token or any(c.isspace() for c in auth_token)):
        raise ValueError('Token must be nonempty and contain no whitespace')
    target = directory / spec['local_filename']
    partial = target.with_name(target.name + '.part')
    if target.exists() or target.is_symlink():
        validate_file(target, spec)
        print(f'  Verified existing {target.name}', flush=True)
        return
    if verify_only:
        raise FileNotFoundError(f'Missing {target}')
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise ValueError(f'Refusing unsafe partial path: {partial}')
    if partial.exists() and partial.stat().st_size > spec['bytes']:
        raise ValueError(f'Oversized partial file retained: {partial}')
    if not partial.exists() or partial.stat().st_size < spec['bytes']:
        url = (f'https://huggingface.co/{asset["repo_id"]}/resolve/'
               f'{asset["revision"]}/{spec["remote_filename"]}')
        print(f'  Downloading {spec["remote_filename"]} ({spec["bytes"]} bytes)', flush=True)
        command = [
            'curl', '--disable', '--fail', '--location', '--show-error', '--progress-bar',
            '--proto', '=https', '--proto-redir', '=https',
            '--connect-timeout', '30', '--speed-time', '90', '--speed-limit', '1024',
            '--retry', '5', '--retry-delay', '3', '--continue-at', '-',
            '--output', str(partial),
        ]
        options = dict(check=True)
        if auth_token is not None:
            # Read sensitive headers via stdin, never process arguments or on-disk files.
            command.extend(['--header', '@-'])
            options['input'] = f'Authorization: Bearer {auth_token}\n'.encode()
        subprocess.run(command + [url], **options)
    validate_file(partial, spec)
    # Publish without replacing an existing destination, even if another tool created it.
    os.link(str(partial), str(target))
    partial.unlink()


def verify_structure(asset, directory, architecture):
    config = json.loads((directory / 'adapter_config.json').read_text())
    rank = check_config(config, architecture, asset['declared_base_model'])
    if rank != asset['rank'] or config['lora_alpha'] != asset['lora_alpha']:
        raise ValueError(f'Unexpected rank/alpha in {directory}')
    with (directory / 'adapter_model.safetensors').open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        if length != asset['remote_header_bytes'] or length > 1024 * 1024:
            raise ValueError(f'Unexpected Safetensors header length in {directory}')
        header = handle.read(length)
    if hashlib.sha256(header).hexdigest() != asset['remote_header_sha256']:
        raise ValueError(f'Safetensors header checksum mismatch in {directory}')
    tensors = {k: v for k, v in json.loads(header).items() if k != '__metadata__'}
    if len(tensors) != asset['tensor_count'] or any(v['dtype'] != asset['dtype']
                                                for v in tensors.values()):
        raise ValueError(f'Unexpected tensor count/dtype in {directory}')
    check_shapes({k: v['shape'] for k, v in tensors.items()}, rank)


def process_plan(plan, root, architecture, verify_only=False):
    for asset in plan:
        directory = root / f'rank{asset["rank"]}'
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f'Refusing unexpected rank directory: {directory}')
        if not verify_only:
            directory.mkdir(exist_ok=True)
        print(f'Rank {asset["rank"]}: {asset["repo_id"]} @ {asset["revision"]}', flush=True)
        for spec in asset['files']:
            fetch_file(asset, spec, directory, verify_only=verify_only)
        verify_structure(asset, directory, architecture)
        if not verify_only:
            receipt = dict(status='downloaded_and_structurally_checked',
                           repo_id=asset['repo_id'], revision=asset['revision'],
                           rank=asset['rank'], files=asset['files'],
                           base_model=asset['declared_base_model'],
                           base_weights_downloaded=False, base_weight_identity_verified=False,
                           gpu_validated=False, intended_use='academic research only')
            path = directory / 'download_receipt.json'
            temporary = directory / 'download_receipt.json.tmp'
            if path.is_symlink() or temporary.is_symlink():
                raise ValueError(f'Refusing symlink receipt in {directory}')
            temporary.write_text(json.dumps(receipt, indent=2) + '\n')
            temporary.replace(path)
        print(f'  PASS: SHA-256, configuration and all Q/K/V/O shapes; no GPU test', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--ranks', nargs='+', type=int, choices=(16, 64, 128), default=[16, 64, 128])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Print the plan; no network or file writes')
    mode.add_argument('--verify-only', action='store_true', help='Offline checks; no downloads or file writes')
    parser.add_argument('--research-only', action='store_true',
                        help='Confirm intended research use; does not accept third-party terms for you')
    args = parser.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text())
    plan = build_plan(manifest, args.ranks)
    root = args.output_root.expanduser().resolve()
    total = sum(f['bytes'] for asset in plan for f in asset['files'])
    print(f'LoRA only: {total / 1024**2:.2f} MiB -> {root}', flush=True)
    print('Rank-64 is research-only. Review Llama 2 terms; no base model will be downloaded.', flush=True)
    if args.dry_run:
        print(json.dumps([dict(rank=a['rank'], repo_id=a['repo_id'], revision=a['revision'],
                               files=a['files']) for a in plan], indent=2))
        return 0
    if not args.verify_only and not args.research_only:
        parser.error('Download requires --research-only; review the documented license conditions first')
    architecture = manifest['base_model']['architecture_from_mirror_config']
    if args.verify_only:
        process_plan(plan, root, architecture, verify_only=True)
    else:
        if not shutil.which('curl'):
            raise RuntimeError('curl is required; no Python package upgrades are needed')
        root.mkdir(parents=True, exist_ok=True)
        lock_path = root / '.download.lock'
        if lock_path.is_symlink():
            raise ValueError(f'Refusing symlink lock: {lock_path}')
        with lock_path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f'Another downloader holds the lock in {root}')
            remaining = 0
            for asset in plan:
                for spec in asset['files']:
                    path = root / f'rank{asset["rank"]}' / spec['local_filename']
                    part = path.with_name(path.name + '.part')
                    present = path.stat().st_size if path.is_file() else (
                        part.stat().st_size if part.is_file() else 0)
                    remaining += max(0, spec['bytes'] - present)
            if shutil.disk_usage(root).free < remaining + 64 * 1024**2:
                raise RuntimeError('Insufficient filesystem free space (including 64 MiB headroom)')
            process_plan(plan, root, architecture)
    print('All selected adapters passed. Base model and GPU validation are still pending.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nInterrupted; rerun the same command to resume .part files.', file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}\nExisting/partial files retained; no checksum failures were ignored.',
              file=sys.stderr)
        sys.exit(1)
