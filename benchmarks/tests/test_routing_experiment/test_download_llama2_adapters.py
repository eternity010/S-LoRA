"""Offline download safety tests; never fetch weights or start a GPU."""

import hashlib
import json
import re
import struct
import subprocess

import pytest

from benchmarks.rank_profile import download_llama2_adapters as downloader
from benchmarks.rank_profile.check_adapter import check_config


@pytest.fixture
def manifest():
    return json.loads(downloader.MANIFEST.read_text())


@pytest.fixture
def small_file():
    payload = b'checkpoint-payload'
    return payload, dict(remote_filename='checkpoint-106/adapter_model.safetensors',
                         local_filename='adapter_model.safetensors', bytes=len(payload),
                         sha256=hashlib.sha256(payload).hexdigest())


def test_plan_downloads_only_three_adapters_and_metadata(manifest):
    plan = downloader.build_plan(manifest, [128, 64, 16, 128])
    assert [a['rank'] for a in plan] == [16, 64, 128]
    assert plan[2]['repo_id'] == 'EleutherAI/Llama-2-7b-hf-warmup'
    assert plan[2]['files'][-1]['remote_filename'].startswith('checkpoint-106/')
    assert sum(f['bytes'] for a in plan for f in a['files']) == 872536040
    for asset in plan:
        assert {f['local_filename'] for f in asset['files']} == {
            'adapter_model.safetensors', 'adapter_config.json', 'README.md'}
        assert 'CCDS' not in asset['repo_id']
        assert asset['repo_id'] != manifest['base_model']['repo_id']


def test_plan_rejects_mixed_metadata_revision(manifest):
    manifest['adapter_download_metadata'][0]['revision'] = '0' * 40
    with pytest.raises(ValueError, match='does not match'):
        downloader.build_plan(manifest, [16])


@pytest.mark.parametrize('rank', [16, 64, 128])
def test_selected_adapter_manifest_is_pinned_and_structurally_consistent(manifest, rank):
    asset = downloader.build_plan(manifest, [rank])[0]
    assert re.fullmatch('[0-9a-f]{40}', asset['revision'])
    assert all(re.fullmatch('[0-9a-f]{64}', f['sha256']) for f in asset['files'])
    assert re.fullmatch('[0-9a-f]{64}', asset['remote_header_sha256'])
    assert asset['bytes'] == 32 * 4 * 2 * 4096 * rank * 4 + asset['remote_header_bytes'] + 8
    assert asset['tensor_count'] == 256 and asset['dtype'] == 'F32'
    config = dict(r=rank, lora_alpha=asset['lora_alpha'], peft_type='LORA',
                  target_modules=asset['target_modules'],
                  base_model_name_or_path=asset['declared_base_model'])
    assert check_config(config, manifest['base_model']['architecture_from_mirror_config'],
                        manifest['base_model']['repo_id']) == rank


@pytest.mark.parametrize('resume', [False, True])
def test_curl_is_pinned_resumable_and_publishes_after_checksum(tmp_path, monkeypatch, small_file, resume):
    payload, spec = small_file
    partial = tmp_path / (spec['local_filename'] + '.part')
    if resume:
        partial.write_bytes(payload[:4])
    asset = dict(repo_id='test/adapter', revision='a' * 40)

    def fake_curl(command, check):
        assert check
        assert command[command.index('--continue-at') + 1] == '-'
        assert '--fail' in command and '--location' in command
        assert command[-1] == ('https://huggingface.co/test/adapter/resolve/'
                               + 'a' * 40 + '/' + spec['remote_filename'])
        assert command[command.index('--output') + 1] == str(partial)
        if resume:
            assert partial.read_bytes() == payload[:4]
        partial.write_bytes(payload)

    monkeypatch.setattr(downloader.subprocess, 'run', fake_curl)
    downloader.fetch_file(asset, spec, tmp_path)
    assert (tmp_path / spec['local_filename']).read_bytes() == payload
    assert not partial.exists()


def test_valid_existing_or_complete_partial_never_redownloaded(tmp_path, monkeypatch, small_file):
    payload, spec = small_file
    monkeypatch.setattr(downloader.subprocess, 'run', lambda *a, **k: pytest.fail('network'))
    (tmp_path / (spec['local_filename'] + '.part')).write_bytes(payload)
    downloader.fetch_file({}, spec, tmp_path)
    downloader.fetch_file({}, spec, tmp_path)


@pytest.mark.parametrize('location', ['final', 'partial'])
def test_corrupt_files_retained_not_published_or_replaced(tmp_path, monkeypatch, small_file, location):
    payload, spec = small_file
    path = tmp_path / (spec['local_filename'] + ('.part' if location == 'partial' else ''))
    bad = b'X' * len(payload)
    path.write_bytes(bad)
    monkeypatch.setattr(downloader.subprocess, 'run', lambda *a, **k: pytest.fail('network'))
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        downloader.fetch_file({}, spec, tmp_path)
    assert path.read_bytes() == bad
    if location == 'partial':
        assert not (tmp_path / spec['local_filename']).exists()


def test_interrupted_transfer_retains_partial(tmp_path, monkeypatch, small_file):
    payload, spec = small_file
    partial = tmp_path / (spec['local_filename'] + '.part')

    def fail_transfer(*args, **kwargs):
        partial.write_bytes(payload[:4])
        raise subprocess.CalledProcessError(18, 'curl')

    monkeypatch.setattr(downloader.subprocess, 'run', fail_transfer)
    with pytest.raises(subprocess.CalledProcessError):
        downloader.fetch_file(dict(repo_id='test/adapter', revision='a' * 40), spec, tmp_path)
    assert partial.read_bytes() == payload[:4]
    assert not (tmp_path / spec['local_filename']).exists()


@pytest.mark.parametrize('suffix', ['', '.part'])
def test_symlink_download_files_rejected(tmp_path, small_file, suffix):
    payload, spec = small_file
    source = tmp_path / 'unrelated'
    source.write_bytes(payload)
    (tmp_path / (spec['local_filename'] + suffix)).symlink_to(source)
    with pytest.raises(ValueError):
        downloader.fetch_file({}, spec, tmp_path)
    assert source.read_bytes() == payload


def test_verify_only_never_downloads_missing_file(tmp_path, monkeypatch, small_file):
    monkeypatch.setattr(downloader.subprocess, 'run', lambda *a, **k: pytest.fail('network'))
    with pytest.raises(FileNotFoundError):
        downloader.fetch_file({}, small_file[1], tmp_path, verify_only=True)
    assert not list(tmp_path.iterdir())


def test_dry_run_no_network_no_directory(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'not-created'
    monkeypatch.setattr(downloader.subprocess, 'run', lambda *a, **k: pytest.fail('network'))
    assert downloader.main(['--dry-run', '--output-root', str(root)]) == 0
    assert not root.exists()
    output = capsys.readouterr().out
    assert 'EleutherAI/Llama-2-7b-hf-warmup' in output
    assert 'CCDS-Scaling' not in output


def test_research_flag_required_before_any_download_write(tmp_path):
    root = tmp_path / 'not-created'
    with pytest.raises(SystemExit) as error:
        downloader.main(['--output-root', str(root)])
    assert error.value.code == 2
    assert not root.exists()


@pytest.mark.parametrize('damage', [None, 'rank', 'shape', 'dtype'])
def test_structure_check_without_any_local_base_model(tmp_path, manifest, damage):
    asset = downloader.build_plan(manifest, [16])[0]
    config = dict(r=16, lora_alpha=32, peft_type='LORA',
                  target_modules=asset['target_modules'],
                  base_model_name_or_path=asset['declared_base_model'])
    if damage == 'rank':
        config['r'] = 64
    (tmp_path / 'adapter_config.json').write_text(json.dumps(config))
    tensors = {f'base_model.model.model.layers.{layer}.self_attn.{module}.lora_{side}.weight':
               dict(dtype='F32', shape=[16, 4096] if side == 'A' else [4096, 16])
               for layer in range(32) for module in asset['target_modules'] for side in ('A', 'B')}
    if damage == 'shape':
        next(iter(tensors.values()))['shape'] = [64, 4096]
    if damage == 'dtype':
        next(iter(tensors.values()))['dtype'] = 'F16'
    header = json.dumps(tensors).encode()
    asset['remote_header_bytes'] = len(header)
    asset['remote_header_sha256'] = hashlib.sha256(header).hexdigest()
    # Header-only fixture: full payload integrity is tested independently above.
    (tmp_path / 'adapter_model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header)
    if damage:
        with pytest.raises(ValueError):
            downloader.verify_structure(asset, tmp_path, manifest['base_model']['architecture_from_mirror_config'])
    else:
        downloader.verify_structure(asset, tmp_path, manifest['base_model']['architecture_from_mirror_config'])
