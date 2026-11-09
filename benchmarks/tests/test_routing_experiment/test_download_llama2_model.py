"""Offline checks of official-base download plans, authentication and structure."""

import hashlib
import json
import math
import re
import struct

import pytest

from benchmarks.rank_profile import download_llama2_model as downloader
from benchmarks.rank_profile.download_llama2_adapters import fetch_file, validate_file


@pytest.fixture
def assets():
    return json.loads(downloader.MANIFEST.read_text())


@pytest.fixture
def metadata():
    return json.loads(downloader.BASE_METADATA.read_text())


@pytest.fixture
def mirror_metadata():
    return json.loads(downloader.NOUS_METADATA.read_text())


def test_pinned_plan_only_downloads_official_safetensors_and_metadata(assets, metadata):
    base, files = downloader.build_plan(assets, metadata)
    assert base['repo_id'] == 'meta-llama/Llama-2-7b-hf'
    assert len(files) == 12
    assert sum(f['bytes'] for f in files) == 13479281618
    assert all(not f['local_filename'].endswith('.bin') for f in files)
    assert sum(f['local_filename'].endswith('.safetensors') for f in files) == 2
    assert all(not f['local_filename'].endswith('.safetensors') for f in files[:10])
    assert all('sha256' in f for f in files[-2:])
    assert all('sha256' in f or 'git_blob_sha1' in f for f in files)
    assert re.fullmatch('[0-9a-f]{40}', base['revision'])
    for spec in files:
        key = 'sha256' if 'sha256' in spec else 'git_blob_sha1'
        assert re.fullmatch('[0-9a-f]{64}' if key == 'sha256' else '[0-9a-f]{40}', spec[key])
    assert sum(spec['bytes'] for spec in files[-2:]) == base['weight_bytes']


def test_revision_mismatch_rejected(assets, metadata):
    metadata['revision'] = '0' * 40
    with pytest.raises(ValueError, match='does not match'):
        downloader.build_plan(assets, metadata)


def test_git_blob_checksum_uses_git_prefix_not_raw_sha1(tmp_path):
    payload = b'{"test":true}\n'
    path = tmp_path / 'config.json'
    path.write_bytes(payload)
    spec = dict(bytes=len(payload), git_blob_sha1=hashlib.sha1(
        f'blob {len(payload)}\0'.encode() + payload).hexdigest())
    validate_file(path, spec)
    spec['git_blob_sha1'] = hashlib.sha1(payload).hexdigest()
    with pytest.raises(ValueError, match='Git blob checksum mismatch'):
        validate_file(path, spec)


def test_token_passed_only_through_stdin(tmp_path, monkeypatch):
    secret = 'hf_test_secret_not_a_real_token'
    payload = b'config'
    spec = dict(remote_filename='config.json', local_filename='config.json', bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest())

    def fake_curl(command, check, input):
        assert secret not in ' '.join(command)
        assert '--header' in command and '@-' in command
        assert '--location-trusted' not in command
        assert command[1] == '--disable'
        assert input == f'Authorization: Bearer {secret}\n'.encode()
        (tmp_path / 'config.json.part').write_bytes(payload)

    monkeypatch.setattr('benchmarks.rank_profile.download_llama2_adapters.subprocess.run', fake_curl)
    fetch_file(dict(repo_id='meta-llama/Llama-2-7b-hf', revision='a' * 40), spec,
               tmp_path, auth_token=secret)
    assert (tmp_path / 'config.json').read_bytes() == payload


@pytest.mark.parametrize('token', ['', 'hf_bad\r\nInjected:true', 'hf_bad token'])
def test_invalid_token_rejected_before_network(tmp_path, monkeypatch, token):
    monkeypatch.setattr('benchmarks.rank_profile.download_llama2_adapters.subprocess.run',
                        lambda *a, **kw: pytest.fail('network'))
    with pytest.raises(ValueError, match='Token must'):
        fetch_file({}, {}, tmp_path, auth_token=token)
    assert not list(tmp_path.iterdir())


def test_dry_run_does_not_prompt_read_token_or_create_files(tmp_path, monkeypatch):
    target = tmp_path / 'model'
    monkeypatch.setattr(downloader.getpass, 'getpass', lambda *a: pytest.fail('token prompt'))
    original_get = downloader.os.environ.get

    def checked_get(name, *args):
        if name == 'HF_TOKEN':
            pytest.fail('token lookup')
        return original_get(name, *args)

    monkeypatch.setattr(downloader.os.environ, 'get', checked_get)
    assert downloader.main(['--dry-run', '--prompt-token', '--output-dir', str(target)]) == 0
    assert not target.exists()


@pytest.mark.parametrize('arguments', [[], ['--license-confirmed']])
def test_download_requires_license_confirmation_and_private_credentials(tmp_path, monkeypatch, arguments):
    target = tmp_path / 'model'
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.setattr(downloader.shutil, 'which', lambda _: '/usr/bin/curl')
    with pytest.raises(SystemExit) as error:
        downloader.main(arguments + ['--output-dir', str(target)])
    assert error.value.code == 2
    assert not target.exists()


@pytest.mark.parametrize('source', ['official', 'nousresearch'])
def test_offline_verify_neither_uses_token_nor_downloads(tmp_path, monkeypatch, source):
    target = tmp_path / 'missing'
    monkeypatch.setattr(downloader.getpass, 'getpass', lambda *a: pytest.fail('token prompt'))
    monkeypatch.setattr('benchmarks.rank_profile.download_llama2_adapters.subprocess.run',
                        lambda *a, **kw: pytest.fail('network'))
    with pytest.raises(FileNotFoundError):
        downloader.main(['--source', source, '--verify-only', '--output-dir', str(target)])
    assert not target.exists()


def model_fixture(tmp_path, assets, damage=None):
    base = assets['base_model']
    config = dict(base['architecture_from_mirror_config'], intermediate_size=11008)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    shapes = downloader.expected_shapes()
    assert len(shapes) == 323
    headers = [{}, {}]
    mapping, total_size, shard_bytes = {}, 0, [0, 0]
    for number, (name, shape) in enumerate(shapes.items()):
        shard = number % 2
        dtype = 'F32' if name.endswith('.rotary_emb.inv_freq') else 'F16'
        size = math.prod(shape) * (4 if dtype == 'F32' else 2)
        total_size += size
        shard_bytes[shard] += size
        mapping[name] = base['weights'][shard]['filename']
        headers[shard][name] = dict(shape=shape, dtype=dtype)
    if damage == 'dtype':
        shard, name = next((i, n) for i, header in enumerate(headers) for n in header
                           if n.endswith('.rotary_emb.inv_freq'))
        headers[shard][name]['dtype'] = 'F16'
    if damage == 'shape':
        next(iter(headers[0].values()))['shape'] = [1]
    if damage == 'duplicate':
        name = next(iter(headers[0]))
        headers[1][name] = headers[0][name]
    if damage == 'missing':
        del headers[0][next(iter(headers[0]))]
    if damage == 'index':
        name = next(iter(headers[0]))
        mapping[name] = base['weights'][1]['filename']
    for shard, header in enumerate(headers):
        encoded = json.dumps(header).encode()
        # Only headers are materialized; real file SHA-256 is checked separately by fetch_file.
        (tmp_path / base['weights'][shard]['filename']).write_bytes(struct.pack('<Q', len(encoded)) + encoded)
        base['weights'][shard]['bytes'] = len(encoded) + 8 + shard_bytes[shard]
    index = dict(weight_map=mapping, metadata=dict(total_size=total_size + (damage == 'size')))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index))
    return base, index


@pytest.mark.parametrize('damage', [None, 'dtype', 'shape', 'duplicate', 'missing', 'index', 'size'])
def test_base_headers_cover_all_tensors_including_fp32_rotary_buffers(tmp_path, assets, damage):
    base, index = model_fixture(tmp_path, assets, damage)
    if damage:
        with pytest.raises(ValueError):
            downloader.verify_shard_headers(tmp_path, base, index)
    else:
        assert index['metadata']['total_size'] == 13476839424
        downloader.verify_metadata(tmp_path, base)
        downloader.verify_shard_headers(tmp_path, base, index)


@pytest.mark.parametrize('damage', ['config', 'keys', 'shards'])
def test_invalid_metadata_rejected_before_weights_used(tmp_path, assets, damage):
    base, index = model_fixture(tmp_path, assets)
    if damage == 'config':
        path = tmp_path / 'config.json'
        config = json.loads(path.read_text())
        config['rms_norm_eps'] = 1e-6
        path.write_text(json.dumps(config))
    elif damage == 'keys':
        index['weight_map'].pop(next(iter(index['weight_map'])))
    else:
        index['weight_map'][next(iter(index['weight_map']))] = 'pytorch_model.bin'
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index))
    with pytest.raises(ValueError):
        downloader.verify_metadata(tmp_path, base)


def test_metadata_mode_never_requests_large_shards_and_receipt_does_not_claim_completion(tmp_path, assets, monkeypatch):
    model_fixture(tmp_path, assets)
    downloaded = []

    def fake_fetch(base, spec, directory, **kwargs):
        assert not spec['local_filename'].endswith('.safetensors')
        assert kwargs['auth_token'] == 'hf_fake'
        downloaded.append(spec['local_filename'])

    monkeypatch.setenv('HF_TOKEN', 'hf_fake')
    monkeypatch.setattr(downloader, 'fetch_file', fake_fetch)
    assert downloader.main(['--metadata-only', '--license-confirmed', '--output-dir', str(tmp_path)]) == 0
    assert len(downloaded) == 10
    receipt = json.loads((tmp_path / 'metadata_receipt.json').read_text())
    assert not receipt['complete_weights_verified'] and not receipt['gpu_validated']
    assert 'hf_fake' not in (tmp_path / 'metadata_receipt.json').read_text()
    assert not (tmp_path / 'download_receipt.json').exists()


def test_invalid_config_stops_before_any_large_download(tmp_path, assets, monkeypatch):
    model_fixture(tmp_path, assets)
    path = tmp_path / 'config.json'
    config = json.loads(path.read_text())
    config['rms_norm_eps'] = 1e-6
    path.write_text(json.dumps(config))
    downloaded = []

    def fake_fetch(base, spec, directory, **kwargs):
        assert not spec['local_filename'].endswith('.safetensors')
        downloaded.append(spec['local_filename'])

    monkeypatch.setenv('HF_TOKEN', 'hf_fake')
    monkeypatch.setattr(downloader, 'fetch_file', fake_fetch)
    with pytest.raises(ValueError, match='config mismatch'):
        downloader.main(['--license-confirmed', '--output-dir', str(tmp_path)])
    assert len(downloaded) == 10
    assert not (tmp_path / 'download_receipt.json').exists()


def test_mixed_weight_directory_rejected_without_overwrite(tmp_path, monkeypatch):
    old = tmp_path / 'pytorch_model.bin'
    old.write_bytes(b'old model')
    monkeypatch.setenv('HF_TOKEN', 'hf_fake')
    monkeypatch.setattr(downloader, 'fetch_file', lambda *a, **kw: pytest.fail('download'))
    with pytest.raises(ValueError, match='unexpected weights'):
        downloader.main(['--license-confirmed', '--output-dir', str(tmp_path)])
    assert old.read_bytes() == b'old model'


def test_mirror_plan_is_separate_but_keeps_official_weight_hashes(assets, mirror_metadata):
    original = json.dumps(assets, sort_keys=True)
    base, files = downloader.build_plan(assets, mirror_metadata, 'nousresearch')
    assert base['repo_id'] == 'NousResearch/Llama-2-7b-hf'
    assert base['canonical_repo_id'] == 'meta-llama/Llama-2-7b-hf'
    assert base['revision'] == assets['base_model']['metadata_mirror']['revision']
    assert len(files) == 11
    assert sum(f['bytes'] for f in files) == 13479269207
    assert all('sha256' in f for f in files)
    assert not any(f['local_filename'] == 'generation_config.json' for f in files)
    assert [f['sha256'] for f in files[-2:]] == [
        w['publisher_lfs_sha256'] for w in assets['base_model']['weights']]
    assert json.dumps(assets, sort_keys=True) == original


@pytest.mark.parametrize('damage', ['revision', 'weight_hash', 'weight_size'])
def test_mirror_identity_must_match_the_pinned_official_weight_manifest(assets, mirror_metadata, damage):
    if damage == 'revision':
        mirror_metadata['revision'] = '0' * 40
    elif damage == 'weight_hash':
        mirror_metadata['weights'][0]['publisher_lfs_sha256'] = '0' * 64
    else:
        mirror_metadata['weights'][0]['bytes'] += 1
    with pytest.raises(ValueError):
        downloader.build_plan(assets, mirror_metadata, 'nousresearch')


def test_mirror_metadata_download_never_reads_or_sends_a_token(tmp_path, assets, monkeypatch):
    model_fixture(tmp_path, assets)
    requested = []
    original_get = downloader.os.environ.get

    def checked_get(name, *args):
        if name == 'HF_TOKEN':
            pytest.fail('public mirror must not read private token')
        return original_get(name, *args)

    def fake_fetch(base, spec, directory, **kwargs):
        assert base['repo_id'] == 'NousResearch/Llama-2-7b-hf'
        assert kwargs['auth_token'] is None
        assert not spec['local_filename'].endswith('.safetensors')
        requested.append(spec['local_filename'])

    monkeypatch.setattr(downloader.os.environ, 'get', checked_get)
    monkeypatch.setattr(downloader.getpass, 'getpass', lambda *a: pytest.fail('token prompt'))
    monkeypatch.setattr(downloader, 'fetch_file', fake_fetch)
    assert downloader.main(['--source', 'nousresearch', '--metadata-only',
                            '--license-confirmed', '--output-dir', str(tmp_path)]) == 0
    assert len(requested) == 9
    receipt = json.loads((tmp_path / 'metadata_receipt.json').read_text())
    assert receipt['source'] == 'nousresearch'
    assert receipt['repo_id'] == 'NousResearch/Llama-2-7b-hf'
    assert receipt['canonical_repo_id'] == 'meta-llama/Llama-2-7b-hf'
    assert not receipt['weights_sha256_match_official_manifest']
    assert not receipt['complete_weights_verified'] and not receipt['gpu_validated']


def test_mirror_still_requires_user_license_confirmation(tmp_path):
    target = tmp_path / 'not-created'
    with pytest.raises(SystemExit) as error:
        downloader.main(['--source', 'nousresearch', '--output-dir', str(target)])
    assert error.value.code == 2
    assert not target.exists()


def test_mirror_rejects_token_prompt_before_file_writes(tmp_path, monkeypatch):
    target = tmp_path / 'not-created'
    monkeypatch.setattr(downloader.getpass, 'getpass', lambda *a: pytest.fail('token prompt'))
    with pytest.raises(SystemExit) as error:
        downloader.main(['--source', 'nousresearch', '--prompt-token', '--license-confirmed',
                         '--output-dir', str(target)])
    assert error.value.code == 2
    assert not target.exists()


def test_mirror_dry_run_defaults_to_separate_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(downloader, 'DEFAULT_DIR', tmp_path / 'llama2-7b')
    assert downloader.main(['--source', 'nousresearch', '--dry-run']) == 0
    output = capsys.readouterr().out
    assert str(tmp_path / 'llama2-7b-nousresearch') in output
    assert 'NousResearch/Llama-2-7b-hf' in output
    assert not list(tmp_path.iterdir())


def test_mirror_does_not_overwrite_existing_official_config(tmp_path, monkeypatch):
    config = tmp_path / 'config.json'
    old = b'previous official metadata'
    config.write_bytes(old)
    monkeypatch.setattr('benchmarks.rank_profile.download_llama2_adapters.subprocess.run',
                        lambda *a, **kw: pytest.fail('network'))
    with pytest.raises(ValueError, match='Wrong file size'):
        downloader.main(['--source', 'nousresearch', '--license-confirmed',
                         '--output-dir', str(tmp_path)])
    assert config.read_bytes() == old


def test_mirror_rejects_unselected_generation_defaults(tmp_path, monkeypatch):
    config = tmp_path / 'generation_config.json'
    config.write_text('{"pad_token_id":32000}')
    monkeypatch.setattr(downloader, 'fetch_file', lambda *a, **kw: pytest.fail('network'))
    with pytest.raises(ValueError, match='excludes generation_config'):
        downloader.main(['--source', 'nousresearch', '--license-confirmed',
                         '--output-dir', str(tmp_path)])
    assert config.read_text() == '{"pad_token_id":32000}'


def test_mirror_download_failure_never_falls_back_to_official(tmp_path, monkeypatch):
    calls = []

    def fail_fetch(base, spec, directory, **kwargs):
        calls.append(base['repo_id'])
        raise downloader.subprocess.CalledProcessError(22, 'curl')

    monkeypatch.setattr(downloader, 'fetch_file', fail_fetch)
    with pytest.raises(downloader.subprocess.CalledProcessError):
        downloader.main(['--source', 'nousresearch', '--license-confirmed',
                         '--output-dir', str(tmp_path)])
    assert calls == ['NousResearch/Llama-2-7b-hf']
