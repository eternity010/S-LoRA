import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.external_baselines.slora import check_installation as installation


@pytest.fixture
def baseline(tmp_path):
    repo = tmp_path / 'baseline'
    (repo / 'slora').mkdir(parents=True)
    (repo / 'slora/__init__.py').touch()
    return repo


def test_check_uses_isolated_interpreter_and_disables_gpu(baseline, monkeypatch):
    query = Mock(side_effect=[SimpleNamespace(stdout=installation.UPSTREAM_COMMIT), None,
        SimpleNamespace(returncode=0, stdout=json.dumps(dict(status='cpu_installation_passed')), stderr='')])
    monkeypatch.setattr(installation.subprocess, 'run', query)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    monkeypatch.setenv('SLORA_PERFORMANCE_RUN_ID', 'another-run')
    monkeypatch.setenv('SLORA_BASELINE_NCCL_PORT', '39200')
    report = installation.check_installation('/baseline-env/bin/python', baseline)
    args, kwargs = query.call_args_list[-1]
    assert args[0][:3] == ['/baseline-env/bin/python', '-I', '-c']
    assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == ''
    assert 'SLORA_PERFORMANCE_RUN_ID' not in kwargs['env']
    assert 'SLORA_BASELINE_NCCL_PORT' not in kwargs['env']
    assert report['upstream_commit'] == installation.UPSTREAM_COMMIT
    assert report['tracked_source_modified'] is False
    assert installation.os.environ['CUDA_VISIBLE_DEVICES'] == '0,1'


def test_wrong_revision_is_rejected_before_import(baseline, monkeypatch):
    query = Mock(return_value=SimpleNamespace(stdout='different-commit'))
    monkeypatch.setattr(installation.subprocess, 'run', query)
    with pytest.raises(ValueError, match='revision'):
        installation.check_installation('python', baseline)
    assert query.call_count == 1


def test_modified_tracked_source_is_rejected(baseline, monkeypatch):
    query = Mock(side_effect=[SimpleNamespace(stdout=installation.UPSTREAM_COMMIT),
                             subprocess.CalledProcessError(1, ['git', 'diff'])])
    monkeypatch.setattr(installation.subprocess, 'run', query)
    with pytest.raises(subprocess.CalledProcessError):
        installation.check_installation('python', baseline)
    assert query.call_count == 2


def test_nonempty_packaging_marker_is_rejected(baseline, monkeypatch):
    (baseline / 'slora/__init__.py').write_text('raise RuntimeError()')
    query = Mock(side_effect=[SimpleNamespace(stdout=installation.UPSTREAM_COMMIT), None])
    monkeypatch.setattr(installation.subprocess, 'run', query)
    with pytest.raises(ValueError, match='empty packaging-only'):
        installation.check_installation('python', baseline)


def test_failed_import_preserves_child_error(baseline, monkeypatch):
    query = Mock(side_effect=[SimpleNamespace(stdout=installation.UPSTREAM_COMMIT), None,
                             SimpleNamespace(returncode=1, stdout='', stderr='Wrong module path')])
    monkeypatch.setattr(installation.subprocess, 'run', query)
    with pytest.raises(RuntimeError, match='Wrong module path'):
        installation.check_installation('python', baseline)


def test_cli_can_save_cpu_receipt(tmp_path, monkeypatch, capsys):
    receipt = dict(status='cpu_installation_passed', gpu_inference_tested=False)
    monkeypatch.setattr(installation, 'check_installation', lambda *args: receipt)
    output = tmp_path / 'nested/report.json'
    assert installation.main(['--output', str(output)]) == 0
    assert json.loads(output.read_text()) == receipt
    assert json.loads(capsys.readouterr().out) == receipt
