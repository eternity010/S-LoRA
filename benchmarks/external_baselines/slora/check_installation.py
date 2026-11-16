#!/usr/bin/env python3
"""Check original S-LoRA installation in an isolated, GPU-disabled interpreter."""

import argparse
import json
import os
from pathlib import Path
import subprocess


UPSTREAM_COMMIT = 'c1ddf488781ea7f551cd0bb07bfd097124c93411'
DEFAULT_REPO = Path.home() / 'S-LoRA-baseline'
DEFAULT_PYTHON = Path.home() / 'miniconda3/envs/slora-baseline/bin/python'
PROBE = r'''
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import torch

repo = Path(sys.argv[1]).resolve()
assert not torch.cuda.is_initialized(), 'Unexpected CUDA initialization'
def forbidden(*args, **kwargs):
    raise AssertionError('CPU installation check must not initialize CUDA')
torch.cuda._lazy_init = forbidden
paths = {}
for name in ('slora', 'slora._kernels', 'slora.server.api_server',
             'slora.server.router.manager', 'slora.server.router.model_infer.model_rpc',
             'slora.models.llama.model', 'slora.models.llama2.model',
             'slora.models.peft.lora_adapter'):
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(repo), f'{name} imported outside baseline: {path}'
    paths[name] = str(path)
assert not any(name.endswith('.dp_manager') for name in sys.modules), 'RankFlow DP module leaked'
packages = {name: metadata.version(name) for name in (
    'slora', 'torch', 'triton', 'transformers', 'tokenizers', 'numpy',
    'safetensors', 'sentencepiece', 'rpyc', 'fastapi', 'pydantic', 'uvicorn')}
for name, expected in dict(torch='2.0.1+cu118', triton='2.1.0', transformers='4.30.2',
                           tokenizers='0.13.3', numpy='1.26.4').items():
    assert packages[name] == expected, f'{name} differs from validated runtime'
distribution = metadata.distribution('slora')
editable = json.loads(distribution.read_text('direct_url.json') or '{}')
assert editable.get('dir_info', {}).get('editable') is True, 'Expected editable baseline install'
assert editable.get('url') == repo.as_uri(), 'Editable install points to another repository'
assert not torch.cuda.is_initialized(), 'CUDA initialized during imports'
print(json.dumps(dict(status='cpu_installation_passed', python=sys.executable,
    prefix=sys.prefix, packages=packages, cuda_runtime=torch.version.cuda,
    cuda_initialized=False, gpu_inference_tested=False, module_paths=paths,
    editable=editable), sort_keys=True))
'''


def check_installation(python, repo):
    repo = Path(repo).resolve()
    head = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True, check=True).stdout.strip()
    if head != UPSTREAM_COMMIT:
        raise ValueError('Unexpected upstream S-LoRA revision: ' + head)
    subprocess.run(['git', '-C', str(repo), 'diff', '--quiet', 'HEAD', '--'], check=True)
    marker = repo / 'slora/__init__.py'
    if not marker.is_file() or marker.read_bytes() != b'':
        raise ValueError('Expected empty packaging-only slora/__init__.py')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for key in ('SLORA_PERFORMANCE_RUN_ID', 'SLORA_ROUTING_DEBUG_FILE', 'SLORA_VALIDATION_DIR',
                'SLORA_CACHE_VALIDATION', 'SLORA_BASELINE_NCCL_PORT', 'SLORA_BASELINE_MAX_REQ_TOTAL_LEN'):
        environment.pop(key, None)
    result = subprocess.run([str(python), '-I', '-c', PROBE, str(repo)], cwd=repo.parent,
                            env=environment, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError('Isolated baseline import check failed:\n' + result.stderr + result.stdout)
    report = json.loads(result.stdout.strip().splitlines()[-1])
    report.update(upstream_commit=head, repository=str(repo),
                  tracked_source_modified=False, packaging_only_empty_init=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', type=Path, default=DEFAULT_PYTHON)
    parser.add_argument('--repo', type=Path, default=DEFAULT_REPO)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    report = check_installation(args.python, args.repo)
    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
