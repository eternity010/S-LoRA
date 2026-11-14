"""Initialization-only reuse of immutable CPU weights, never GPU residency."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import torch


HOME_FIELDS = tuple(f'{projection}_lora_{side}_home'
                    for projection in ('q', 'k', 'v', 'o') for side in ('A', 'B')) + ('w_combined_home',)
GPU_FIELDS = tuple(name.removesuffix('_home') for name in HOME_FIELDS)
LAYOUT = 'qkvo-fp16-swap-v1'


@dataclass(frozen=True)
class PreparedWeights:
    layers: tuple
    fingerprint: str
    versions: tuple


class CPUAdapterCache:
    def __init__(self):
        self.entries = {}
        self.file_hashes = {}
        self.disabled = False
        self.hits = self.misses = self.fallbacks = self.legacy_loads = 0
        self.hash_s = self.prepare_s = self.bind_s = 0.0
        self.errors = []

    @staticmethod
    def _signature(paths):
        return tuple((str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                     for path in paths for stat in (path.stat(),))

    def _identity(self, adapter, directory):
        directory = Path(directory).resolve(strict=True)
        weights = sorted(directory.glob('*.safetensors'))
        if len(weights) != 1:
            raise ValueError('CPU cache supports one local Safetensors file per adapter')
        config = directory / 'adapter_config.json'
        if json.loads(config.read_text()) != adapter.lora_config:
            raise ValueError('Adapter configuration changed during initialization')
        if (type(adapter.r) is not int or adapter.r <= 0
                or set(adapter.lora_config.get('target_modules', [])) != {'q_proj', 'k_proj', 'v_proj', 'o_proj'}):
            raise ValueError('CPU cache requires explicit Q/K/V/O targets and positive rank')
        net = adapter.network_config
        if net.get('num_key_value_heads', net['num_attention_heads']) != net['num_attention_heads']:
            raise ValueError('CPU cache GQA layout is not validated')
        paths = (config, weights[0])
        signature = self._signature(paths)
        started = time.perf_counter()
        if signature not in self.file_hashes:
            hashes = []
            for path in paths:
                digest = hashlib.sha256()
                with path.open('rb') as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                        digest.update(chunk)
                hashes.append(digest.hexdigest())
            if self._signature(paths) != signature:
                raise ValueError('Weight files changed while hashing')
            self.file_hashes[signature] = tuple(hashes)
        self.hash_s += time.perf_counter() - started
        key = json.dumps(dict(directory=str(directory), hashes=self.file_hashes[signature],
                              config=adapter.lora_config, network=net, layout=LAYOUT), sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest(), paths, signature

    @staticmethod
    def _validate(adapter, prepared):
        net, rank = adapter.network_config, adapter.r
        count, hidden, heads = net['num_hidden_layers'], net['hidden_size'], net['num_attention_heads']
        if len(prepared.layers) != count or len(adapter.layers) != count:
            raise ValueError('Cached layer count differs')
        if prepared.versions != tuple(tuple(tensor._version for tensor in values) for values in prepared.layers):
            raise ValueError('Cached CPU weights were modified in-place')
        for values in prepared.layers:
            if len(values) != len(HOME_FIELDS):
                raise ValueError('Cached weight fields differ')
            for tensor in values:
                if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu'
                        or tensor.dtype != torch.float16 or not tensor.is_contiguous()
                        or not tensor.is_pinned() or tensor.requires_grad):
                    raise ValueError('Cached weights must be contiguous, pinned, non-gradient CPU FP16 tensors')
            if any(tuple(tensor.shape) != ((hidden, rank) if i % 2 == 0 else (rank, hidden))
                   for i, tensor in enumerate(values[:8])):
                raise ValueError('Cached projection shape differs')
            if tuple(values[-1].shape) != (2, 4 * rank, heads, hidden // heads):
                raise ValueError('Cached packed weight shape differs')

    @staticmethod
    def _clear_target(adapter):
        for layer in adapter.layers:
            for name in HOME_FIELDS:
                if hasattr(layer, name):
                    delattr(layer, name)
            for name in GPU_FIELDS:
                setattr(layer, name, None)

    def _disable(self, error):
        self.disabled = True
        self.fallbacks += 1
        self.entries.clear()
        self.file_hashes.clear()
        message = f'{type(error).__name__}: {error}'[:300]
        self.errors.append(message)
        print(f'[CPUAdapterCache] Disabled; using original loader for remaining adapters: {message}', flush=True)

    def load_into(self, adapter, directory, original_load):
        if self.disabled:
            self.legacy_loads += 1
            original_load()
            return
        try:
            key, paths, signature = self._identity(adapter, directory)
        except Exception as error:
            self._disable(error)
            self.legacy_loads += 1
            original_load()
            return
        if key in self.entries:
            started = time.perf_counter()
            try:
                prepared = self.entries[key]
                if prepared.fingerprint != key:
                    raise ValueError('Cached source identity differs')
                self._validate(adapter, prepared)
                # Only CPU tensors are shared. Layer objects and all GPU handles remain alias-local.
                for layer, values in zip(adapter.layers, prepared.layers):
                    if any(getattr(layer, name, None) is not None for name in GPU_FIELDS):
                        raise ValueError('Cannot bind CPU weights to a GPU-resident layer')
                    for name, tensor in zip(HOME_FIELDS, values):
                        setattr(layer, name, tensor)
                    for name in GPU_FIELDS:
                        setattr(layer, name, None)
                if self._signature(paths) != signature:
                    raise ValueError('Weight files changed while binding')
            except Exception as error:
                self._clear_target(adapter)
                self._disable(error)
                self.legacy_loads += 1
                original_load()
            else:
                self.hits += 1
            finally:
                self.bind_s += time.perf_counter() - started
            return

        self.misses += 1
        self.legacy_loads += 1
        started = time.perf_counter()
        # Original loader errors are not cache errors and must propagate without retries.
        original_load()
        self.prepare_s += time.perf_counter() - started
        try:
            layers = tuple(tuple(getattr(layer, name) for name in HOME_FIELDS) for layer in adapter.layers)
            prepared = PreparedWeights(layers, key, tuple(tuple(tensor._version for tensor in values)
                                                        for values in layers))
            self._validate(adapter, prepared)
            if self._signature(paths) != signature:
                raise ValueError('Weight files changed during preparation')
            self.entries[key] = prepared
        except Exception as error:
            # This adapter already completed the original loader; do not reload or mutate it.
            self._disable(error)

    def report(self):
        return dict(requested=True, supported=True, layout=LAYOUT, disabled_after_error=self.disabled,
                    hits=self.hits, misses=self.misses, fallbacks=self.fallbacks,
                    legacy_loads=self.legacy_loads, unique_templates=len(self.entries),
                    hash_s=self.hash_s, prepare_s=self.prepare_s, bind_s=self.bind_s,
                    template_fingerprints=sorted(self.entries), errors=list(self.errors))
