# Replicated Original S-LoRA Baseline

This baseline starts three independent S-LoRA servers with upstream serving logic and routes
the common real trace with strict client-side round robin. It is reported as
`S-LoRA x3 + client-side RR`, not as native multi-GPU S-LoRA.

## Configuration

- Repository: `/home/hzheng/S-LoRA-baseline`
- Upstream revision: `c1ddf488781ea7f551cd0bb07bfd097124c93411`
- Conda environment on L40: `/home/hzheng/miniconda3/envs/slora-baseline`
- GPUs: `1,2,3`
- HTTP ports: `38200,38201,38202`
- Adapters: 100 logical adapters with the same alternating rank-16/rank-64 map
- `max_total_token_num=15000`
- `batch_max_tokens=3072`
- `max_req_total_len=2048`

Each invocation starts fresh servers and terminates all three process groups.

## L40 Installation

The baseline has a separate repository and interpreter. Do not install RankFlow
into `slora-baseline` or install upstream S-LoRA into the development `slora` env.
For a fresh installation, clone and check out the pinned upstream revision below.
The old migration archive was removed after installation; do not depend on that
temporary path or reuse binaries from the old machine. If the baseline checkout
and environment already exist, run the checker instead of repeating installation.

```bash
git clone https://github.com/S-LoRA/S-LoRA.git /home/hzheng/S-LoRA-baseline
git -C /home/hzheng/S-LoRA-baseline checkout --detach c1ddf488781ea7f551cd0bb07bfd097124c93411
conda create -n slora-baseline --clone slora -y
```

Cloning keeps the working Torch/CUDA/Triton stack and does not duplicate models.
Missing Conda packages may require networking; pass the 7890 proxy only to that
command if necessary. This is not a byte-for-byte recreation of the old machine's
entire environment: versions are recorded by the installation check.

Add an empty `slora/__init__.py` in the new baseline checkout for setuptools package
discovery (the one packaging-only addition). Remove the cloned environment's
RankFlow editable binding and build upstream kernels with no visible GPUs:

```bash
conda activate slora-baseline
cd /home/hzheng/S-LoRA-baseline
touch slora/__init__.py
python -m pip uninstall -y slora
CUDA_VISIBLE_DEVICES='' CUDA_HOME=/usr/local/cuda-11.8 \
TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2 \
python -m pip install --no-deps --no-build-isolation -e .
```

The architecture target is L40 (8.9). Building consumes CPU/RAM, not GPU execution.
No upstream routing, scheduler, cache or kernel source is changed. The existing
external runtime shim only supplies per-replica NCCL ports and total-length limits.

Verify isolated imports and compiled extension loading without GPU initialization:

```bash
cd /home/hzheng/S-LoRA
/home/hzheng/miniconda3/envs/slora/bin/python \
  benchmarks/external_baselines/slora/check_installation.py
```

The checker runs the baseline Python with `-I`, checks the pinned revision and
unmodified tracked files, confirms every imported `slora` module is from the
baseline checkout, and forbids CUDA lazy initialization. It does not load model
weights, launch services or validate GPU inference. That acceptance remains pending.
Override a nonstandard interpreter with `--slora-python` in the replay script, or
set `SLORA_BASELINE_PYTHON`; the checker accepts its own `--python` option.

### Installed on 2026-11-11

- Python 3.9.25, Torch 2.0.1+cu118, CUDA toolkit 11.8, Triton 2.1.0,
  Transformers 4.30.2, tokenizers 0.13.3 and NumPy 1.26.4.
- Upstream extension rebuilt locally; `cuobjdump --list-elf` confirms `sm_89`.
- Isolated import check passed, including the API, scheduler, LLaMA/LLaMA-2 model
  classes and native extension. CUDA remained uninitialized; no model server ran.
- Installation-check and legacy launcher CPU tests: **11 passed**.
- `pip check` has one known metadata conflict: Torch 2.0.1 declares Triton 2.0.0,
  while upstream S-LoRA requires 2.1.0. Both local environments retain the 2.1.0
  S-LoRA stack. Do not silently downgrade it; GPU execution is still unverified
  for this newly installed upstream baseline.
- Receipts, package versions and the dependency warning are saved in
  `/home/hzheng/rankflow-results/environment-validation/slora-baseline-20261111/`.
  The installation uses about 5 GiB of additional home storage, not another model copy.

## New Dataset Boundary

`run_replicated_realtrace.py` below is still the legacy two-rank, `Hello `-prompt
client. It does **not** implement workload-v2 catalog mapping, rank-128 templates,
exact prompt recipes or the new performance metric protocol. Do not point it at
workload-v2 traces or compare such output with the new RankFlow entry point.
Installing the backend is separate from migrating that baseline replay client.

## Run 6 RPS

```bash
cd /home/hzheng/S-LoRA/benchmarks

/home/hzheng/miniconda3/envs/slora/bin/python \
  external_baselines/slora/run_replicated_realtrace.py \
  --trace-file real_workload/outputs/azure_llm_http_top100_6rps_180s_modelctx2048_v1.jsonl \
  --output-dir routing_comparison_results/post_state_fix_v1/08_external_baselines/slora_original_3replica_6rps \
  --run-label run1 \
  --duration 180
```
