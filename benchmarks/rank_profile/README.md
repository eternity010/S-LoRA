# Rank-dependent prefill profiling

This directory contains the scripts used to build Figure 1(a).

The separate [fixed-batch mixed-rank diagnostic](MIXED_PREFILL.md) checks the frozen
rank cost proxy on native LLaMA-2 adapters and the DP Worker's world_size=1 backend.
Use `python -m benchmarks.rank_profile.mixed_prefill --dry-run` for CPU preparation;
the original sequential profiler below is unchanged. The new diagnostic does not
change beta or routing capacity and is excluded from end-to-end performance results.

1. `prepare_rank_adapters.py` slices one rank-64 LoRA checkpoint into
   rank 8, 16, and 32 checkpoints. The rank-64 entry is a symlink to the
   source checkpoint, so all profiled adapters share the same layer layout.
2. `run_prefill_profile.py` starts one S-LoRA worker, warms every adapter,
   and measures time to first token for sequential one-token requests.
3. `../exported_results/plot_figure1a_rank_profile.py` fits the per-token
   prefill slope across prompt lengths and plots normalized rank overhead.

Generated checkpoints and raw results are runtime artifacts and are not
stored in Git.

Native rank-128 checkpoint integration, CPU compatibility checks, and the
GPU validation status are documented in [RANK128_SUPPORT.md](RANK128_SUPPORT.md).
The preparation tool also accepts an unsharded `adapter_model.safetensors` source.
It can slice a native rank-128 source down, but never expands rank-64 to rank-128.

LLaMA-2-7B native rank-16/64/128 candidates and download-size planning are in
[LLAMA2_EXPERIMENT_PLAN.md](LLAMA2_EXPERIMENT_PLAN.md), with pinned metadata in
[llama2_assets.json](llama2_assets.json). The initial candidate metadata is kept
as a snapshot; the plan and local receipts record subsequent download status.
The selected 16/64/128 adapters and NousResearch base model are now downloaded
and locally checksum/shape verified. SentencePiece is installed and local CPU
tokenizer checks pass. Mixed-rank kernel checks now pass on L40 (10 CPU + 16 GPU);
single-card reanalysis and two-worker real-model smoke checks now pass, with
whitespace-output quality warnings retained. Defaults are unchanged.
The follow-up license review prefers the separately pinned EleutherAI warmup
checkpoint for rank 128; the original CCDS candidate remains uncleared.
The plan also records writable data-disk locations outside the home quota.

To download only the three pinned adapters (832.12 MiB, no base model), run:

```bash
python benchmarks/rank_profile/download_llama2_adapters.py --research-only
```

Review the license conditions in the plan first. Files are stored under
`/disk14T_2/hzheng/models/llama2-adapters` by default, with resumable `.part`
files, full SHA-256 checks, and CPU-only configuration/header validation.
Use `--dry-run` for a read-only plan or `--verify-only` to recheck local files.

The official base-model downloader is `download_llama2_model.py` (12.554 GiB,
two Safetensors shards plus tokenizer/config/license files). After obtaining
official repository access and reviewing its terms, use `--license-confirmed
--prompt-token` to enter a read token privately in the terminal. No credentials
are read from disk or stored in receipts. `--metadata-only` checks the small
files first; `--dry-run` and `--verify-only` do not need a token. See the plan
for the per-command proxy and full invocation; base weights are not downloaded
as part of preparing these scripts, and no runtime default is changed.

An explicit `--source nousresearch --license-confirmed` selects the reviewed
public mirror without reading/sending `HF_TOKEN`; no automatic fallback occurs.
Its default output is `llama2-7b-nousresearch` beside the official model directory.
Mirror auxiliary files have their own checksums; optional generation defaults
are excluded because their padding ID is outside the vocabulary. Use the same
`--source nousresearch` when verifying. The current slora environment now has
`sentencepiece==0.2.1`; the existing fast/slow loader passes local CPU
round-trip, BOS, batch and padding checks without changing Torch/Transformers
or protobuf. Literal special-token strings can still tokenize differently
between fast/slow modes. The scoped single-card and two-worker GPU inference
checks are documented in the experiment plan, not a full numerical equivalence proof.

The first LLaMA-2/L40 sequential TP=1 calibration collected 360 timed requests
and yields a candidate beta of 0.00953644 (rank-fit R-squared 0.996872).
Length-pair sensitivity remains substantial; no routing default or old figure was
changed. See [LLAMA2_L40_CALIBRATION.md](LLAMA2_L40_CALIBRATION.md) for raw-data
locations, method, uncertainty and backend scope.
