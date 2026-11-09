"""Opt-in GPU checks for mixed ranks through both serving kernel paths."""

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU test; no CUDA device visible')


@pytest.mark.parametrize('engine', ['bgmv', 'triton_prefill'])
@pytest.mark.parametrize('side', ['A', 'B'])
@pytest.mark.parametrize('projection', range(4))
def test_rank128_mixed_kernel(engine, side, projection):
    from slora._kernels import dispatch_bgmv
    from slora.models.peft.triton_kernel.lora.lora_prefill import (
        lora_get_qkvo_fwd_expand, lora_get_qkvo_fwd_shrink,
    )

    torch.manual_seed(42)
    ranks = (8, 16, 32, 64, 128)
    hidden, maximum = 4096, max(ranks)
    lengths = [1] * len(ranks) if engine == 'bgmv' else [201 + i for i in range(len(ranks))]
    offsets = [sum(lengths[:i]) for i in range(len(ranks))]
    cells = torch.tensor([rank * 4 for rank in ranks], device='cuda', dtype=torch.long)
    starts = torch.cat((torch.zeros(1, device='cuda', dtype=torch.long), cells.cumsum(0)[:-1]))
    locations = torch.randperm(sum(rank * 4 for rank in ranks), device='cuda')
    weights = torch.randn((len(locations), 32, hidden // 32), device='cuda', dtype=torch.float16) * .02
    bins = torch.repeat_interleave(torch.arange(len(ranks), device='cuda'),
                                   torch.tensor(lengths, device='cuda'))
    scales = torch.tensor([.25, .5, 1., -.25, .125], device='cuda', dtype=torch.float16)
    x = torch.randn((sum(lengths), hidden if side == 'A' else maximum),
                    device='cuda', dtype=torch.float16) * .1
    output = torch.zeros((len(x), maximum if side == 'A' else hidden),
                         device='cuda', dtype=torch.float16)
    expected = torch.zeros_like(output, device='cpu', dtype=torch.float32)
    for index, rank in enumerate(ranks):
        begin = int(starts[index].item()) + projection * rank
        selected = weights[locations[begin:begin + rank]].cpu().float()
        first, last = offsets[index], offsets[index] + lengths[index]
        if side == 'A':
            expected[first:last, :rank] = x[first:last].cpu().float() @ selected.reshape(rank, hidden).T
        else:
            expected[first:last] = (x[first:last, :rank].cpu().float()
                                    @ selected.reshape(hidden, rank)) * float(scales[index].item())
    if engine == 'bgmv':
        dispatch_bgmv(output, x, weights, starts, cells, locations, bins, projection, scales)
    else:
        seq_start = torch.tensor(offsets, device='cuda', dtype=torch.int32)
        seq_len = torch.tensor(lengths, device='cuda', dtype=torch.int32)
        adapter_bins = torch.arange(len(ranks), device='cuda', dtype=torch.long)
        common = (locations, starts, cells, seq_start, seq_len, adapter_bins,
                  hidden, projection, maximum, max(lengths))
        if side == 'A':
            lora_get_qkvo_fwd_shrink(x, weights.view(-1, hidden), output, *common)
        else:
            lora_get_qkvo_fwd_expand(x, weights.view(-1, hidden), output, scales, *common)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu().float(), expected, rtol=.02, atol=.003)
