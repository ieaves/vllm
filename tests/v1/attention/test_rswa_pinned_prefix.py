# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlexAttention R-SWA masking with a pinned prefix shorter than the prompt."""

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

import vllm.v1.attention.backends.flex_attention as flex_backend
from tests.v1.attention.test_attention_backends import (
    create_and_prepopulate_kv_cache,
    run_attention_backend,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheLayout


def _write_kv(self, layer, key, value, kv_cache, slot_mapping):
    """Write new tokens into the (B, H, N, 2*hs) cache in plain PyTorch."""
    block_size = kv_cache.shape[2]
    blocks, offsets = slot_mapping // block_size, slot_mapping % block_size
    kv_cache[blocks, :, offsets, : self.head_size] = key
    kv_cache[blocks, :, offsets, self.head_size :] = value


def _reference(q, k, v, pinned, window, scale):
    """Dense R-SWA attention over one request's full sequence."""
    q_len, kv_len = q.shape[0], k.shape[0]
    q_pos = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_pos = torch.arange(kv_len).unsqueeze(0)
    visible = (kv_pos <= q_pos) & ((kv_pos < pinned) | (q_pos - kv_pos < window))
    repeats = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(repeats, dim=1).float()
    v = v.repeat_interleave(repeats, dim=1).float()
    scores = torch.einsum("qhd,khd->hqk", q.float(), k) * scale
    scores.masked_fill_(~visible, -torch.inf)
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).to(q.dtype)


@pytest.mark.parametrize("direct_build", [True, False])
def test_flex_rswa_mask_uses_pinned_prefix(direct_build, monkeypatch):
    """Tokens past the pinned prefix and outside the window are invisible, and
    blocks wholly between the two are left out of the block mask."""
    # Run flex eagerly with a plain-PyTorch cache write, so the test needs no
    # compiled kernels.
    monkeypatch.setattr(flex_backend.FlexAttentionImpl, "do_kv_cache_update", _write_kv)
    block_masks = []

    def eager_flex_attention(*args, **kwargs):
        block_masks.append(args[4])
        kwargs.pop("kernel_options")
        return flex_attention(*args, **kwargs)

    monkeypatch.setattr(flex_backend, "flex_attention_compiled", eager_flex_attention)
    monkeypatch.setattr(flex_backend, "create_block_mask_compiled", create_block_mask)
    torch.manual_seed(0)
    window, block_size = 32, 16
    # A prefill chunk deep into a session and a decode step; both pin fewer
    # tokens than they have computed.
    batch_spec = BatchSpec(seq_lens=[200, 150], query_lens=[24, 1])
    pinned = [20, 7]
    vllm_config = create_vllm_config(
        block_size=block_size, max_model_len=1024, dtype=torch.float32
    )
    vllm_config.model_config.model_arch_config.rswa_window = window
    device = torch.device("cpu")
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    num_heads = vllm_config.model_config.get_num_attention_heads(
        vllm_config.parallel_config
    )
    num_kv_heads = vllm_config.model_config.get_num_kv_heads(
        vllm_config.parallel_config
    )
    head_size = vllm_config.model_config.get_head_size()
    scale = 1.0 / head_size**0.5

    queries, keys, values, contexts_k, contexts_v, expected = [], [], [], [], [], []
    for seq_len, query_len, pin in zip(
        batch_spec.seq_lens, batch_spec.query_lens, pinned
    ):
        q = torch.randn(query_len, num_heads, head_size)
        k = torch.randn(seq_len, num_kv_heads, head_size)
        v = torch.randn(seq_len, num_kv_heads, head_size)
        expected.append(_reference(q, k, v, pin, window, scale))
        context_len = seq_len - query_len
        queries.append(q)
        keys.append(k[context_len:])
        values.append(v[context_len:])
        contexts_k.append(k[:context_len])
        contexts_v.append(v[:context_len])

    common = create_common_attn_metadata(batch_spec, block_size, device)
    common.rswa_prefix_lens = torch.tensor(pinned, dtype=torch.int32)
    kv_cache = create_and_prepopulate_kv_cache(
        k_contexts=contexts_k,
        v_contexts=contexts_v,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float32,
        device=device,
        num_blocks=1000,
        common_attn_metadata=common,
        layout=KVCacheLayout.LBNHC,
        randomize_blocks=True,
    )
    # Blocks wholly between the pinned prefix and every query's window hold
    # freed KV: poison them so any leak through the mask dominates the output.
    gap_blocks = set()
    for row, (seq_len, query_len, pin) in enumerate(
        zip(batch_spec.seq_lens, batch_spec.query_lens, pinned)
    ):
        first_window_pos = seq_len - query_len - (window - 1)
        for block in range(cdiv(pin, block_size), first_window_pos // block_size):
            gap_blocks.add(int(common.block_table_tensor[row, block]))
    assert gap_blocks
    kv_cache[sorted(gap_blocks)] = 1e4

    output = run_attention_backend(
        AttentionBackendEnum.FLEX_ATTENTION if direct_build else "FLEX_ATTENTION_SLOW",
        kv_cache_spec,
        ["layer"],
        vllm_config,
        device,
        common,
        torch.cat(queries),
        torch.cat(keys),
        torch.cat(values),
        kv_cache,
    )

    torch.testing.assert_close(output, torch.cat(expected), atol=1e-4, rtol=1e-4)
    if direct_build:
        (block_mask,) = block_masks
        num_blocks = block_mask.kv_num_blocks[0, 0]
        read_blocks = {
            int(index)
            for row, count in enumerate(num_blocks)
            for index in block_mask.kv_indices[0, 0, row, :count]
        }
        assert not read_blocks & gap_blocks
