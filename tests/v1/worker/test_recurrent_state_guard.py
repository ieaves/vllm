# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.recurrent_state_guard import (
    MAX_NUM_RESUMABLE_STOP_TOKEN_IDS,
    route_stop_fed_state_to_null,
)

MAX_NUM_REQS = 8


def route(
    last_sampled: list[int],
    stop_sets: list[list[int]],
    seq_lens: list[int],
    prefill_lens: list[int],
    num_logits: list[int],
    idx_mapping: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the guard on a two-group batch: attention group 0, Mamba group 1."""
    num_reqs = len(idx_mapping)
    stop_token_ids = torch.zeros(
        MAX_NUM_REQS, MAX_NUM_RESUMABLE_STOP_TOKEN_IDS, dtype=torch.int32
    )
    num_stop_token_ids = torch.zeros(MAX_NUM_REQS, dtype=torch.int32)
    for i, ids in enumerate(stop_sets):
        stop_token_ids[i, : len(ids)] = torch.tensor(ids)
        num_stop_token_ids[i] = len(ids)
    last_sampled_tokens = torch.tensor(last_sampled, dtype=torch.int64).unsqueeze(1)
    prefill_len = torch.tensor(prefill_lens, dtype=torch.int32)
    attention = torch.arange(1, 1 + 4 * num_reqs, dtype=torch.int32).view(-1, 4)
    mamba = torch.arange(10, 10 + num_reqs, dtype=torch.int32).unsqueeze(1)
    block_tables = (attention.clone(), mamba.clone())
    mapping = torch.tensor(idx_mapping, dtype=torch.int64)
    cu_num_logits = torch.tensor(np.concatenate([[0], np.cumsum(num_logits)]))
    route_stop_fed_state_to_null(
        block_tables,
        [1],
        mapping,
        mapping.numpy(),
        torch.tensor(seq_lens, dtype=torch.int32),
        cu_num_logits,
        prefill_len,
        last_sampled_tokens,
        stop_token_ids,
        num_stop_token_ids,
        num_stop_token_ids.numpy(),
    )
    assert torch.equal(block_tables[0], attention)
    return block_tables[1][:, 0], mamba[:, 0]


def test_only_decodes_fed_a_stop_token_are_routed():
    # Batch rows map to request states 3, 0, 1, 2.
    #   state 3: decode fed stop token 7 -> routed
    #   state 0: decode fed 5, not in its stop set {7, 9}
    #   state 1: final prefill chunk; last sampled 7 is stale -> kept
    #   state 2: decode fed 9 with an empty stop set (not resumable) -> kept
    last_sampled = [5, 7, 9, 7, 0, 0, 0, 0]
    stop_sets = [[7, 9], [7], [], [9, 7]]
    routed, original = route(
        last_sampled,
        stop_sets,
        seq_lens=[21, 11, 30, 41],
        prefill_lens=[10, 30, 20, 20, 0, 0, 0, 0],
        num_logits=[1, 1, 1, 1],
        idx_mapping=[3, 0, 1, 2],
    )
    expected = original.clone()
    expected[0] = NULL_BLOCK_ID
    assert torch.equal(routed, expected)


def test_first_decode_after_prefill_is_routed():
    routed, _ = route(
        last_sampled=[7],
        stop_sets=[[7]],
        seq_lens=[11],
        prefill_lens=[10],
        num_logits=[1],
        idx_mapping=[0],
    )
    assert routed.tolist() == [NULL_BLOCK_ID]


def test_batch_without_resumable_requests_is_untouched():
    routed, original = route(
        last_sampled=[7, 7],
        stop_sets=[[], []],
        seq_lens=[21, 22],
        prefill_lens=[10, 10],
        num_logits=[1, 1],
        idx_mapping=[0, 1],
    )
    assert torch.equal(routed, original)
