# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recurrent-state protection for the discarded step after a resumable stop.

Under async scheduling, the step after a resumable request samples a stop token
is already in flight when the scheduler sees the stop. That step feeds the stop
token to the model, and the scheduler's token-count back-off cannot undo what a
recurrent layer folded into its state. Routing the step's recurrent state index
to the null block makes the state kernels skip both the read and the write.
"""

from collections.abc import Sequence

import numpy as np
import torch

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import is_mamba_group, is_mamba_prefix_caching_group
from vllm.v1.kv_cache_interface import KVCacheGroup

MAX_NUM_RESUMABLE_STOP_TOKEN_IDS = 128


def recurrent_state_guard_groups(
    kv_cache_groups: Sequence[KVCacheGroup], has_speculative_config: bool
) -> list[int]:
    """Return the KV cache groups whose state the guard routes to the null block.

    Returns:
        Indices of the Mamba groups without prefix caching; empty when the
        model has none of them or speculative decoding is configured, in which
        case the guard is off.

    """
    if has_speculative_config:
        return []
    groups = [i for i, g in enumerate(kv_cache_groups) if is_mamba_group(g)]
    if any(is_mamba_prefix_caching_group(kv_cache_groups[i]) for i in groups):
        return []
    return groups


def route_stop_fed_state_to_null(
    block_tables: Sequence[torch.Tensor],
    group_ids: Sequence[int],
    idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    prefill_len: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    stop_token_ids: torch.Tensor,
    num_stop_token_ids: torch.Tensor,
    num_stop_token_ids_np: np.ndarray,
) -> None:
    """Route the recurrent state of requests fed a stop token to the null block.

    A request is fed a stop token when this step writes its last sampled token
    at a decode position and that token is in its stop set.

    Args:
        block_tables: Forward-pass block tables, one per KV cache group, with
            the batch's rows first; modified in place.
        group_ids: Groups to route; from ``recurrent_state_guard_groups``.
        idx_mapping: Batch index -> request state index.
        idx_mapping_np: Host copy of ``idx_mapping``.
        seq_lens: Per batch row, the sequence length after this step.
        cu_num_logits: Cumulative logits per batch row, ``num_reqs + 1`` long.
        prefill_len: Per request state index, the tokens passed in as prefill.
        last_sampled_tokens: Per request state index, ``[max_num_reqs, 1]``.
        stop_token_ids: Per request state index, the stop set padded to
            ``MAX_NUM_RESUMABLE_STOP_TOKEN_IDS``.
        num_stop_token_ids: Per request state index, the stop set size; 0 for
            requests that are not resumable.
        num_stop_token_ids_np: Host copy of ``num_stop_token_ids``.

    """
    if not group_ids or not num_stop_token_ids_np[idx_mapping_np].any():
        return
    num_reqs = idx_mapping.shape[0]
    num_logits = cu_num_logits[1 : num_reqs + 1] - cu_num_logits[:num_reqs]
    decoding = seq_lens[:num_reqs] - num_logits >= prefill_len[idx_mapping]
    last_token = last_sampled_tokens[idx_mapping, 0].unsqueeze(1)
    in_set = torch.arange(
        stop_token_ids.shape[1], device=stop_token_ids.device
    ) < num_stop_token_ids[idx_mapping].unsqueeze(1)
    is_stop = ((stop_token_ids[idx_mapping] == last_token) & in_set).any(dim=1)
    stop_fed = (decoding & is_stop).unsqueeze(1)
    for group_id in group_ids:
        block_tables[group_id][:num_reqs].masked_fill_(stop_fed, NULL_BLOCK_ID)
