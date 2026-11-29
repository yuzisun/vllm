# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the index layout of pplx-decider isolated mode."""

import torch

from vllm.model_executor.models.pplx_decider_isolated import build_layout


def test_isolated_layout() -> None:
    # An isolated request (context of 5 tokens, blocks of 3 and 2) and a plain
    # request of 4 tokens, then a request with a single block.
    layout = build_layout(
        [(0, 10, [5, 3, 2]), (10, 4, None), (14, 6, [4, 2])],
        num_tokens=20,
        device=torch.device("cpu"),
    )
    assert layout.num_tokens == 20 and layout.has_blocks
    # Context queries attend their whole request.
    assert layout.ctx_idx.tolist() == [0, 1, 2, 3, 4, *range(10, 14), 14, 15, 16, 17]
    assert layout.cu_ctx.tolist() == [0, 5, 9, 13]
    assert layout.cu_req.tolist() == [0, 10, 14, 20]
    assert (layout.max_ctx, layout.max_req) == (5, 10)
    # Block queries attend their context (per request) and their own block.
    assert layout.blk_idx.tolist() == [5, 6, 7, 8, 9, 18, 19]
    assert layout.cu_blk_req.tolist() == [0, 5, 7]
    assert layout.ctxb_idx.tolist() == [0, 1, 2, 3, 4, 14, 15, 16, 17]
    assert layout.cu_ctxb.tolist() == [0, 5, 9]
    assert layout.cu_blk.tolist() == [0, 3, 5, 7]
    # Each block's positions continue from its context.
    delta = [0] * 20
    delta[8:10] = [3, 3]
    assert layout.pos_delta.tolist() == delta
    # Convolution: context + first block, later blocks start from the context's
    # last three tokens; the plain request is one sequence.
    assert layout.conv_qsl.tolist() == [0, 8, 10, 14, 20]
    assert layout.conv_has_init.tolist() == [False, True, False, False]
    assert layout.conv_init_rows.tolist() == [1]
    assert layout.conv_tail_idx.tolist() == [2, 3, 4]
    # Recurrence: every block starts from its own request's context state.
    assert layout.block_unit.tolist() == [0, 0, 2]
    assert layout.cu_ctx_cpu.tolist() == [0, 5, 9, 13]
    assert layout.cu_blk_cpu.tolist() == [0, 3, 5, 7]


def test_layout_without_blocks() -> None:
    layout = build_layout([(0, 7, None)], num_tokens=7, device=torch.device("cpu"))
    assert not layout.has_blocks
    assert layout.ctx_idx.tolist() == list(range(7))
    assert layout.pos_delta.tolist() == [0] * 7
    assert layout.conv_qsl.tolist() == [0, 7]
