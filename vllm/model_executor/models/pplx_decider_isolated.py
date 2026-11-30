# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `isolated` layout of pplx-decider checkpoints (prototype).

One sequence per request instead of one per question:

    [context ... <|fim_middle|>] [question 1 ... <|fim_suffix|>] [question 2 ...]

computed as the checkpoint runtime's `Decider(mode="isolated")`:

- full-attention layers: context queries attend every token of the request;
  each question block attends the context and itself;
- Gated DeltaNet layers stay causal over the context, and every question block
  starts from the context's final recurrent state, its convolution taps
  reading the end of the context;
- every question block's positions continue from the context's last position;
- the readout is applied at each block's `<|fim_suffix|>` marker (STEP pooling).

The strategy sends the segment lengths of a request (its context, then each
question block) as `PoolingParams.extra_kwargs["pplx_decider_segments"]`.
`PplxDeciderIsolatedModelState` turns the segments of a step's requests into
an `IsolatedLayout`, which the patched attention and Gated DeltaNet layers read
while it is set. A request without segments runs as one plain noncausal
sequence.
"""

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
    fi_chunk_gated_delta_rule,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
    gdn_prefill_conv,
    gdn_prefill_conv_supported,
)
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)

SEGMENTS_KEY = "pplx_decider_segments"
CONV_STATE_LEN = 3  # width-4 convolution taps


def _cu(lengths: list[int], device: torch.device) -> tuple[torch.Tensor, int]:
    cu = np.zeros(len(lengths) + 1, dtype=np.int32)
    np.cumsum(lengths, out=cu[1:])
    return torch.from_numpy(cu).to(device, non_blocking=True), max(lengths, default=0)


def _ranges(pairs: list[tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in pairs])


def _idx(pairs: list[tuple[int, int]], device: torch.device) -> torch.Tensor:
    return torch.from_numpy(_ranges(pairs)).to(device, non_blocking=True)


@dataclass
class IsolatedLayout:
    """Index tensors of one step's isolated requests, on the device.

    Every request is a context followed by zero or more question blocks; a
    request without segments is a context alone.
    """

    num_tokens: int
    # Full attention. Context queries attend their whole request.
    ctx_idx: torch.Tensor
    cu_ctx: torch.Tensor
    max_ctx: int
    cu_req: torch.Tensor
    max_req: int
    has_blocks: bool
    # Block queries of the requests that have blocks: against their context
    # (one group per request) and against their own block (one per block).
    blk_idx: torch.Tensor
    cu_blk_req: torch.Tensor
    max_blk_req: int
    ctxb_idx: torch.Tensor
    cu_ctxb: torch.Tensor
    max_ctxb: int
    cu_blk: torch.Tensor
    max_blk: int
    # Positions: subtracted from every block token.
    pos_delta: torch.Tensor
    # Gated DeltaNet convolution: contiguous sequences (context + first block,
    # then each later block, whose taps start from the end of its context).
    conv_qsl: torch.Tensor
    conv_has_init: torch.Tensor
    conv_init_rows: torch.Tensor  # sequences with an initial state
    conv_tail_idx: torch.Tensor  # their context's last CONV_STATE_LEN tokens
    num_conv_seqs: int
    # Gated DeltaNet recurrence: contexts from zero, blocks from their context.
    block_unit: torch.Tensor
    cu_ctx_cpu: torch.Tensor
    cu_blk_cpu: torch.Tensor
    fla_ctx: tuple[torch.Tensor, torch.Tensor] | None = None
    fla_blk: tuple[torch.Tensor, torch.Tensor] | None = None


_LAYOUT: IsolatedLayout | None = None


def current_layout() -> IsolatedLayout | None:
    return _LAYOUT


def build_layout(
    requests: list[tuple[int, int, list[int] | None]],
    num_tokens: int,
    device: torch.device,
) -> IsolatedLayout:
    """`requests`: (first token, token count, segments or None) in batch order."""
    ctx, req, blk, ctxb, blk_req_lens, blk_lens = [], [], [], [], [], []
    conv_lens: list[int] = []
    conv_init: list[bool] = []
    tails: list[tuple[int, int]] = []
    block_unit: list[int] = []
    delta = np.zeros(num_tokens, dtype=np.int64)
    for unit, (start, count, segments) in enumerate(requests):
        end = start + count
        req.append((start, end))
        context = count if not segments else segments[0]
        ctx_end = start + context
        ctx.append((start, ctx_end))
        blocks = list(segments[1:]) if segments else []
        if not blocks:
            conv_lens.append(count)
            conv_init.append(False)
            continue
        if context < CONV_STATE_LEN:
            raise ValueError("an isolated request's context is too short")
        blk.append((ctx_end, end))
        ctxb.append((start, ctx_end))
        blk_req_lens.append(end - ctx_end)
        begin = ctx_end
        for j, size in enumerate(blocks):
            blk_lens.append(size)
            block_unit.append(unit)
            delta[begin : begin + size] = begin - ctx_end
            if j == 0:
                conv_lens.append(context + size)
                conv_init.append(False)
            else:
                conv_lens.append(size)
                conv_init.append(True)
                tails.append((ctx_end - CONV_STATE_LEN, ctx_end))
            begin += size
    ctx_lens = [b - a for a, b in ctx]
    req_lens = [b - a for a, b in req]
    cu_ctx, max_ctx = _cu(ctx_lens, device)
    cu_req, max_req = _cu(req_lens, device)
    cu_blk_req, max_blk_req = _cu(blk_req_lens, device)
    cu_ctxb, max_ctxb = _cu([b - a for a, b in ctxb], device)
    cu_blk, max_blk = _cu(blk_lens, device)
    conv_qsl, _ = _cu(conv_lens, device)
    init = np.array(conv_init, dtype=bool)
    cu_ctx_cpu = torch.from_numpy(np.concatenate([[0], np.cumsum(ctx_lens)]))
    cu_blk_cpu = torch.from_numpy(np.concatenate([[0], np.cumsum(blk_lens)]))
    return IsolatedLayout(
        num_tokens=num_tokens,
        ctx_idx=_idx(ctx, device),
        cu_ctx=cu_ctx,
        max_ctx=max_ctx,
        cu_req=cu_req,
        max_req=max_req,
        has_blocks=bool(blk_lens),
        blk_idx=_idx(blk, device),
        cu_blk_req=cu_blk_req,
        max_blk_req=max_blk_req,
        ctxb_idx=_idx(ctxb, device),
        cu_ctxb=cu_ctxb,
        max_ctxb=max_ctxb,
        cu_blk=cu_blk,
        max_blk=max_blk,
        pos_delta=torch.from_numpy(delta).to(device, non_blocking=True),
        conv_qsl=conv_qsl,
        conv_has_init=torch.from_numpy(init).to(device, non_blocking=True),
        conv_init_rows=torch.from_numpy(np.flatnonzero(init)).to(
            device, non_blocking=True
        ),
        conv_tail_idx=_idx(tails, device),
        num_conv_seqs=len(conv_lens),
        block_unit=torch.tensor(block_unit, dtype=torch.long).to(
            device, non_blocking=True
        ),
        cu_ctx_cpu=cu_ctx_cpu,
        cu_blk_cpu=cu_blk_cpu,
    )


# ---------------------------------------------------------------- attention


def _varlen(impl: Any, q, k, v, cu_q, cu_k, max_q, max_k, scale, lse: bool):
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

    return flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        softmax_scale=scale,
        causal=False,
        return_softmax_lse=lse,
        fa_version=impl._pplx_fa_version,
    )


def _isolated_attention(
    original: Any,
    impl: Any,
    layer: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    output: torch.Tensor,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    layout = _LAYOUT
    if layout is None or attn_metadata is None:
        return original(
            layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs
        )
    if attn_metadata.num_actual_tokens != layout.num_tokens:
        raise RuntimeError("stale pplx-decider isolated layout")
    n = layout.num_tokens
    heads, kv_heads, size = impl.num_heads, impl.num_kv_heads, impl.head_size
    q = query[:n].view(n, heads, size)
    k = key[:n].view(n, kv_heads, size)
    v = value[:n].view(n, kv_heads, size)
    out = output[:n].view(n, heads, size)
    scale = impl.scale
    # Context queries attend their whole request.
    ctx_out = _varlen(
        impl,
        q.index_select(0, layout.ctx_idx),
        k,
        v,
        layout.cu_ctx,
        layout.cu_req,
        layout.max_ctx,
        layout.max_req,
        scale,
        lse=False,
    )
    out.index_copy_(0, layout.ctx_idx, ctx_out)
    if layout.has_blocks:
        # Block queries: their context and their own block, merged by LSE.
        q_b = q.index_select(0, layout.blk_idx)
        o_ctx, lse_ctx = _varlen(
            impl,
            q_b,
            k.index_select(0, layout.ctxb_idx),
            v.index_select(0, layout.ctxb_idx),
            layout.cu_blk_req,
            layout.cu_ctxb,
            layout.max_blk_req,
            layout.max_ctxb,
            scale,
            lse=True,
        )
        o_own, lse_own = _varlen(
            impl,
            q_b,
            k.index_select(0, layout.blk_idx),
            v.index_select(0, layout.blk_idx),
            layout.cu_blk,
            layout.cu_blk,
            layout.max_blk,
            layout.max_blk,
            scale,
            lse=True,
        )
        merged = torch.empty_like(o_ctx)
        merge_attn_states(merged, o_ctx, lse_ctx, o_own, lse_own)
        out.index_copy_(0, layout.blk_idx, merged)
    return output


# ---------------------------------------------------------------- Gated DeltaNet


def _recurrence(
    gdn: QwenGatedDeltaNetAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu: torch.Tensor,
    fla_meta: tuple[torch.Tensor, torch.Tensor] | None,
    final: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    q, k, v, g, beta = (x.unsqueeze(0) for x in (q, k, v, g, beta))
    if gdn.gdn_prefill_backend == "flashinfer":
        return fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=final,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=False,
        )
    assert fla_meta is not None
    return fla_chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=final,
        cu_seqlens=cu,
        chunk_indices=fla_meta[0],
        chunk_offsets=fla_meta[1],
        use_qk_l2norm_in_kernel=False,
    )


def _fla_meta(layout: IsolatedLayout, device: torch.device) -> None:
    if layout.fla_ctx is None:
        layout.fla_ctx = tuple(  # type: ignore[assignment]
            f(layout.cu_ctx_cpu, FLA_CHUNK_SIZE).to(device)
            for f in (prepare_chunk_indices, prepare_chunk_offsets)
        )
        layout.fla_blk = tuple(  # type: ignore[assignment]
            f(layout.cu_blk_cpu, FLA_CHUNK_SIZE).to(device)
            for f in (prepare_chunk_indices, prepare_chunk_offsets)
        )


def _isolated_gdn_core(
    original: Any,
    gdn: QwenGatedDeltaNetAttention,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
) -> None:
    layout = _LAYOUT
    metadata = get_forward_context().attn_metadata
    if (
        layout is None
        or not isinstance(metadata, dict)
        or metadata.get(gdn.prefix) is None
    ):
        return original(mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out)
    if metadata[gdn.prefix].num_actual_tokens != layout.num_tokens:
        raise RuntimeError("stale pplx-decider isolated layout")
    n = layout.num_tokens
    x, b, a = mixed_qkv[:n], b[:n], a[:n]
    weight = gdn.conv1d.weight.view(gdn.conv1d.weight.size(0), -1)
    dim = x.size(1)
    # Scratch conv states in the cache's layout: zero, or the context's last
    # inputs for blocks after the first.
    if is_conv_state_dim_first():
        conv_states = x.new_zeros(layout.num_conv_seqs, dim, CONV_STATE_LEN)
        tail = x.index_select(0, layout.conv_tail_idx).view(-1, CONV_STATE_LEN, dim)
        conv_states[layout.conv_init_rows] = tail.transpose(1, 2)
    else:
        rows = x.new_zeros(layout.num_conv_seqs, CONV_STATE_LEN, dim)
        rows[layout.conv_init_rows] = x.index_select(0, layout.conv_tail_idx).view(
            -1, CONV_STATE_LEN, dim
        )
        conv_states = rows.transpose(-1, -2)
    if not (
        gdn.conv1d.bias is None
        and gdn.activation in ("silu", "swish")
        and gdn_prefill_conv_supported(
            x, weight, conv_states, gdn.head_k_dim, gdn.head_v_dim
        )
    ):
        raise NotImplementedError(
            "isolated pplx-decider needs the fused GDN prefill convolution"
        )
    flashinfer = gdn.gdn_prefill_backend == "flashinfer"
    q, k, v, g, beta = gdn_prefill_conv(
        x,
        weight,
        conv_states,
        query_start_loc=layout.conv_qsl,
        cache_indices=torch.arange(
            layout.num_conv_seqs, dtype=torch.int32, device=x.device
        ),
        has_initial_state=layout.conv_has_init,
        a=a,
        b=b,
        A_log=gdn.A_log,
        dt_bias=gdn.dt_bias,
        num_k_heads=gdn.num_k_heads // gdn.tp_size,
        head_dim=gdn.head_k_dim,
        output_g_exp=flashinfer,
        beta_scale=gdn.beta_scale,
        null_block_id=None,
    )
    if not flashinfer:
        _fla_meta(layout, x.device)
    ssm = gdn.kv_cache[1]
    num_ctx = layout.cu_ctx_cpu.numel() - 1
    zeros = torch.zeros((num_ctx, *ssm.shape[1:]), dtype=torch.float32, device=x.device)
    ci = layout.ctx_idx
    o_ctx, final = _recurrence(
        gdn,
        q.index_select(0, ci),
        k.index_select(0, ci),
        v.index_select(0, ci),
        g.index_select(0, ci),
        beta.index_select(0, ci),
        zeros,
        layout.cu_ctx,
        layout.fla_ctx,
        final=True,
    )
    core_attn_out.index_copy_(0, ci, o_ctx.squeeze(0).to(core_attn_out.dtype))
    if layout.has_blocks:
        bi = layout.blk_idx
        assert final is not None
        o_blk, _ = _recurrence(
            gdn,
            q.index_select(0, bi),
            k.index_select(0, bi),
            v.index_select(0, bi),
            g.index_select(0, bi),
            beta.index_select(0, bi),
            final.index_select(0, layout.block_unit).contiguous(),
            layout.cu_blk,
            layout.fla_blk,
            final=False,
        )
        core_attn_out.index_copy_(0, bi, o_blk.squeeze(0).to(core_attn_out.dtype))


def patch_layers(model: nn.Module) -> None:
    """Route the model's full-attention and Gated DeltaNet layers through the
    isolated computation while a layout is set."""
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

    attentions = gdns = 0
    for module in model.modules():
        if isinstance(module, Attention) and not getattr(module, "_pplx_iso", False):
            impl = module.impl
            impl._pplx_fa_version = getattr(
                impl, "vllm_flash_attn_version", None
            ) or get_flash_attn_version(head_size=impl.head_size)
            impl.forward = functools.partial(_isolated_attention, impl.forward, impl)
            module._pplx_iso = True
            attentions += 1
        elif isinstance(module, QwenGatedDeltaNetAttention) and not getattr(
            module, "_pplx_iso", False
        ):
            module._forward_core = functools.partial(
                _isolated_gdn_core, module._forward_core, module
            )
            module._pplx_iso = True
            gdns += 1
    logger.info(
        "pplx-decider isolated mode: %d attention and %d Gated DeltaNet layers",
        attentions,
        gdns,
    )


# ---------------------------------------------------------------- model state


class PplxDeciderIsolatedModelState(EncoderOnlyModelState):
    """Builds each step's `IsolatedLayout` from its requests' segments."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        patch_layers(model)
        self.segments: dict[str, list[int]] = {}

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.pooling_params
        extra = params.extra_kwargs if params is not None else None
        segments = (extra or {}).get(SEGMENTS_KEY)
        if segments is None:
            return
        ids = new_req_data.prompt_token_ids
        segments = [int(s) for s in segments]
        if ids is None or sum(segments) != len(ids) or min(segments) < 1:
            raise ValueError(
                f"request {new_req_data.req_id}: segments {segments} do not "
                f"cover its {None if ids is None else len(ids)} prompt tokens"
            )
        # With one question the isolated computation is the plain noncausal
        # one, so the request keeps the standard kernels.
        if len(segments) > 2:
            self.segments[new_req_data.req_id] = segments

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.segments.pop(req_id, None)

    def _layout(self, input_batch: InputBatch) -> IsolatedLayout | None:
        if not self.segments:
            return None
        requests = []
        found = False
        for i, req_id in enumerate(input_batch.req_ids):
            start = int(input_batch.query_start_loc_np[i])
            count = int(input_batch.num_scheduled_tokens[i])
            segments = self.segments.get(req_id)
            if segments is not None:
                if int(input_batch.num_computed_tokens_np[i]) != 0 or count != sum(
                    segments
                ):
                    raise RuntimeError(
                        f"isolated request {req_id} must run its whole prompt "
                        "in one step"
                    )
                found = True
            requests.append((start, count, segments))
        if not found:
            return None
        return build_layout(requests, input_batch.num_tokens, self.device)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        global _LAYOUT
        _LAYOUT = None
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            *args,
            **kwargs,
        )
        layout = self._layout(input_batch)
        if layout is not None and cudagraph_mode == CUDAGraphMode.FULL:
            raise RuntimeError("isolated pplx-decider steps cannot run FULL graphs")
        _LAYOUT = layout
        return attn_metadata

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        layout = _LAYOUT
        if layout is not None:
            # Every block's positions continue from the context's last one.
            positions = model_inputs.get("positions")
            if positions is None:
                positions = input_batch.positions
            positions[..., : layout.num_tokens] -= layout.pos_delta.to(positions.dtype)
        return model_inputs
