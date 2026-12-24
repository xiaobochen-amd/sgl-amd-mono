# SPDX-License-Identifier: Apache-2.0
"""The reference oracle of the Qwen3.8-Flash-Next gfx1250 monokernel.

Every function here computes one piece of the model exactly as OUR SGLang
(branch ``mi455_qwen38``) computes it on gfx1250 with the ``agentic`` serving
configuration, on explicit tensors: the weights as SGLang holds them after load,
the pools as SGLang allocates them, the step's batch tensors. Each calls the very
op SGLang calls (SGLang's Triton / JIT kernels, aiter's FlyDSL GEMMs and fused
MoE), with the arguments SGLang passes. ``verify_forward``, ``draft_forward``
chain them over the whole model and return a trace of every intermediate.

That the chain IS SGLang's forward is not argued but tested
(``test_reference_proof.py``): the same step is run by SGLang and by this chain
from the same pool state, under ``optape.Tape``; both must run the same leaf ops
on bit-identical tensors, and leave bit-identical pools.

Notation: ``n`` rows = R requests x L tokens (row t = request t // L, token
t % L), ``h`` the 4 residual streams [n, 10240] (branch-major), ``hn`` their
per-branch Gemma RMS norm, ``x`` a block input [n, 2560], ``y`` a block output.

The pools are a ``dict`` of tensors (``fixtures.Pools``), written in place as
SGLang's forward writes them:

    req_to_token  int32 [req slots, stride]       mamba_map   int32 [req slots]
    L<i>.conv     bf16 [slots, 10240, 3]          L<i>.ssm    bf16 [slots, 48, 128, 128]
    L<i>.iconv    bf16 [rows, 4, 10240, 3] (a strided view of [rows, 10240, 6])
    L<i>.issm     bf16 [rows, 4, 48, 128, 128]
    L<i>.k / .v   bf16 [kv slots, 2, 256]         L<i>.ring   bf16 [req slots * 8, 1, 128]
                  (float8_e4m3fn under --kv-cache-dtype fp8_e4m3)
    L<i>.comp     bf16 [kv slots / 4, 1, 128]     rope_pos    int64 [req slots * 8, 3]
    short_conv    bf16 [slots, 10240, 9]          short_conv_ist bf16 [rows, 4, 10240, 9]
    ngram_ctx     int64 [slots, 2]                ngram_ictx  int64 [rows, 4, 2]

and for the MTP draft (its own KV pool): ``D.k``, ``D.v``, ``D.ring``, ``D.comp``,
``D.rope_pos``, ``D.mtp_indices`` int32 [1, req slots + 1, 2055], ``D.mtp_len``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- process
# What SGLang's scheduler process has set by the time it runs a forward, and the
# ops here read: the launcher's environment, the gfx1250 choice of aiter's fused
# MoE (``handle_amd_specifics``) and SGLang's small-batch MoE sort
# (``AiterRunnerCore``).
PROCESS_ENV = {
    "SGLANG_USE_AITER": "1",
    "AITER_GDR_FLYDSL": "1",
    "AITER_FORCE_A8W4": "1",
}
_SET_UP = False


def setup() -> None:
    """Make this process compute as SGLang's scheduler process does. Call it
    before the first op (``conftest.py`` does, before SGLang is imported); a
    process that runs SGLang's scheduler itself needs none of it.
    ``test_reference_fixture.py`` is the check that it is enough: it recomputes
    SGLang's recorded forwards bit for bit in a process set up by this alone."""
    global _SET_UP
    if _SET_UP:
        return
    import os

    for k, v in PROCESS_ENV.items():
        os.environ.setdefault(k, v)
    from sglang.kernels.ops.moe.moe_sorting_small import (
        apply_aiter_small_moe_sort_patch,
    )

    apply_aiter_small_moe_sort_patch()
    _SET_UP = True


# ---------------------------------------------------------------- geometry
HIDDEN, HC, HC_DIM, HC_LOWRANK, EPS = 2560, 4, 10240, 320, 1e-6
GDN_HK, GDN_HV, GDN_D = 16, 48, 128
GDN_KEY, GDN_VAL = GDN_HK * GDN_D, GDN_HV * GDN_D  # 2048, 6144
GDN_CONV = 2 * GDN_KEY + GDN_VAL  # 10240
GDN_QKVZ = 2 * GDN_KEY + 2 * GDN_VAL  # 16384
GDN_PACKED = 16512  # qkvz 16384 + b 48 + a 48, padded to a multiple of 64
N_EXPERTS, TOPK, MOE_INTER, MOE_INTER_PAD = 512, 10, 640, 768
ATT_HEADS, ATT_KV_HEADS, ATT_D = 24, 2, 256
IDX_HEADS, IDX_D, IDX_Q_PAD = 4, 128, 8
RING, RATIO, BLOCK_TOPK, TOKEN_TOPK = 8, 4, 512, 2048
COMP_PAGE = 16  # compressed slots a 64-token KV page
ROTARY_DIM, MROPE_SECTION = 64, (11, 11, 10)
NGRAM_HEADS, NGRAM_DIM, PLE_DILATION, PLE_STATE = 16, 160, 3, 9
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn


@dataclass
class Batch:
    """A step's batch tensors, as SGLang's ``ForwardBatch`` holds them.

    ``mode``: ``verify`` (TARGET_VERIFY, R x 4 rows), ``draft_extend``
    (DRAFT_EXTEND_V2, R x 4 rows) or ``draft_decode`` (DECODE, R x 1 rows).
    ``positions`` [n]: each row's sequence position (its KV position);
    ``rope_positions`` [3, n]: the RoPE coordinates SGLang's forward applies (the
    target's MRoPE positions; the draft's positions on all 3 axes).
    ``scratch_rows`` int32: the verify scratch row of each request (request r
    owns row r; SGLang passes its whole table to the recurrence)."""

    mode: str
    R: int
    L: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    rope_positions: torch.Tensor
    seq_lens: torch.Tensor
    out_cache_loc: torch.Tensor
    req_pool_indices: torch.Tensor
    scratch_rows: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None  # draft: [n, 10240]
    num_accept_tokens: Optional[torch.Tensor] = None  # draft extend: int32 [R]
    eos_token_id: int = 248044

    @property
    def n(self) -> int:
        return self.R * self.L

    def row_requests(self) -> torch.Tensor:
        """Request slot of every row, int64 [n]."""
        return self.req_pool_indices.repeat_interleave(self.L)


# ---------------------------------------------------------------- HC sites
def hc_norm(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Per-branch Gemma RMS norm of the streams: ``h * rsqrt(mean_2560(h^2) +
    eps) * (1 + w)`` -> bf16 [n, 10240] (``GroupedGemmaRMSNorm.forward``)."""
    from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
        grouped_gemma_rmsnorm,
    )

    return grouped_gemma_rmsnorm(h, w, HIDDEN, EPS)


def hc_mix(hn: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """The gated mix of the normed streams -> x bf16 [n, 2560]:
    ``d = bf16(silu((hn @ w_down.T) / 4))``, ``g = sigmoid(d @ w_up.T)``,
    ``x = mean_b(g_b * hn_b)`` (``GatedResidual.mix`` -> ``hc_mix_twopass``)."""
    from sglang.kernels.ops.gemm.hc_mix_twopass import (
        hc_mix_twopass,
        hc_mix_twopass_supported,
    )

    assert hc_mix_twopass_supported(hn, w_down, w_up, HC, HIDDEN), hn.shape
    return hc_mix_twopass(hn, w_down, w_up, HC, HIDDEN)[0].to(BF16)


def hc_combine(y, h, hn, w_inj) -> torch.Tensor:
    """The gated write-back -> h' bf16 [n, 10240]: ``h'_b = h_b + 2 sigmoid((hn .
    w_inj[b]) / 4) * y`` (``GatedResidual.combine`` -> ``hc_combine_split``, the
    path of <= 32 rows; the site's own pre-block ``hn``)."""
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split

    assert y.shape[0] <= 32
    return hc_combine_split(y, h, hn, w_inj, HC, HIDDEN)


def hc_site_mix(W: dict, prefix: str, h: torch.Tensor) -> dict:
    """An HC read: {hn, x}."""
    hn = hc_norm(h, W[prefix + "hc_norm.weight"])
    x = hc_mix(
        hn,
        W[prefix + "input_mix_weight_down.weight"],
        W[prefix + "input_mix_weight_up.weight"],
    )
    return {"hn": hn, "x": x}


# ---------------------------------------------------------------- linears
def fp8_quant_rows(x: torch.Tensor):
    """SGLang's per-token dynamic FP8 quantization of a bf16 activation [n, K]:
    ``scale = max(amax_K |x|, 1e-10) / 448``, codes ``RNE(clamp(x / scale))`` ->
    (float8_e4m3fn [n, K], float32 [n, 1])."""
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    return per_token_group_quant_fp8(x, x.shape[-1])


def fp8_codes_ref(x: torch.Tensor):
    """``fp8_quant_rows`` in torch, in the layout of the launches' code hand-offs
    (``layout.og_codes``): bf16 [S, K] -> (int32 [S, K / 4]: four E4M3 codes a word, the
    first in the low byte; the rows' fp32 scales [S])."""
    v = x.float()
    amax = v.abs().amax(-1).clamp_min(1e-10)
    # by a tensor: torch on a GPU multiplies by the reciprocal of a Python scalar, which is
    # one ulp off for some rows; SGLang and the launches divide
    scale = amax / torch.full_like(amax, 448.0)
    codes = (v * (1.0 / scale)[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.contiguous().view(torch.int32), scale


def fp8_gemm(xq, x_scale, wq_t: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """aiter's W8A8 GEMM of quantized rows on an SGLang FP8 linear (the bit-exact
    reference of the FP8 WMMA GEMMs): ``wq_t`` is the param as SGLang holds it,
    the [K, N] transposed view of the (16, 16)-shuffled [N, K] weight."""
    from aiter import gemm_a8w8_bpreshuffle

    return gemm_a8w8_bpreshuffle(
        XQ=xq, WQ=wq_t.T, x_scale=x_scale, w_scale=w_scale, dtype=BF16
    )


def fp8_linear(x: torch.Tensor, wq_t: torch.Tensor, w_scale: torch.Tensor):
    """A Quark W8A8 linear as SGLang runs it on gfx1250 (``apply_fp8_linear``):
    per-row quantization of ``x``, then ``gemm_a8w8_bpreshuffle`` -> bf16
    [n, N] = ``bf16((acc * w_scale[N]) * x_scale[n])``."""
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    return apply_fp8_linear(x, wq_t, w_scale, use_per_token_if_dynamic=True)


_unquant = None


def bf16_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """An unquantized bf16 linear through SGLang's own dispatch
    (``UnquantizedLinearMethod.apply``: aiter's tuned GEMM, FlyDSL or hipBLASLt
    by shape)."""
    global _unquant
    if _unquant is None:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        _unquant = UnquantizedLinearMethod()
    return _unquant.apply(SimpleNamespace(weight=w), x)


# ---------------------------------------------------------------- GDN
def gdn_split(p: torch.Tensor):
    """The packed projection [n, 16512] -> (mixed_qkv [n, 10240] = [q 16x128 | k
    16x128 | v 48x128], z [n, 48, 128], b [n, 48], a [n, 48])
    (``fused_qkvzba_split_reshape_cat_contiguous``)."""
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )

    return fused_qkvzba_split_reshape_cat_contiguous(
        p[:, :GDN_QKVZ],
        p[:, GDN_QKVZ : GDN_QKVZ + 2 * GDN_HV],
        GDN_HK,
        GDN_HV,
        GDN_D,
        GDN_D,
    )


def gdn_conv(mixed_qkv, conv_w, pools: dict, i: int, slots, rows, R: int):
    """The verify causal conv (kernel 4, SiLU) of each request's L tokens behind
    its committed window -> bf16 [n, 10240]. Reads ``L<i>.conv[slot]``, writes
    every token's window to ``L<i>.iconv[row, j]``; the committed state is left
    alone (``causal_conv1d_update``)."""
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    n = mixed_qkv.shape[0]
    x = mixed_qkv.view(R, n // R, -1).transpose(1, 2)
    out = causal_conv1d_update(
        x,
        pools[f"L{i}.conv"],
        conv_w.view(GDN_CONV, -1),
        None,
        "silu",
        conv_state_indices=slots[:R],
        intermediate_conv_window=pools[f"L{i}.iconv"],
        intermediate_state_indices=rows[:R],
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
    )
    return out.transpose(1, 2).reshape(n, -1)


def gdn_recurrence(conv, a, b, A_log, dt_bias, pools: dict, i: int, slots, rows, L):
    """The gated delta rule over each request's L tokens (FP32 carry from the bf16
    committed state, l2-normed q / k) -> o bf16 [1, n, 48, 128]. Reads
    ``L<i>.ssm[slot]``, writes the state after every token to ``L<i>.issm[row,
    j]`` (bf16) (``fused_sigmoid_gating_delta_rule_update``,
    ``disable_state_update``)."""
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    n = conv.shape[0]
    R = n // L
    q, k, v = torch.split(conv, [GDN_KEY, GDN_KEY, GDN_VAL], dim=-1)
    cu = torch.arange(0, n + 1, L, dtype=torch.int32, device=conv.device)
    return fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.view(1, n, GDN_HK, GDN_D),
        k=k.view(1, n, GDN_HK, GDN_D),
        v=v.view(1, n, GDN_HV, GDN_D),
        a=a,
        b=b,
        initial_state_source=pools[f"L{i}.ssm"],
        initial_state_indices=slots[:R],
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=False,
        disable_state_update=True,
        intermediate_states_buffer=pools[f"L{i}.issm"],
        intermediate_state_indices=rows,
        cache_steps=L,
        retrieve_parent_token=None,
    )


def gdn_gated_norm(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``u = o * rsqrt(mean_128(o^2) + eps) * w * sigmoid(z)`` per (row, v-head)
    -> bf16 [n, 6144] (FLA ``_layer_norm_fwd``, norm before the sigmoid gate)."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated

    n = z.shape[0]
    u = rms_norm_gated(
        x=o.reshape(-1, GDN_D),
        weight=w,
        bias=None,
        z=z.reshape(-1, GDN_D),
        eps=EPS,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="sigmoid",
    )
    return u.reshape(n, GDN_VAL)


def mamba_slots(pools: dict, batch: Batch) -> torch.Tensor:
    """Each request's GDN / PLE state slot, int32 [R]."""
    return pools["mamba_map"][batch.req_pool_indices.long()].to(torch.int32)


def gdn_attention(W: dict, i: int, x: torch.Tensor, pools: dict, batch: Batch) -> dict:
    """A GDN layer's attention block on the mix output ``x`` -> the trace
    {p, mixed_qkv, z, b, a, conv, o, u, y}."""
    p_ = f"model.layers.{i}.linear_attn."
    t = {}
    t["p"] = fp8_linear(x, W[p_ + "_fused_in_proj_weight"].t(), W[p_ + "_fused_in_proj_scale"])  # fmt: skip
    t["mixed_qkv"], t["z"], t["b"], t["a"] = gdn_split(t["p"])
    slots = mamba_slots(pools, batch)
    rows = batch.scratch_rows
    t["conv"] = gdn_conv(t["mixed_qkv"], W[p_ + "conv1d.weight"], pools, i, slots, rows, batch.R)  # fmt: skip
    t["o"] = gdn_recurrence(
        t["conv"], t["a"], t["b"], W[p_ + "A_log"], W[p_ + "dt_bias"], pools, i,
        slots, rows, batch.L,
    )  # fmt: skip
    t["u"] = gdn_gated_norm(t["o"], t["z"], W[p_ + "norm.weight"])
    t["y"] = fp8_linear(t["u"], W[p_ + "out_proj.weight"], W[p_ + "out_proj.weight_scale"])  # fmt: skip
    return t


# ---------------------------------------------------------------- MoE
def moe_router(x: torch.Tensor, w_gate: torch.Tensor) -> torch.Tensor:
    """Router logits, rounded to bf16 as SGLang's router GEMM leaves them:
    bf16 [n, 512]."""
    return bf16_linear(x, w_gate)


def moe_topk(x: torch.Tensor, logits: torch.Tensor):
    """softmax over the 512 bf16 logits, the 10 largest, renormalized to sum 1
    -> (ids int32 [n, 10], weights float32 [n, 10]) (aiter ``topk_softmax``
    through SGLang's ``fused_topk``)."""
    from sglang.srt.layers.moe.topk import fused_topk

    w, ids = fused_topk(x, logits, TOPK, True)
    return ids, w


def moe_append_shared(x, ids, w, w_shared_gate: torch.Tensor):
    """Append the shared expert as route 11: id 512, weight ``sigmoid(x .
    w_shared_gate)`` (the GEMV is fused in the append kernel) -> (int32 [n, 11],
    float32 [n, 11])."""
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        fused_append_shared_experts_with_weights,
    )

    return fused_append_shared_experts_with_weights(
        ids,
        w,
        None,
        1,
        N=N_EXPERTS,
        fuse_gate=True,
        hidden_states=x,
        gate_weight=w_shared_gate,
        scale=1.0,
    )


def moe_experts(x, ids, w, W: dict, prefix: str) -> torch.Tensor:
    """The 11 routed experts and their weighted sum, as SGLang runs them: aiter's
    fused MoE on the gfx1250 A8W4 layouts (MXFP8 activations x MXFP4 weights,
    ``silu(g) * u`` requantized to MXFP8 for the down GEMM, each route's output
    rounded to bf16, then the weighted sum) -> y bf16 [n, 2560]."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    w13 = W[prefix + "w13_weight"].view(torch.float4_e2m1fn_x2)
    w2 = W[prefix + "w2_weight"].view(torch.float4_e2m1fn_x2)
    w13.is_shuffled = w2.is_shuffled = True
    return fused_moe(
        hidden_states=x,
        w1=w13,
        w2=w2,
        topk_weight=w,
        topk_ids=ids,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
        w1_scale=W[prefix + "w13_weight_scale"],
        w2_scale=W[prefix + "w2_weight_scale"],
        a1_scale=None,
        a2_scale=None,
        bias1=None,
        bias2=None,
        expert_mask=None,
        doweight_stage1=False,
        hidden_pad=0,
        intermediate_pad=MOE_INTER_PAD - MOE_INTER,
        gate_mode="interleave",
        moe_sorting_dispatch_policy=_moe_sorting_policy(),
    )


def _moe_sorting_policy() -> int:
    from sglang.srt.layers.moe.moe_runner import aiter as runner

    return runner._MOE_SORTING_DISPATCH_POLICY


def moe_block(W: dict, prefix: str, x: torch.Tensor) -> dict:
    """The MoE block on the mix output -> {logits, topk_ids, topk_w, ids, w, y}."""
    t = {}
    t["logits"] = moe_router(x, W[prefix + "gate.weight"])
    t["topk_ids"], t["topk_w"] = moe_topk(x, t["logits"])
    t["ids"], t["w"] = moe_append_shared(
        x, t["topk_ids"], t["topk_w"], W[prefix + "shared_expert_gate.weight"]
    )
    t["y"] = moe_experts(x, t["ids"], t["w"], W, prefix + "experts.")
    return t


# ---------------------------------------------------------------- layers
def ffn_half(W: dict, prefix: str, h: torch.Tensor) -> dict:
    """A layer's MoE half on the streams after the attention combine:
    {m: {hn, x, y, h}, moe: {...}}."""
    m = hc_site_mix(W, prefix + "mlp_hyper_connection.", h)
    moe = moe_block(W, prefix + "mlp.", m["x"])
    m["y"] = moe["y"]
    m["h"] = hc_combine(
        moe["y"],
        h,
        m["hn"],
        W[prefix + "mlp_hyper_connection.block_inject_weight.weight"],  # fmt: skip
    )
    return {"m": m, "moe": moe}


def gdn_layer(W: dict, i: int, h: torch.Tensor, pools: dict, batch: Batch) -> dict:
    """A GDN decoder layer on the streams ``h`` -> its trace; ``["h"]`` is the
    streams after it. (Layer 1's PLE runs before this, in ``verify_forward``.)"""
    prefix = f"model.layers.{i}."
    t = {"kind": "gdn", "h_in": h}
    a = hc_site_mix(W, prefix + "attn_hyper_connection.", h)
    t["gdn"] = gdn_attention(W, i, a["x"], pools, batch)
    a["y"] = t["gdn"]["y"]
    a["h"] = hc_combine(
        a["y"],
        h,
        a["hn"],
        W[prefix + "attn_hyper_connection.block_inject_weight.weight"],  # fmt: skip
    )
    t["a"] = a
    t.update(ffn_half(W, prefix, a["h"]))
    t["h"] = t["m"]["h"]
    return t


# ---------------------------------------------------------------- QSA
def rope_axis_map(device) -> torch.Tensor:
    """The MRoPE position axis of each of the 32 rotated pairs (interleaved
    sections [11, 11, 10]): int32 [32] (``QSAIndexer._rope_axis_map``)."""
    pair = torch.arange(ROTARY_DIM // 2, dtype=torch.int32)
    axis = torch.zeros(ROTARY_DIM // 2, dtype=torch.int32)
    axis[((pair % 3) == 1) & (pair < MROPE_SECTION[1] * 3)] = 1
    axis[((pair % 3) == 2) & (pair < MROPE_SECTION[2] * 3)] = 2
    return axis.to(device)


def qsa_qk_norm_gate(qkv: torch.Tensor, q_norm_w, k_norm_w):
    """Split the fused projection [n, 13312] = [24 x (q 256 | gate 256) | k 2 x 256
    | v 2 x 256] and Gemma-norm q and k per 256-dim head -> (q [n, 6144], k [n,
    512], gate [n, 6144], v [n, 512] a view) (``forward_prepare_fused_gate``)."""
    from sglang.srt.layers.qk_norm import fused_qk_gemma_rmsnorm_with_gate

    q_size, kv_size = ATT_HEADS * ATT_D, ATT_KV_HEADS * ATT_D
    q_gate, k, v = qkv.split([q_size * 2, kv_size, kv_size], dim=-1)
    n = qkv.shape[0]
    q, k, gate = fused_qk_gemma_rmsnorm_with_gate(
        q_gate, k, q_norm_w, k_norm_w, EPS, ATT_D, ATT_HEADS
    )
    return q.view(n, -1), k.view(n, -1), gate.view(n, -1), v


def qsa_rope(q: torch.Tensor, k: torch.Tensor, cos_sin: torch.Tensor, rope_positions):
    """Partial NeoX RoPE (64 of 256 dims, interleaved MRoPE axes) of q and k, in
    place (``MRotaryEmbedding.forward_cuda`` -> ``triton_mrope_fused``)."""
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused

    pos = rope_positions
    if pos.ndim == 1:
        pos = pos.unsqueeze(0).expand(3, -1)
    triton_mrope_fused(
        q, k, cos_sin, pos, list(MROPE_SECTION), ATT_D, ROTARY_DIM, True, False,
        True, None,
    )  # fmt: skip
    return q, k


def ring_slots(batch: Batch) -> torch.Tensor:
    """Each row's pending index-key ring slot ``request * 8 + position % 8``,
    int64 [n] (``build_pending_ring_slots``)."""
    return batch.row_requests().long() * RING + batch.positions.long() % RING


def compress_plan(req_to_token: torch.Tensor, batch: Batch):
    """The groups of 4 index keys this step completes, as SGLang's write plan
    lists them: (ring slots of the members [n, 4] int64 oldest first, compressed
    slot [n] int32). A row at position p completes the group {p-3..p} when (p +
    1) % 4 == 0; the plan has n entries, the completed groups first, and each
    unused entry writes the reserved compressed slot 0 (from request row 0's ring
    slots 0..3) (``_qsa_build_write_plan``, ``build_group_ring_slots``)."""
    rows = batch.row_requests().long()
    lengths = batch.positions.long() + 1
    end_blocks = lengths // RATIO
    start_blocks = end_blocks - (lengths % RATIO == 0).long()
    counts = (end_blocks - start_blocks).clamp_min(0)
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    n = lengths.numel()
    entries = torch.arange(n, dtype=torch.long, device=lengths.device)
    owner = torch.searchsorted(ends, entries, right=True)
    valid = entries < ends[-1]
    owner = torch.where(valid, owner.clamp_max(n - 1), 0)
    blocks = torch.where(valid, start_blocks[owner] + entries - starts[owner], 0)
    table = req_to_token[rows]
    write_locs = torch.where(
        valid, table[owner, blocks * RATIO].long() // RATIO, torch.zeros_like(blocks)
    ).to(torch.int32)
    group_end = blocks * RATIO + (RATIO - 1)
    offsets = torch.arange(RATIO - 1, -1, -1, device=lengths.device, dtype=torch.long)
    positions = (group_end[:, None] - offsets[None, :]).clamp_min(0)
    group_locs = rows[owner][:, None] * RING + positions % RING
    return group_locs, write_locs


def qsa_index_prep(qk_idx, W: dict, prefix: str, pools: dict, P: str, batch: Batch):
    """The indexer's state writes and its queries. ``qk_idx`` [n, 640] = [4 x 128
    index q | 128 raw index key]:

    * index q: Gemma norm per head, RoPE -> bf16 [n, 8, 128] (heads 4..7 zero);
    * the raw key goes to the pending ring slot of its position, with its RoPE
      coordinates (``qsa_index_q_norm_rope_store``);
    * every group of 4 keys the step completes: mean of the 4 raw ring keys ->
      Gemma norm -> RoPE at the group's first member's coordinates -> the
      compressed-key slot (``qsa_index_k_compress_store``).
    """
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    ring, comp = pools[P + "ring"], pools[P + "comp"]
    rope_pos = pools["rope_pos" if P.startswith("L") else P + "rope_pos"]
    cos_sin = W[prefix + "rotary_emb.cos_sin_cache"]
    axis_map = rope_axis_map(qk_idx.device)
    slots = ring_slots(batch)
    iq = qsa_index_q_norm_rope_store(
        qk_idx,
        batch.rope_positions.long(),
        cos_sin,
        axis_map,
        W[prefix + "indexer.q_layernorm.weight"],
        slots,
        ring.view(ring.shape[0], -1),
        rope_pos,
        IDX_HEADS,
        ROTARY_DIM,
        EPS,
        True,
        q_heads_padded=IDX_Q_PAD,
        out_dtype=BF16,
    )
    group_locs, write_locs = compress_plan(pools["req_to_token"], batch)
    qsa_index_k_compress_store(
        ring.reshape(ring.shape[0], -1).contiguous().to(BF16),
        group_locs.to(torch.int32),
        rope_pos,
        cos_sin,
        axis_map,
        W[prefix + "indexer.k_layernorm.weight"],
        write_locs.to(torch.int32),
        comp.view(comp.shape[0], -1),
        RATIO,
        ROTARY_DIM,
        EPS,
        True,
    )
    return {"iq": iq, "ring_slots": slots, "group_locs": group_locs, "write_locs": write_locs}  # fmt: skip


def qsa_select(iq, pools: dict, P: str, batch: Batch) -> dict:
    """Score every compressed block of a row's context and keep the 512 best.

    Row at position p (sequence length p + 1) sees blocks ``m < floor((p + 1) /
    4)``; ``score[m] = sum_h relu(iq_h . K_c[m]) / sqrt(128)`` in fp32; rows
    with <= 512 blocks take all of them, in order, without scoring
    (``qsa_mqa_decode``: logits float32 [n, pages * 16]; ``qsa_decode_topk``:
    int32 [n, 512], -1 padded, ties to the smaller block)."""
    from sglang.srt.layers.attention.qsa.kernel import qsa_decode_topk
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

    comp = pools[P + "comp"]
    lengths = (batch.positions + 1).to(torch.int32)
    full_page = COMP_PAGE * RATIO
    max_len = int(lengths.max())
    table = pools["req_to_token"][batch.row_requests().long(), :max_len].to(torch.int32)
    page_table = (table[:, ::full_page].long() // full_page).clamp_min(0).to(torch.int32)  # fmt: skip
    comp_lens = torch.div(lengths, RATIO, rounding_mode="floor")
    cache = comp.reshape(-1, COMP_PAGE, 1, IDX_D)
    max_model_len = page_table.shape[1] * COMP_PAGE
    logits = qsa_mqa_decode(
        iq,
        cache,
        page_table,
        comp_lens,
        max_model_len,
        min_scored_len=BLOCK_TOPK,
        rows_per_request=1,
        num_query_heads=IDX_HEADS,
    )
    blocks = qsa_decode_topk(logits, comp_lens, BLOCK_TOPK)
    return {"ilog": logits, "blocks": blocks, "page_table": page_table, "comp_lens": comp_lens}  # fmt: skip


def qsa_expand(blocks: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Selected blocks -> the tokens a row attends: the 4 tokens of each block
    (below its sequence length), then the uncompressed tail ``4 floor((p + 1) /
    4) .. p`` -> int32 [n, 2051], valid entries first, -1 padded
    (``expand_qsa_block_indices``)."""
    from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

    return expand_qsa_block_indices(
        blocks,
        batch.positions.to(torch.int32),
        (batch.positions + 1).to(torch.int32),
        compress_ratio=RATIO,
        token_topk=TOKEN_TOPK,
    )


def qsa_store_kv(k: torch.Tensor, v: torch.Tensor, pools: dict, P: str, batch: Batch):
    """Write the rows' K / V to the KV cache at ``out_cache_loc`` (slot 0, the
    reserved padding slot, is skipped) (``store_cache``; an FP8 cache:
    ``MHATokenToKVPool.set_kv_buffer``'s ``_fp8_store_kv``, cast and write in one)."""
    from sglang.kernels.ops.kvcache.kvcache import store_cache

    kc, vc = pools[P + "k"], pools[P + "v"]
    if kc.dtype == FP8:
        from sglang.srt.mem_cache.memory_pool import _fp8_store_kv

        k, v = (x.view(-1, ATT_KV_HEADS, ATT_D) for x in (k, v))
        _fp8_store_kv(k, v, kc, vc, batch.out_cache_loc)
        return
    store_cache(
        k,
        v,
        kc.view(kc.shape[0], -1),
        vc.view(vc.shape[0], -1),
        batch.out_cache_loc,
        row_bytes=kc[0].numel() * 2,
        v_row_bytes=vc[0].numel() * 2,
        num_split=0,
        size_limit=kc.shape[0],
        reserved_skip_index=0,
    )


def kv_rows(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Rows ``slots`` of a K or V cache as the attention reads them: bf16 (an FP8
    cache's values are exact in bf16)."""
    if cache.dtype != FP8:
        return cache[slots]
    return cache.view(torch.uint8)[slots].view(FP8).to(BF16)


def qsa_attention(q, tokens: torch.Tensor, pools: dict, P: str, batch: Batch):
    """Sparse GQA over the selected tokens (this step's earlier rows included:
    their K / V are stored first): per q head (KV head = head // 12)
    ``softmax(q . K / 16) V`` in fp32 -> bf16 [n, 6144]
    (``sparse_gqa_decode_splitk_triton``)."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_decode_splitk_triton,
    )

    n = q.shape[0]
    out = sparse_gqa_decode_splitk_triton(
        q.reshape(n, ATT_HEADS, ATT_D).contiguous(),
        pools[P + "k"],
        pools[P + "v"],
        pools["req_to_token"],
        batch.row_requests(),
        tokens.to(torch.int32).contiguous(),
        (batch.positions + 1).to(torch.int32),
        ATT_D**-0.5,
    )
    return out.reshape(n, -1)


def qsa_gate(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn * sigmoid(gate)`` -> bf16 [n, 6144] (``fused_sigmoid_mul``); ``attn``
    is overwritten."""
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

    return fused_sigmoid_mul(attn, gate, inplace=True)


def mtp_capture(tokens, pools: dict, batch: Batch) -> None:
    """Draft extend: keep each request's last accepted row's selection (and its
    sequence length) for the draft decode steps
    (``capture_mtp_sparse_indices``)."""
    L = batch.L
    ends = torch.arange(1, batch.R + 1, device=tokens.device) * L - 1
    anchor = ends - (L - batch.num_accept_tokens.long())
    anchor = anchor.clamp(0, tokens.shape[0] - 1)
    idx, cap = pools["D.mtp_indices"], pools["D.mtp_len"]
    rows = batch.req_pool_indices.long()
    # a pad request (request slot 0) writes the trash row, the last one
    rows = torch.where(rows > 0, rows, idx.shape[1] - 1)
    idx[0, :, : tokens.shape[1]].index_copy_(0, rows, tokens[anchor].to(idx.dtype))
    cap[0].index_copy_(0, rows, (batch.positions[anchor] + 1).to(torch.int32))


def mtp_lookup(pools: dict, batch: Batch) -> torch.Tensor:
    """Draft decode: the captured selection plus the positions drafted since
    (``captured_len .. position``), packed behind its valid entries -> int32 [R,
    2055] (``QSAMTPSharedSparseIndices.lookup``; the pool is not written)."""
    idx, cap = pools["D.mtp_indices"], pools["D.mtp_len"]
    rows = batch.req_pool_indices.long()
    tail_width = idx.shape[2] - (TOKEN_TOPK + RATIO - 1)
    offs = torch.arange(tail_width, device=idx.device)
    out = idx[0, rows]
    frozen = out.shape[1] - tail_width
    base = cap[0, rows].to(torch.int64)
    tail = base.unsqueeze(1) + offs.unsqueeze(0)
    valid = tail <= batch.positions.to(torch.int64).unsqueeze(1)
    count = (out[:, :frozen] >= 0).sum(dim=1, keepdim=True)
    out[:, frozen:] = -1
    out.scatter_(1, count + offs.unsqueeze(0), torch.where(valid, tail, -1).to(out.dtype))  # fmt: skip
    return out


def qsa_attention_block(
    W: dict, prefix: str, x: torch.Tensor, pools: dict, P: str, batch: Batch
) -> dict:
    """A QSA layer's attention block on the mix output ``x`` -> the trace {qkv, q,
    k, v, gate, qk_idx, iq, ring_slots, group_locs, write_locs, ilog, blocks,
    tokens, attn, og, y}. ``P``: the pool prefix (``L<i>.`` or ``D.``)."""
    t = {}
    t["qkv"] = fp8_linear(x, W[prefix + "qkv_proj.weight"], W[prefix + "qkv_proj.weight_scale"])  # fmt: skip
    q, k, gate, v = qsa_qk_norm_gate(
        t["qkv"], W[prefix + "q_norm.weight"], W[prefix + "k_norm.weight"]
    )
    t["q_normed"], t["k_normed"] = q.clone(), k.clone()
    q, k = qsa_rope(q, k, W[prefix + "rotary_emb.cos_sin_cache"], batch.rope_positions)
    t.update(q=q, k=k, gate=gate, v=v)
    if batch.mode == "draft_decode":
        # the draft decode reuses the draft extend's selection: no indexer
        t["tokens"] = mtp_lookup(pools, batch)
    else:
        t["qk_idx"] = fp8_linear(
            x,
            W[prefix + "indexer.index_qk_proj.weight"],
            W[prefix + "indexer.index_qk_proj.weight_scale"],
        )
        t.update(qsa_index_prep(t["qk_idx"], W, prefix, pools, P, batch))
        t.update(qsa_select(t["iq"], pools, P, batch))
    # SGLang's order: a verify defers the block expansion past the K / V store
    # (``_can_defer_block_expansion``), a draft extend expands (and captures)
    # first. The expansion reads neither K nor V: the result is the same.
    if batch.mode == "draft_extend":
        t["tokens"] = qsa_expand(t["blocks"], batch)
        mtp_capture(t["tokens"], pools, batch)
    qsa_store_kv(k, v, pools, P, batch)
    if batch.mode == "verify":
        t["tokens"] = qsa_expand(t["blocks"], batch)
    t["attn"] = qsa_attention(q, t["tokens"], pools, P, batch)
    t["og"] = qsa_gate(t["attn"].clone(), gate)
    t["y"] = fp8_linear(t["og"], W[prefix + "o_proj.weight"], W[prefix + "o_proj.weight_scale"])  # fmt: skip
    return t


def qsa_layer(W: dict, prefix: str, h, pools: dict, P: str, batch: Batch) -> dict:
    """A QSA decoder layer on the streams ``h`` -> its trace."""
    t = {"kind": "qsa", "h_in": h}
    a = hc_site_mix(W, prefix + "attn_hyper_connection.", h)
    t["qsa"] = qsa_attention_block(W, prefix, a["x"], pools, P, batch)
    a["y"] = t["qsa"]["y"]
    a["h"] = hc_combine(
        a["y"],
        h,
        a["hn"],
        W[prefix + "attn_hyper_connection.block_inject_weight.weight"],  # fmt: skip
    )
    t["a"] = a
    t.update(ffn_half(W, prefix, a["h"]))
    t["h"] = t["m"]["h"]
    return t


# ---------------------------------------------------------------- PLE, prelude
def prelude_tokens(W: dict, pools: dict, batch: Batch) -> dict:
    """The token embedding and each request's n-gram window: the 2 committed
    tokens before the step, then the step's L tokens (EOS for a pad request)
    (``embed_tokens``, ``_prepare_ple_batch``) -> {embed, context, slots, valid}."""
    R, L, n = batch.R, batch.L, batch.n
    t = {"embed": F.embedding(batch.input_ids, W["model.embed_tokens.weight"])}
    slots = mamba_slots(pools, batch).long()
    valid_rows = slots.ne(0) & batch.out_cache_loc.reshape(R, L).ne(0).any(dim=1)
    slots = torch.where(valid_rows, slots, 0)
    rows = torch.arange(n, device=slots.device)
    req, off = rows // L, rows % L
    valid = valid_rows[req]
    padded = batch.input_ids.new_full((R, L), batch.eos_token_id)
    padded[req, off] = torch.where(valid, batch.input_ids, batch.eos_token_id)
    t["context"] = torch.cat([pools["ngram_ctx"][slots], padded], dim=1)
    t.update(slots=slots, valid_rows=valid_rows, valid=valid)
    return t


def prelude_ngram(W: dict, pre: dict, batch: Batch) -> dict:
    """Layer 1's PLE input, from the token ids alone: row (r, j) hashes the window
    ``(x_{j-2}, x_{j-1}, x_j)`` of its request to 16 table rows
    (``fused_qwen4_ngram_hash``); the embedding is the 16 FP8 rows, each times
    ``weight_scale`` in bf16, concatenated -> {ngram_ids [n, 16] int64, ngram_emb
    bf16 [n, 2560]}."""
    from sglang.kernels.ops.embeddings.qwen4_ngram import fused_qwen4_ngram_hash

    p = "model.layers.1.ple.ple_embedding."
    rows = torch.arange(batch.n, device=pre["context"].device)
    req, off = rows // batch.L, rows % batch.L
    contexts = pre["context"].unfold(1, 3, 1)[req, off].to(torch.long)
    ids = fused_qwen4_ngram_hash(
        contexts,
        W[p + "layer_multipliers"],
        W[p + "ngram_heads_vocab_sizes"],
        W[p + "ngram_heads_offsets"],
        batch.eos_token_id,
    )
    emb = F.embedding(ids, W[p + "ngram_embedding.weight"]).to(BF16)
    emb = (emb * W[p + "ngram_embedding.weight_scale"]).flatten(start_dim=-2)
    return {"ngram_ids": ids, "ngram_emb": emb}


def prelude(W: dict, pools: dict, batch: Batch) -> dict:
    """What depends on the token ids alone (the launches' prelude stage): the
    token embedding, the n-gram ids and their embedding, and the n-gram window
    whose per-token history ``prelude_commit`` writes to the verify scratch."""
    t = prelude_tokens(W, pools, batch)
    t.update(prelude_ngram(W, t, batch))
    return t


def prelude_commit(pre: dict, pools: dict, batch: Batch) -> None:
    """The verify's n-gram scratch: ``ngram_ictx[r, j] = (x_{j-1}, x_j)``, EOS for
    invalid rows (``_commit_ple_batch``)."""
    steps = pre["context"].unfold(1, 2, 1)[:, 1:]
    valid = pre["valid"].reshape(batch.R, batch.L)
    steps = torch.where(valid.unsqueeze(-1), steps, torch.full_like(steps, batch.eos_token_id))  # fmt: skip
    pools["ngram_ictx"][: batch.R, : batch.L].copy_(steps)


def ple_apply(W: dict, h: torch.Tensor, pre: dict, pools: dict, batch: Batch) -> dict:
    """Layer 1's PLE on the streams after layer 0 -> {key, value, key_n, query_n,
    gv, gvn, out, h}; ``h = h + out``. Reads ``short_conv[slot]``, writes each
    token's 9-token window to ``short_conv_ist[row, j]``
    (``Qwen4ExpPLELayer.forward``, verify)."""
    from sglang.kernels.ops.elementwise.qwen4_gate import fused_qwen4_gate_reduce
    from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_verify_conv

    p = "model.layers.1.ple."
    n = h.shape[0]
    t = {}
    t["key"] = bf16_linear(pre["ngram_emb"], W[p + "key_proj.weight"])
    t["value"] = bf16_linear(pre["ngram_emb"], W[p + "value_proj.weight"])
    t["key_n"] = hc_norm(t["key"], W[p + "norm_key.weight"])
    t["query_n"] = hc_norm(h, W[p + "norm_query.weight"])
    t["gv"] = fused_qwen4_gate_reduce(
        t["key_n"].view(n, HC, HIDDEN), t["query_n"].view(n, HC, HIDDEN), t["value"]
    ).flatten(-2)
    t["gvn"] = hc_norm(t["gv"], W[p + "norm_conv.weight"])
    t["out"] = fused_qwen4_verify_conv(
        t["gvn"],
        t["gv"],
        W[p + "conv1d.weight"],
        pools["short_conv"],
        pre["slots"],
        pre["valid"],
        batch.L,
        PLE_DILATION,
        pools["short_conv_ist"],
        intermediate_state_indices=None,
    )
    t["h"] = h + t["out"]
    return t


# ---------------------------------------------------------------- the forwards
def final_mix(W: dict, prefix: str, h: torch.Tensor) -> dict:
    """The model-level mixer (no combine, no final norm): {hn, x}."""
    return hc_site_mix(W, prefix, h)


def lm_head(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """SGLang's logits (outside the launches): bf16 GEMM, then fp32."""
    from sglang.srt.layers.quantization.unquant import tgemm

    return tgemm.mm(x, w, None).float()


def verify_forward(W: dict, pools: dict, batch: Batch, n_layers: int) -> dict:
    """SGLang's target verify forward of ``batch`` on the pools, chained from the
    stage references -> the trace {prelude, layers[i], final, h, x}. The pools
    are left as SGLang's forward leaves them."""
    assert batch.mode == "verify"
    tr = {"prelude": prelude_tokens(W, pools, batch), "layers": []}
    e = tr["prelude"]["embed"]
    h = torch.cat([e] * HC, dim=-1)
    for i in range(n_layers):
        ple = None
        if i == 1:
            # SGLang hashes and gathers the n-grams here (they depend on the
            # token ids alone: the launches do it in their prelude stage)
            tr["prelude"].update(prelude_ngram(W, tr["prelude"], batch))
            ple = ple_apply(W, h, tr["prelude"], pools, batch)
            h = ple["h"]
        if i % 4 == 3:
            t = qsa_layer(W, f"model.layers.{i}.", h, pools, f"L{i}.", batch)
        else:
            t = gdn_layer(W, i, h, pools, batch)
        if ple is not None:
            t["ple"] = ple
        tr["layers"].append(t)
        h = t["h"]
    prelude_commit(tr["prelude"], pools, batch)
    tr["final"] = final_mix(W, "model.hyper_connection_mixer.", h)
    tr["h"], tr["x"] = h, tr["final"]["x"]
    return tr


def mtp_fusion(W: dict, batch: Batch) -> dict:
    """The MTP draft's input: ``streams_b = fc_embedding(norm_2560(e)) +
    fc_hidden(norm_10240(hidden)_b)``, the hidden norm one RMS over all 10240
    (``_fuse_residual_linear_shared``) -> {embed, e_n, h_n, fe, fh, h}."""
    from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_rmsnorm

    t = {"embed": F.embedding(batch.input_ids, W["model.embed_tokens.weight"])}
    t["e_n"] = gemma_rmsnorm(t["embed"], W["pre_fc_norm_embedding.weight"], EPS)
    t["fe"] = F.linear(t["e_n"], W["fc_embedding.weight"], None)
    hidden = batch.hidden_states
    t["h_n"] = gemma_rmsnorm(hidden, W["pre_fc_norm_hidden.weight"], EPS)
    t["fh"] = F.linear(t["h_n"].view(-1, HC, HIDDEN), W["fc_hidden.weight"], None)
    t["h"] = (t["fe"].unsqueeze(-2) + t["fh"]).view(hidden.shape)
    return t


def draft_forward(W: dict, pools: dict, batch: Batch) -> dict:
    """SGLang's MTP draft forward (a draft extend of R x 4 rows, or a draft
    decode of R rows) -> the trace {fusion, layers[0], final, h, x}."""
    assert batch.mode in ("draft_extend", "draft_decode")
    tr = {"fusion": mtp_fusion(W, batch)}
    t = qsa_layer(W, "model.layers.0.", tr["fusion"]["h"], pools, "D.", batch)
    tr["layers"] = [t]
    tr["final"] = final_mix(W, "model.hyper_connection_mixer.", t["h"])
    tr["h"], tr["x"] = t["h"], tr["final"]["x"]
    return tr


# ---------------------------------------------------------------- MoE stages
_MOE_STAGES = (
    "aiter.ops.flydsl.moe_kernels:flydsl_moe_topids_to_rows",
    "aiter.ops.flydsl.moe_kernels:flydsl_moe_fused_quant_preshuffle",
    "aiter.ops.flydsl.grouped_gemm_mxfp4:flydsl_grouped_gemm_a8w4_masked",
    "aiter.ops.flydsl.grouped_moe_gfx1250:flydsl_moe_gather_reduce",
)


def moe_stages(x, ids, w, W: dict, prefix: str) -> dict:
    """aiter's fused MoE again, with the tensors its own stages exchange kept:
    {y, calls: [(op, {argument: tensor}, [outputs])]} in call order: the route
    table (``flydsl_moe_topids_to_rows``), the MXFP8 activation
    (``flydsl_moe_fused_quant_preshuffle``), the gate / up GEMM with ``silu(g) *
    u`` requantized to MXFP8 and the down GEMM (``flydsl_grouped_gemm_a8w4_
    masked``, twice), and the weighted sum (``flydsl_moe_gather_reduce``).
    These are aiter's buffers as they are: padded to its tile sizes, the padding
    rows uninitialized. ``y`` is bit-identical to ``moe_experts`` (SGLang's)."""
    from .optape import Tape

    names = tuple(s.split(":")[1] for s in _MOE_STAGES)
    with Tape(keep=names, keep_args=names, ops=_MOE_STAGES) as tape:
        y = moe_experts(x, ids, w, W, prefix)
    return {"y": y, "calls": [(c.op, c.keep_args, c.keep) for c in tape.calls]}


# ---------------------------------------------------------------- regions
@dataclass
class Expect:
    """What a mailbox region of ``layout.scratch_layout`` must hold after the
    stage that writes it, given SGLang's values in the stage's inputs.

    ``value``: SGLang's value, bit for bit, row-major ``[rows, ...]`` (``reduce``
    says how the launch's region maps onto it; ``mailbox_host.decode``).
    ``mode``: the acceptance:

    * ``bitwise``: integer data, and the direct outputs of the FP8 (W8A8) and
      A8W4 GEMMs, whose bit-exact reference is aiter's op;
    * ``ulp``: a bf16 value out of fp32 arithmetic whose association the plan
      leaves to the stage: at most ``tol`` bf16 steps from SGLang's. The compare
      also counts the bit-identical elements, so a stage built to reproduce
      SGLang's kernel bit for bit asserts ``report.exact``;
    * ``rel``: fp32 sums (partials, scores): ``|got - value| <= tol * max_row
      |value|``;
    * ``set``: per row the same set of non-negative integers, in any order.

    ``mask``: the elements SGLang defines (None: all of them)."""

    value: torch.Tensor
    mode: str
    tol: float = 0.0
    reduce: str = ""
    mask: Optional[torch.Tensor] = None
    note: str = ""


ULP, REL = 1.0, 1e-5
NPART, PLE_PARTS = HIDDEN // 16, 64  # sum-of-squares partials a (row, branch)


def _ssq(h: torch.Tensor, parts: int) -> Expect:
    n = h.shape[0]
    v = h.double().pow(2).view(n, HC, parts, -1).sum(-1).float()
    return Expect(
        v,
        "rel",
        REL,
        note=f"sum of squares of each {HIDDEN // parts} consecutive elements of a "
        "(row, branch) of the stream beside it; only their sum over a branch is read",
    )


def site_regions(s: dict, W=None, prefix: str = "") -> dict:
    """An HC site {hn, x, (y, h)}'s regions, without the site prefix: ``mixx``,
    and with the weights ``mixd`` / ``injp`` (the down projection's and the
    combine gate's K-split partials, which sum to ``hn @ w_down.T`` / ``hn @
    w_inj.T``)."""
    out = {"mixx": Expect(s["x"], "ulp", ULP, note="hc_mix_twopass")}
    if W is not None:
        hn = s["hn"].double()
        down = W[prefix + "input_mix_weight_down.weight"].double()
        out["mixd"] = Expect(
            (hn @ down.T).float(), "rel", REL, reduce="sum0",
            note="K-split partials; their sum over the split is hn @ w_down.T in "
            "float64 (the stage applies silu(. / 4) and rounds to bf16)",
        )  # fmt: skip
        name = prefix + "block_inject_weight.weight"
        if name in W:
            out["injp"] = Expect(
                (hn @ W[name].double().T).float(), "rel", REL, reduce="sum0",
                note="K-split partials of the combine gate's hn @ w_inj.T",
            )  # fmt: skip
    return out


def layer_regions(t: dict, batch: Batch, W=None, prefix: str = "", post=None, P: str = "") -> dict:  # fmt: skip
    """The mailbox regions of one layer (a ``gdn_layer`` / ``qsa_layer`` trace),
    by region name -> ``Expect``. ``W`` + ``prefix`` (``model.layers.<i>.``) add
    the regions that need the weights (``mixd``, ``injp``, the shared gate's
    logit); ``post`` (the pools after the forward) + ``P`` (``L<i>.`` / ``D.``)
    add ``cnew``.

    Not here: the regions whose format belongs to one package and is not a model
    quantity: ``mid`` / ``gupart`` (S4: ``stages/moe_route.py``; aiter's own
    buffers are in ``moe_stages``), ``dpart`` (S5), ``cand_k`` / ``cand_bl``
    (S7), ``part`` (S8), ``ssq`` (diagnostic)."""
    n = batch.n
    R = {}
    for site in ("a", "m"):
        sp = prefix + ("attn" if site == "a" else "mlp") + "_hyper_connection."
        for name, e in site_regions(t[site], W, sp).items():
            R[f"{site}.{name}"] = e
    R["h1"] = Expect(t["a"]["h"], "ulp", ULP, note="streams after the attention combine")  # fmt: skip
    R["h1ssq"] = _ssq(t["a"]["h"], NPART)
    R["h2"] = Expect(t["m"]["h"], "ulp", ULP, note="streams after the MoE combine: the layer's output")  # fmt: skip
    R["h2ssq"] = _ssq(t["m"]["h"], NPART)
    # router logits [512] + the shared expert's gate logit, then zero rows
    moe = t["moe"]
    logit = torch.zeros(n, N_EXPERTS + 16, dtype=torch.float32, device=moe["logits"].device)  # fmt: skip
    logit[:, :N_EXPERTS] = moe["logits"].float()
    mask = torch.zeros_like(logit, dtype=torch.bool)
    mask[:, :N_EXPERTS] = True
    if W is not None:
        gate = W[prefix + "mlp.shared_expert_gate.weight"].double()
        logit[:, N_EXPERTS] = (t["m"]["x"].double() @ gate.T).float().flatten()
        mask[:, N_EXPERTS] = True
    R["logit"] = Expect(
        logit, "rel", 2.0**-8, mask=mask,
        note="fp32 router logits (SGLang rounds them to bf16 before the top-k: "
        "half a bf16 step) and the shared gate's logit; what must match exactly "
        "is the routing: the trace's moe.ids and moe.w",
    )  # fmt: skip
    if t["kind"] == "gdn":
        g = t["gdn"]
        R["ip"] = Expect(
            g["p"][:, : GDN_QKVZ + 2 * GDN_HV].contiguous(), "bitwise",
            note="[q k v | z | b | a] of the packed FP8 GEMM: aiter gemm_a8w8_bpreshuffle",
        )  # fmt: skip
        R["og"] = Expect(g["u"], "ulp", ULP, note="gated RMS norm: the out_proj input")  # fmt: skip
        R["og_amax"] = Expect(
            g["u"].float().abs().view(n, GDN_HV, 4, 32).amax(-1), "rel", 2.0**-7,
            note="max |og| of rows 32 s .. 32 s + 31 of head hv at pair t * 192 + "
            "hv * 4 + s (S3's contract); bit-identical when og is",
        )  # fmt: skip
    else:
        q = t["qsa"]
        if "qk_idx" in q:
            R["qp"] = Expect(
                torch.cat([q["qkv"], q["qk_idx"]], dim=-1), "bitwise",
                note="[qkv_proj 13312 | index_qk_proj 640]: aiter gemm_a8w8_bpreshuffle",
            )  # fmt: skip
            R["qi"] = Expect(
                q["iq"][:, :IDX_HEADS].contiguous(), "ulp", ULP,
                note="index q: Gemma norm + RoPE, [n, 4, 128]",
            )  # fmt: skip
            lens = torch.div(batch.positions + 1, RATIO, rounding_mode="floor")
            cols = torch.arange(q["ilog"].shape[1], device=lens.device)
            R["ilog"] = Expect(
                q["ilog"], "rel", REL, reduce="rows_max_blocks",
                mask=(lens[:, None] > BLOCK_TOPK) & (cols[None, :] < lens[:, None]),
                note="index scores of the blocks a row sees; SGLang scores only "
                "rows with more than 512 blocks",
            )  # fmt: skip
            R["sel"] = Expect(
                q["blocks"], "set", reduce="sel",
                note="the top-512 blocks (all of them, in order, for a row with at "
                "most 512); the region's pairs are (block, KV loc) x 512 and the "
                "count at pair 1024",
            )  # fmt: skip
            if post is not None:
                R["cnew"] = cnew_region(q["write_locs"], post, P, batch)
        else:
            # a draft decode runs no indexer: the rows' index columns are not written
            qp = torch.zeros(n, q["qkv"].shape[1] + IDX_HEADS * IDX_D + IDX_D, dtype=BF16, device=q["qkv"].device)  # fmt: skip
            qp[:, : q["qkv"].shape[1]] = q["qkv"]
            qmask = torch.zeros_like(qp, dtype=torch.bool)
            qmask[:, : q["qkv"].shape[1]] = True
            R["qp"] = Expect(
                qp, "bitwise", mask=qmask,
                note="qkv_proj alone, columns [0, 13312) of each row",
            )  # fmt: skip
        R["q"] = Expect(q["q"], "ulp", ULP, note="q: Gemma norm + RoPE, [n, 24 x 256]")
        kv = torch.cat([q["k"], q["v"]], dim=-1)
        if post is not None and post[P + "k"].dtype == FP8:
            # SGLang's attention reads this step's tokens back from the FP8 cache
            kv = kv.to(FP8).to(BF16)
        R["kvnew"] = Expect(
            kv, "ulp", ULP,
            note="[k 2 x 256 (norm + RoPE) | v 2 x 256 (the GEMM's bits)]: what "
            "the KV cache gets at out_cache_loc (an FP8 cache: the values it keeps)",
        )  # fmt: skip
        R["og"] = Expect(q["og"], "ulp", ULP, note="attention * sigmoid(gate): the o_proj input")  # fmt: skip
        R["og_amax"] = Expect(
            q["og"].float().abs().view(n, ATT_HEADS, ATT_D).amax(-1), "rel", 2.0**-7,
            note="max |og| of head h at pair t * 24 + h; bit-identical when og is",
        )  # fmt: skip
    if "ple" in t:
        ple = t["ple"]
        R["ple_kv"] = Expect(
            torch.cat([ple["key"], ple["value"]], dim=-1), "ulp", ULP,
            note="[key_proj 10240 | value_proj 2560] of the n-gram embedding",
        )  # fmt: skip
        R["ple_h"] = Expect(ple["h"], "ulp", ULP, note="streams after the PLE: layer 1's input")  # fmt: skip
        R["ple_ssq"] = _ssq(ple["h"], PLE_PARTS)
    return R


def completed_groups(batch: Batch):
    """The index-key groups the step completes, in the order of SGLang's write
    plan (``compress_plan``: its first entries; the plan is batch-wide and
    compact, NOT one entry a row): (row, request index, block) int64 each. A row
    at position p completes block ``(p + 1) / 4 - 1`` when ``(p + 1) % 4 == 0``;
    a request's 4 consecutive rows complete exactly one."""
    lengths = batch.positions.long() + 1
    rows = (lengths % RATIO == 0).nonzero().flatten()
    return rows, rows // batch.L, lengths[rows] // RATIO - 1


def cnew_region(write_locs: torch.Tensor, post, P: str, batch: Batch) -> Expect:
    """``cnew`` bf16 [R, L / 4 + 2, 128]: slot ``block - first_position / 4`` of
    request r holds the compressed key of the block r's rows complete (slot 0 for
    4 rows a request), as the compressed cache holds it after the step."""
    cn = batch.L // RATIO + 2
    comp, rtt = post[P + "comp"], post["req_to_token"]
    val = torch.zeros(batch.R, cn, IDX_D, dtype=BF16, device=comp.device)
    mask = torch.zeros(batch.R, cn, IDX_D, dtype=torch.bool, device=comp.device)
    rows, reqs, blocks = completed_groups(batch)
    locs = write_locs[: rows.numel()].long()
    # the plan's entry e is the e-th completing row's group: its compressed slot
    # is the KV page slot of the block's first token, / 4
    slots = batch.req_pool_indices.long()[reqs]
    want = rtt[slots, blocks * RATIO].long() // RATIO
    assert torch.equal(locs, want), (locs.tolist(), want.tolist())
    first = batch.positions.long().view(batch.R, batch.L)[:, 0] // RATIO
    for e in range(rows.numel()):
        r, j = int(reqs[e]), int(blocks[e] - first[reqs[e]])
        val[r, j] = comp[locs[e]].reshape(IDX_D)
        mask[r, j] = True
    return Expect(
        val, "ulp", ULP, mask=mask,
        note="the compressed key of the group each request completes in this "
        "step, at the request's slot block - first_position / 4 (also written to "
        "the compressed cache at req_to_token[req][4 block] / 4)",
    )  # fmt: skip


def fusion_regions(f: dict) -> dict:
    """The MTP input fusion's regions (layer 0 of a draft launch)."""
    return {
        "mtp_h": Expect(
            f["h"], "ulp", ULP, note="fc_embedding(norm(e)) + fc_hidden(norm(hidden))"
        ),  # fmt: skip
        "mtp_ssq": _ssq(f["h"], NPART),
    }


# pools a layer's stages write (SGLang's state writes), by the layer's kind; the
# committed conv windows are SGLang-only writes: its verify kernels leave the
# last three draft inputs there and the commit restores the accepted window
LAYER_WRITES = {
    "gdn": ("issm", "iconv"),
    "qsa": ("k", "v", "ring", "comp"),
}
SGLANG_ONLY_WRITES = ("conv", "short_conv")


def layer_trace(trace: dict, batch: Batch, i: int, W=None, post=None) -> dict:
    """Layer ``i`` of a forward's trace (``verify_forward`` / ``draft_forward``,
    or a fixture step's ``trace``) with everything a stage test compares:

    ``{kind, t, regions, writes}``: ``t`` the layer's trace (every intermediate,
    SGLang's bits), ``regions`` its mailbox regions (``layer_regions``; plus the
    MTP fusion's for a draft), ``writes`` the names of the pools its stages
    write. For layer 1 ``t["ple"]`` and the PLE regions are included."""
    t = trace["layers"][i]
    draft = batch.mode != "verify"
    prefix, P = f"model.layers.{i}.", ("D." if draft else f"L{i}.")
    regions = layer_regions(t, batch, W, prefix, post, P)
    if draft:
        regions.update(fusion_regions(trace["fusion"]))
    writes = [P + s for s in LAYER_WRITES[t["kind"]]]
    if batch.mode == "draft_decode":
        writes = [P + "k", P + "v"]  # no indexer: the KV cache alone
    elif t["kind"] == "qsa":
        writes.append("D.rope_pos" if draft else "rope_pos")
        if batch.mode == "draft_extend":
            writes += ["D.mtp_indices", "D.mtp_len"]
    if "ple" in t:
        writes += ["short_conv_ist", "ngram_ictx"]
    return {"kind": t["kind"], "t": t, "regions": regions, "writes": writes}
