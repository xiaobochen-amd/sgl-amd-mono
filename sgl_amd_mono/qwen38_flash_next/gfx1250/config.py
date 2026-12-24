# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next (SGLang's Qwen4-Exp) geometry and launch build key (gfx1250).

The build key keeps gfx950's fields (the host runner fills them from the live
pools). On gfx1250 SGLang runs this model with an 8-slot QSA index-key ring for a
4-row verify (``next_pow2(compress_ratio + rows - 1)``), bf16 GDN SSM states and the
Quark checkpoint (per-channel FP8 projections, MXFP4 experts in the A8W4 layout):
those are the defaults. Widths are S = 4 R rows for R = 1..8 requests."""

import msgspec

from sgl_amd_mono.qwen38_flash_next import FP8_MAX_R

# the text config's shapes, which the kernel builds in
HIDDEN = 2560
HC = 4
HC_DIM = HIDDEN * HC  # 10240: the hyper-connection residual streams
HC_LOWRANK = 320
EPS = 1e-6
# Gated DeltaNet
GDN_HK = 16
GDN_HV = 48
GDN_DK = 128
GDN_DV = 128
GDN_KEY_DIM = GDN_HK * GDN_DK  # 2048
GDN_VAL_DIM = GDN_HV * GDN_DV  # 6144
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VAL_DIM  # 10240
GDN_QKVZ = 2 * GDN_KEY_DIM + 2 * GDN_VAL_DIM  # 16384
# MoE: 512 routed experts, top-10, and the shared expert fused at index 512
N_EXPERTS = 512
TOPK = 10
MOE_INTER = 640
FP8_BLOCK = 128

# a launch's rows: R requests x L verify tokens (row t: request t // L, step t % L)
MAX_R = 8
MAX_L = 4
MAX_T = 32


class ConvStrides(msgspec.Struct, frozen=True):
    """Element strides (draft step, channel, window, request row) of a GDN layer's
    intermediate conv-window view (SGLang's ``intermediate_conv_window[0]``)."""

    step: int = 30720
    channel: int = 3
    window: int = 1
    row: int = 4 * 30720


class MonoBuild(msgspec.Struct, frozen=True):
    """One launch: its layers and rows, and the cache strides it is compiled for;
    every field is a scalar of the JIT cache key (``plan.key_tuple``)."""

    plan: str  # the launch's layer kinds, comma-separated (gdn | qsa)
    nreq: int  # R requests
    ntok: int  # of L verify tokens each
    rtt_stride: int = 0  # req_to_token row stride (int32 elements)
    # element stride between the 3 MRoPE position axes (0: 1-D text positions)
    pos_stride: int = 1
    map_i64: bool = False  # the request -> mamba slot map is int64
    ple_first: bool = False  # the launch starts with layer 1's PLE
    final_mix: bool = False  # it ends with the model-level mixer
    prelude: bool = False  # it embeds the tokens (launch 0)
    eos_token_id: int = 0
    # SGLang's verify scratch strides: the intermediate conv window, and elements
    # per request row of intermediate_ssm, of the PLE intermediate short-conv state
    # (bf16) and of the n-gram intermediate context (int64)
    iconv: ConvStrides = msgspec.field(default_factory=ConvStrides)
    issm_row: int = 4 * GDN_HV * GDN_DK * GDN_DV
    ple_ist_row: int = 4 * HC_DIM * 9
    ictx_row: int = 8
    # layer 0's input: "global" the previous launch, "embed" the prelude's token
    # embedding, "mtp" the MTP input fusion
    first_src: str = "global"
    # the GDN SSM states are bf16 (SGLANG_MAMBA_SSM_DTYPE=bfloat16): the recurrence
    # stays f32 and the states are rounded when stored, as SGLang does
    ssm_bf16: bool = True
    # each request's first sequence position is its seq_lens entry (a target verify,
    # whose RoPE positions may be MRoPE's), not its first row's position
    seq_p0: bool = False
    # index-key ring slots a request in SGLang's QSA pool: 4 (one group), or 8 (two
    # groups, so a verify window never overwrites the pending group's members)
    ring: int = 8
    # SGLANG_AMD_MONO_FAULT_INJECT: the wait this launch stalls at (0: none), once
    # fault_after steps have run
    fault_site: int = 0
    fault_after: int = 0
    # Native 128x128 block-FP8 experts and BF16 projections, instead of the
    # Quark checkpoint's MXFP4 experts and per-channel FP8 projections.
    block_fp8: bool = False
    # SGLang's shared draft QSA row stride in int32 elements. Zero means that
    # SGLang did not enable MTP index sharing for this step.
    mtp_index_stride: int = 0
    # SGLang's K / V cache is FP8 E4M3 (--kv-cache-dtype fp8_e4m3), one byte an element,
    # not bf16; the index keys (ring and compressed) are bf16 either way
    kv_fp8: bool = False
    # where a launch reads the step its mailbox tags carry: "host" word 0 of the epoch
    # buffer, which the host moves on (the stage tests); "own" the workgroup's own word
    # (``layout.EPOCH_OWN``); "own_end" that too, and the workgroup moves its word on when
    # it is done (the last launch of a step)
    steps: str = "host"
    # an MTP launch takes the addresses of its hidden states and token ids as launch
    # arguments (h_in, launch_id), not from the pointer table: they may be new tensors in
    # every step, and a graph capture cannot upload a table
    mtp_args: bool = False
    # The attention block's output ``og`` goes to out_proj as FP8 codes of its producers, not
    # as bf16 (launches of 5 .. 16 rows; ``layout.og_codes``)
    og_codes: bool = False
    # The same for the attention mixer's output ``a.mixx``, the input of in_proj / qsa_proj
    # (``layout.mixx_codes``)
    mixx_codes: bool = False

    def __post_init__(self) -> None:
        kinds = self.layers
        if not kinds or any(k not in ("gdn", "qsa") for k in kinds):
            raise ValueError(f"plan {self.plan!r}: layer kinds are gdn or qsa")
        max_reqs = FP8_MAX_R if self.block_fp8 else MAX_R
        if not (1 <= self.nreq <= max_reqs and 1 <= self.ntok <= MAX_L):
            raise ValueError(
                f"{self.nreq} requests x {self.ntok} tokens: the kernel takes 1..{max_reqs}"
                f" requests of 1..{MAX_L} tokens"
            )
        if self.nreq * self.ntok > MAX_T:
            raise ValueError(f"{self.nreq * self.ntok} rows, past {MAX_T}")
        if self.first_src not in ("global", "embed", "mtp"):
            raise ValueError(f"first_src {self.first_src!r}")
        if self.ring not in (4, 8):
            raise ValueError(f"ring {self.ring}: SGLang's QSA pool has 4 or 8 slots")
        if self.mtp_index_stride and (self.first_src != "mtp" or self.plan != "qsa"):
            raise ValueError("MTP index sharing requires a QSA draft launch")
        if self.steps not in ("host", "own", "own_end"):
            raise ValueError(f"steps {self.steps!r}")
        if self.mtp_args and self.first_src != "mtp":
            raise ValueError("mtp_args is for an MTP launch")

    @property
    def layers(self) -> tuple:
        return tuple(self.plan.split(",")) if self.plan else ()

    @property
    def rows(self) -> int:
        """S = R x L rows of the launch."""
        return self.nreq * self.ntok
