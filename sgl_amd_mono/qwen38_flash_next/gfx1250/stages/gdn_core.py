# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""``stage_core``: the GDN core of a verify step on gfx1250 (MI455), request-parallel.

From the packed input projection (``ip`` mailbox, bf16 pairs ``[S][16480]``: q | k | v | z | b | a)
the stage computes, for every request r and value head hv at once, what SGLang's verify runs as three
kernels (``causal_conv1d_update``, ``fused_sigmoid_gating_delta_rule_update`` with per-token
snapshots, the gated RMS norm):

* the causal conv1d + SiLU over the request's 4 draft tokens from the committed window, and the
  per-token conv windows (``intermediate_conv_window[r]``);
* the gates ``decay = exp(-exp(A_log) softplus(a + dt_bias))``, ``beta = sigmoid(b)`` and the l2
  norms of q / k;
* the gated delta rule, token by token, on the request's state: loaded bf16 from its mamba slot,
  carried in **fp32 registers** across the 4 tokens, a **bf16 snapshot** stored after every token
  to ``intermediate_ssm[r][j]``; the committed state is never written;
* ``og = bf16(((o rstd) w) sigmoid(z))`` and its partials.

Numerics: **bitwise identical to SGLang's Triton kernels on gfx1250** (tested S = 4 .. 32). Every elementwise
operation is the one Triton's code performs (bf16 tap products, ``fl(S e)`` then ``fma(k, u, S)``,
fp32 results rounded to bf16 by a separate ``v_cvt_pk_bf16_f32``, the exp / log / sqrt lowerings on
``v_exp_f32`` / ``v_log_f32`` / ``v_sqrt_f32`` / ``v_rsq_f32``), and the three reductions use its
trees: a 128-vector is summed in lanes of 4 (l2norm, norm) or 8 (a K block of the state) elements,
then over a 16-lane row by xor 8, 4, 2, 1, then over the two rows (the norm's tree follows SGLang's
batch-dependent program shape, ``norm_wide``).
``test/kernels/qwen38_gfx1250/s3/ref.py`` is the same arithmetic in torch.

Task map. A unit is (request r, value head hv): ``48 R`` units. A CTA runs a **job**: a unit
(R <= 5) or two (``UPC = 2``, R = 6 .. 10). Units need nothing from each other: the stage has no
hand-off between CTAs.

A job's waves (``unit_roles``):

=========  =======  =================================================================================
UPC = 1    UPC = 2  role
=========  =======  =================================================================================
0-7        0-3      row waves: lane (i = lane % 16, p = lane / 16) holds the K block ``8 i ..`` of
                    NVL = 8 (16) V rows (``_Unit.row_map``) as 4 NVL register pairs (``v_pk_*``
                    ops). k, q of a token are then lane-local (8 values), and a row's dot is 6
                    ops in the lane and 4 DPP adds.
8-11       4, 5     q and k of the unit's key head (``hv // 3``): lane = 4 channels; conv, l2norm
                    -> LDS (UPC = 1: tokens 0-1 and 2-3 on two waves each).
12, 13     6        v: conv -> LDS; lane = 4 channels (UPC = 1: tokens 0-1 and 2-3).
14, 15     7        gates (b / a -> decay, beta -> LDS), z and sigmoid(z); after the recurrence
                    the gated norm and the outputs: lane = 4 V rows (UPC = 1: tokens 0-1 and 2-3).
=========  =======  =================================================================================

The four waves ``w % 4`` of a CTA share a SIMD: the row waves are spread evenly over the four, and so
are the convs. The sequential part is one row wave's stream: per token and row ``S *= e``
(4 ``v_pk_mul``), ``S k`` (6 + 4 ops), ``u``, ``S += k u`` (4 ``v_pk_fma``), ``S q``,
4 ``v_cvt_pk_bf16`` and the snapshot's 16 bytes a lane. A wave's instructions are what it waits for
(two row waves on a SIMD take no longer than one), hence as few rows a wave as there are waves for.
The state loads are issued, and the state is unpacked, before the inputs arrive. The helper
waves' code comes first, and q and k share theirs: a stage's code prefetch covers its first part
(``kernel.CODE_AHEAD``), and the row waves reach the recurrence last.

The snapshot stores go out directly, 16 bytes a lane a row. (Writing them to LDS first and
storing them after the outputs was measured: equal or slower in every layout.) Two LDS-only
barriers: the recurrence's inputs are in LDS; o is in LDS.

Inputs read in place: ``P_CONV_W`` bf16 [10240, 4]; ``P_NEG_A`` the fp32 ``A_log`` parameter [48]
(``exp`` is taken in the kernel, as SGLang does); ``P_DT_BIAS`` bf16 [48]; ``P_NORM_W`` bf16 [128];
``P_CONV_STATE`` / ``P_SSM_STATE`` the bf16 pools (slot ``RQ_MS[r]``); ``P_ISSM`` / ``P_ICONV`` row 0
of SGLang's verify scratch (request r owns row r; strides in the build key).

Outputs: ``og`` bf16 pairs [S][6144]; ``og_amax[t * 192 + hv * 4 + s]``, s < 4: max |og| over the
head's rows ``32 s .. 32 s + 31`` (fp32; the out projection's FP8 activation scale is the row's
maximum); the snapshots ``intermediate_ssm[r][j]`` and the conv windows. With ``layout.og_codes``
``og`` holds the FP8 codes and scales of the rows instead (``_out_codes``) and ``og_amax[t * 48 + hv]``
the heads' maxima they were made from.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.ops import hw_exp2, sfresh64
from sgl_amd_mono.common.plan import BLOCKS

from .. import layout as LY
from ..base import (
    CM_DEV,
    Opaque,
    bf2_f32,
    bf16_mag,
    bf16_round,
    clock,
    fp8_quant4,
    fp8_scale,
    fresh,
    hw_rsq,
    rsrc,
    uniform,
    wave_umax,
    xred,
)
from ..config import (
    EPS,
    GDN_CONV_DIM,
    GDN_DK,
    GDN_DV,
    GDN_HK,
    GDN_HV,
    GDN_KEY_DIM,
    GDN_QKVZ,
    GDN_VAL_DIM,
)

assert (GDN_DK, GDN_DV, GDN_HV % GDN_HK) == (128, 128, 0)
GQA = GDN_HV // GDN_HK  # value heads a key head
CONV_K = 4
SPLIT = 4  # 32-row splits of a unit: the og_amax partials of a (row, head)
CORE_TASKS = GDN_HV * SPLIT  # partial index: t * CORE_TASKS + hv * SPLIT + split
IP_PAIRS = LY.IP_ROWS // 2  # pairs a row of the ip mailbox
OG_PAIRS = GDN_VAL_DIM // 2
SSM_SLOT_BYTES = GDN_HV * GDN_DV * GDN_DK * 2  # a bf16 state slot
SSM_STEP = GDN_HV * GDN_DV * GDN_DK  # bf16 elements a snapshot
WAVES = 16
# A store's operands must stay in their registers until it is accepted (LLVM waits on XCNT before it
# redefines one: the store could be replayed). The row wave keeps the snapshot words of its last
# SNAP_HOLD rows (24 registers) alive, so the wait meets a store issued that many rows earlier.
SNAP_HOLD = 6
_NO_SNAPSHOTS = False  # measurements only: the recurrence without its snapshot stores
OOB = 0x7FFFFFF0  # byte offset of a masked-off lane's store: past every sized buffer

# LDS words of a job's unit (from the stage's work area, ``c.M.W0``); L <= 4 tokens, NVL rows a
# row-wave lane, V row 2 NVL w + 2 v + p (row wave w, lane half p):
#   KQ [L][k 128 | q 128]  l2-normed fp32
#   V  [L][128]            conv outputs (bf16 values as fp32), that row at (2 w + p) NVL + v
#   O  [L][64]             o as bf16 pair words: word (2 w + p) NVL / 2 + n = the lane's rows v = 2 n, + 1
#   GB [L][2]              decay, beta
LDS_KQ = 0
LDS_V = LDS_KQ + 4 * 256
LDS_O = LDS_V + 4 * 128
LDS_GB = LDS_O + 4 * 64
LDS_UNIT = 2048
assert LDS_GB + 8 <= LDS_UNIT

# marks of a timeline build (``c.timeline``; the harness owns points 0 .. 2), by the CTA's first
# unit. Its row wave 0 (thread 0): STATE (the state is in registers), B0 / B1 (after the barriers),
# TOKEN + j (token j's snapshot stores were issued). Lane 0 of its last v wave: POLLED (its inputs
# came), CONV (v is in LDS); of its last k wave: KQ (k is in LDS); of its output wave: GATE (decay,
# beta are in LDS), OCOMP (og is computed), OUT (the output stores were issued).
TL_STATE, TL_POLLED, TL_CONV, TL_KQ, TL_GATE, TL_B0 = 3, 4, 5, 6, 7, 8
TL_TOKEN = 9  # .. 12
TL_B1, TL_OCOMP, TL_OUT = 13, 14, 15
# lane 0 of wave w of the CTA's first unit, before its first barrier (which wave is the last)
TL_WAVE = 24  # .. 39


def _c(bits: int) -> float:
    return float(np.array([bits], dtype=np.uint32).view(np.float32)[0])


LOG2E = _c(0x3FB8AA3B)
LN2 = _c(0x3F317217)
LN2_LO = _c(0x3377D1CF)
LN2_32 = _c(0x41B17218)
L2_EPS = _c(0x358637BD)  # 1e-6
SCALE = _c(0x3DB504F3)  # 128 ** -0.5


def units_per_cta(R: int) -> int:
    """Units (request, value head) a CTA carries: 1 for R <= 5, 2 up to R = 10."""
    upc = -(-GDN_HV * R // BLOCKS)
    assert upc in (1, 2), f"{R} requests: {upc} units a CTA"
    return upc


def row_waves(R: int) -> int:
    """Row waves of a unit."""
    return 8 if units_per_cta(R) == 1 else 4


def core_ctas(R: int) -> int:
    """CTAs the stage occupies (tasks ``0 .. core_ctas - 1`` of its placement)."""
    return -(-GDN_HV * R // units_per_cta(R))


def lds_words(R: int) -> int:
    """LDS words of the stage's work area."""
    return units_per_cta(R) * LDS_UNIT


# ---------------------------------------------------------------- arithmetic (Triton's lowerings)
def _f(v):
    return fx.Float32(v)


def _sel(p, a, b):
    return p.select(_f(a), _f(b))


def _exp_t(x):
    """``tl.exp``: 2^(x log2e) by v_exp_f32, rescaled below 2^-126."""
    t = x * LOG2E
    lt = t < -126.0
    return hw_exp2(t + _sel(lt, 64.0, 0.0)) * _sel(lt, 2.0**-64, 1.0)


def _exp_neg_t(x):
    """``tl.exp(-x)``."""
    t = x * (-LOG2E)
    lt = t < -126.0
    return hw_exp2(t + _sel(lt, 64.0, 0.0)) * _sel(lt, 2.0**-64, 1.0)


def _log_t(x):
    """``tl.log``: v_log_f32 (log2) times ln 2 held as two fp32."""
    lt = x < 2.0**-126
    y = _f(rocdl.log(T.f32, (x * _sel(lt, 2.0**32, 1.0)).ir_value()))
    r = y * LN2
    e = fmath.fma(y, _f(LN2), -r)
    e = fmath.fma(y, _f(LN2_LO), e)
    fin = fmath.absf(y) < float("inf")
    return fin.select(r + e, y) - _sel(lt, LN2_32, 0.0)


def _sqrt(x):
    return _f(rocdl.sqrt(T.f32, _f(x).ir_value()))


def _sigmoid_t(x):
    return _f(1.0) / (_f(1.0) + _exp_neg_t(x))


def _pair(a, b):
    return fx.Vector.from_elements([a, b], fx.Float32)


def _bf_word(a, b):
    """The i32 word of the bf16 pair (a in the low half): ``v_cvt_pk_bf16_f32``, round to nearest
    even. The explicit instruction, as in Triton's code: a cast LLVM may fuse with the fp32 add or
    multiply before it (``v_fma_mix*_bf16``) rounds the exact result once, not the fp32 one."""
    return fx.Int32(rocdl.cvt_pk_bf16_f32(_f(a), _f(b)))


def _bf(a):
    """fp32 -> bf16 -> fp32 (the rounded value)."""
    return bf2_f32(_bf_word(a, a))[0]


def _xor_add(v, k):
    """v + (lane ^ k)'s v within the 16-lane row: one ``v_add_f32_dpp row_xmask``."""
    x = v.bitcast(fx.Int32)
    return v + fx.Int32(update_dpp_i32(x, x, 0x160 | k, 0xF, 0xF, True)).bitcast(
        fx.Float32
    )


def _xor_max(v, k):
    x = v.bitcast(fx.Int32)
    return fx.max(
        v, fx.Int32(update_dpp_i32(x, x, 0x160 | k, 0xF, 0xF, True)).bitcast(fx.Float32)
    )


def _row_sum(v):
    """Sum over the 16-lane row: partners xor 8, 4, 2, 1 (in every lane of the row)."""
    for k in (8, 4, 2, 1):
        v = _xor_add(v, k)
    return v


def _wave_sum(v):
    """Sum over the wave: each 16-lane row (xor 8, 4, 2, 1), then the two rows."""
    return xred(_row_sum(v), 16, lambda a, b: a + b)


def _pin(vals):
    """A fake use of fp32 values by a side-effecting (empty) asm: what computes them stays before
    it (LLVM otherwise sinks it past the next wait or barrier, onto the critical path)."""
    vals = list(vals)
    for i in range(0, len(vals), 8):
        part = vals[i : i + 8]
        llvm.InlineAsmOp(
            None,
            [as_ir_value(_f(v)) for v in part],
            "",
            ",".join(["v"] * len(part)),
            has_side_effects=True,
        )


def _pin_i32(vals):
    """``_pin`` for i32 values."""
    vals = list(vals)
    llvm.InlineAsmOp(
        None,
        [as_ir_value(fx.Int32(v)) for v in vals],
        "",
        ",".join(["v"] * len(vals)),
        has_side_effects=True,
    )


def _sumsq4(e):
    """In-lane sum of squares of 4 values: fma(e0, e0, e2^2) + fma(e1, e1, e3^2)."""
    return fmath.fma(e[0], e[0], e[2] * e[2]) + fmath.fma(e[1], e[1], e[3] * e[3])


def _dot_block(s, k):
    """A K block's 8 products: s, k = 4 pairs (e0,e1) (e2,e3) (e4,e5) (e6,e7) ->
    (fma(S0,k0,S2 k2) + fma(S4,k4,S6 k6)) + (fma(S1,k1,S3 k3) + fma(S5,k5,S7 k7))."""
    a = fmath.fma(s[0], k[0], s[1] * k[1])
    b = fmath.fma(s[2], k[2], s[3] * k[3])
    c = a + b
    return c[0] + c[1]


def _conv(hist, xs, w):
    """The conv + SiLU outputs of one channel for the tokens whose inputs are ``xs``: ``hist`` the 3
    inputs before them, ``w`` the 4 taps (fp32 values of bf16): bf16 products, fp32 sum from +0.0 in
    tap order, acc / (1 + exp(-acc)), rounded to bf16 (returned as fp32)."""
    cols, out = list(hist) + list(xs), []
    assert len(hist) == CONV_K - 1
    for j in range(len(xs)):
        acc = _f(0.0) + bf16_round(cols[j] * w[0])
        for i in range(1, CONV_K):
            acc = acc + bf16_round(cols[j + i] * w[i])
        out.append(_bf(acc / (_f(1.0) + _exp_neg_t(acc))))
    return out


# ---------------------------------------------------------------- memory helpers
def _ld_bf(r, i, n):
    """``n`` (4 or 8) bf16 at bf16 element ``i`` of buffer ``r`` -> (fp32 values, raw i32 words).
    The values come from the words' halves: a bf16 vector with unused elements would be narrowed
    to a width the backend cannot load."""
    words = fx.Vector(bo.buffer_load(r, i, vec_width=n, dtype=T.bf16)).bitcast(fx.Int32)
    vals = []
    for p in range(n // 2):
        vals += list(bf2_f32(words[p]))
    return vals, [words[p] for p in range(n // 2)]


def _vec(words):
    return fx.Vector.from_elements(list(words), fx.Int32)


def _mstore(addr, nbytes, i, words, live):
    """Device-scope store of i32 ``words`` at word ``i`` of the ``nbytes`` region at ``addr``, dropped
    in the lanes where ``live`` is false (their offset is out of the sized buffer's range)."""
    bo.buffer_store(
        _vec(words),
        rsrc(addr, fx.Int64(nbytes)),
        live.select(fx.Int32(i), fx.Int32(OOB // 4)),
        cache_modifier=CM_DEV,
    )


def _arrive(c, u):
    """Timeline mark of a wave that is about to wait at the first barrier (``TL_WAVE`` + its
    index in the job): which wave the others wait for."""
    if c.timeline is not None and u.first is not None:
        _stamp(c, TL_WAVE + u.wl, u.first & (c.lane == 0))


def _stamp(c, point, who):
    """Timeline mark ``point`` by the thread where ``who`` holds (a stamping build only; ``who``
    None: this wave does not mark)."""
    if c.timeline is None or who is None:
        return
    at = c.timeline + fx.Int64(c.bid * (LY.TL_POINTS * 8) + point * 8)
    now = clock()
    bo.buffer_store(
        _vec([fx.Int32(now), fx.Int32(now >> 32)]),
        rsrc(at, fx.Int64(8)),
        who.select(fx.Int32(0), fx.Int32(OOB // 4)),
    )


class _Unit(Opaque):
    """A unit's coordinates (traced, wave-uniform) and addresses."""

    def __init__(self, c, layer, unit, slot):
        self.c, self.layer = c, layer
        self.r = unit // GDN_HV
        self.hv = unit - self.r * GDN_HV
        self.kh = self.hv // GQA
        self.NVL = GDN_DV // (2 * row_waves(c.R))  # rows a row-wave lane
        self.PER = self.NVL // 2  # norm lanes (4 rows each) a row wave
        self.lds = c.xs + (c.M.W0 + slot * LDS_UNIT)
        self.ldsi = c.xi + (c.M.W0 + slot * LDS_UNIT)
        self.ms = uniform(
            fx.ptr_load(c.xi + (c.M.RQ_MS + self.r))
        )  # the request's mamba slot
        self.ip = c.mb(layer, "ip")
        self.first = (
            (slot == 0) if c.timeline is not None else None
        )  # the stamping unit
        key = c.key
        ic = key.iconv
        # SGLang's deduplicated window: one bf16 row [s1, s2, x0 .. x(L-1)] a channel
        self.dedup = (ic.step, ic.window, ic.channel) == (1, 1, c.L + 2)
        assert self.dedup or (ic.window, ic.channel) == (1, 3), ic
        assert not self.dedup or c.L == 4, c.L
        self.ic = ic
        assert key.ssm_bf16, "the gfx1250 GDN core reads bf16 SSM states"
        assert c.L <= 4, c.L

    def row(self, j):
        """Verify row of the request's token j."""
        return self.r * self.c.L + j

    def row_map(self, w, p):
        """(first row, [row offset of v]) of the lane half ``p`` of row wave ``w``."""
        NVL = self.NVL
        return 2 * NVL * w + p, [2 * v for v in range(NVL)]

    def ptr_now(self, slot):
        """Pointer ``slot`` of the layer, loaded here: a scalar load LLVM otherwise issues where
        the pointer is first used, i.e. after the wait before it, and the pointer table's line is
        then fetched on the critical path."""
        return sfresh64(self.c.ptr(self.layer, slot))

    def conv_w(self):
        return rsrc(self.c.ptr(self.layer, LY.P_CONV_W))

    def conv_params(self, ch):
        """Of the lane's 4 channels ``ch .. ch + 3``: the taps [e][4] and the committed window
        [3 e + i] = s_i of channel e (fp32 values of bf16), and each channel's (s1, s2) i32 word."""
        r_w = self.conv_w()
        w0, _ = _ld_bf(r_w, ch * CONV_K, 8)
        w1, _ = _ld_bf(r_w, ch * CONV_K + 8, 8)
        wt = [(w0 if e < 2 else w1)[(e % 2) * CONV_K :][:CONV_K] for e in range(4)]
        r_s = self.conv_state()
        s0, d0 = _ld_bf(r_s, ch * 3, 8)  # channel e: s0, s1, s2 at bf16 3 e ..
        s1, d1 = _ld_bf(r_s, ch * 3 + 8, 4)
        st, d = s0 + s1, d0 + d1
        # the (s1, s2) word of each channel: bf16 3 e + 1, 3 e + 2 of the 6 words d
        spair = [
            ((d[0] >> 16) & 0xFFFF) | (d[1] << 16),
            d[2],
            ((d[3] >> 16) & 0xFFFF) | (d[4] << 16),
            d[5],
        ]
        return wt, st, spair

    def owns_key_head(self):
        """Whether this job stores the q / k conv windows of its key head (one job a head)."""
        return (self.hv % GQA) == 0

    def conv_state(self):
        return rsrc(
            self.c.ptr(self.layer, LY.P_CONV_STATE)
            + fx.Int64(self.ms) * LY.CONV_SLOT_BYTES
        )

    def store_windows(self, addr, ch, spair, sf, xbits, xf, live=None):
        """Store the conv windows of the L tokens of the 4 channels ``ch .. ch + 3`` into the
        scratch at ``addr`` (``P_ICONV``). Per channel e: ``spair[e]`` the i32 word (s1, s2) of the
        committed window and ``sf[e]`` its two fp32 values; ``xbits[e]`` / ``xf[e]``: the L inputs'
        bf16 bits (i32, zero-extended) and fp32 values. ``live`` (wave-uniform): store or not."""
        c, L = self.c, self.c.L
        nbytes = c.R * self.ic.row * 2  # the batch's rows of the scratch
        assert nbytes < OOB, nbytes
        r_ic = (
            rsrc(addr, fx.Int64(nbytes))
            if live is None
            else c.rsrc_if(addr, live, nbytes)
        )

        if self.dedup:
            # 4 channels x [s1 s2 | x0 x1 | x2 x3]: 12 contiguous words, three 16-byte stores
            words = []
            for e in range(4):
                words += [spair[e]] + [
                    xbits[e][2 * i] | (xbits[e][2 * i + 1] << 16) for i in range(L // 2)
                ]
            idx = fresh((self.r * self.ic.row + ch * self.ic.channel) // 2) & 0x3FFFFFF
            for q in range(3):
                bo.buffer_store(_vec(words[4 * q : 4 * q + 4]), r_ic, idx + 4 * q)
            return
        # dense layout [row][step][channel][3]: token j's window = inputs j - 2 .. j
        for e in range(4):
            hist = list(sf[e]) + list(xf[e])
            for j in range(L):
                base = (
                    self.r * self.ic.row + j * self.ic.step + (ch + e) * self.ic.channel
                )
                for k in range(3):
                    bo.buffer_store(
                        _f(hist[j + k]).to(fx.BFloat16),
                        r_ic,
                        base + k * self.ic.window,
                    )


# ---------------------------------------------------------------- roles
def _row_wave(c, u, w):
    """Row wave ``w`` of the job: lane (i, p) = K block 8 i .. of the NVL V rows ``u.row_map(w, p)``."""
    L, lane, layer, NVL = c.L, c.lane, u.layer, u.NVL
    first = None if u.first is None else u.first & (c.tid == 0)
    i = lane & 15
    p = lane >> 4
    row0, voff = u.row_map(w, p)
    HK2 = GDN_DK // 2  # i32 words a state row
    # i32 word of the lane's first row in a state slot / snapshot; its row v is voff[v] rows on
    lbase = (u.hv * GDN_DV + row0) * HK2 + 4 * i
    r_is = rsrc(u.ptr_now(LY.P_ISSM))
    # The snapshot stores' address: one opaque register, known to be small, + the instruction's
    # immediate (token, row): LLVM folds "base + constant" into a buffer instruction's offset
    # field only for an add it can prove does not wrap; otherwise every store gets an address
    # register of its own. A store's operands must stay in their registers until it is accepted
    # (LLVM waits on XCNT before it redefines one: the store could be replayed), so the words of
    # the last SNAP_HOLD rows are kept alive too: a wait then meets a store issued long before.
    assert c.R * c.key.issm_row // 2 < 1 << 26, c.key.issm_row
    snap0 = fresh(u.r * (c.key.issm_row // 2) + lbase) & 0x3FFFFFF  # i32 words
    # ---- state, issued before anything is waited for: NVL rows x 8 K = NVL b128 loads
    r_ssm = rsrc(c.ptr(layer, LY.P_SSM_STATE) + fx.Int64(u.ms) * SSM_SLOT_BYTES)
    raw = [
        fx.Vector(
            bo.buffer_load(r_ssm, lbase + voff[v] * HK2, vec_width=4, dtype=T.i32)
        )
        for v in range(NVL)
    ]
    # fp32 state S[v][pair]: K 8 i + 2 pair, + 1; Triton adds the load to zeros (-0.0 -> +0.0)
    S = []
    for v in range(NVL):
        f = raw[v].bitcast(fx.BFloat16).to(fx.Float32)
        S.append([_pair(f[2 * q], f[2 * q + 1]) + _f(0.0) for q in range(4)])
    _pin(s[e] for row in S for s in row for e in range(2))
    _stamp(c, TL_STATE, first)
    _arrive(c, u)
    c.barrier()  # k, q, v, decay, beta of the L tokens are in LDS
    _stamp(c, TL_B0, first)
    # ---- the gated delta rule, token by token
    held = []
    v4f = fx.Vector.make_type(4, fx.Float32)
    vrow = u.lds + (w * 2 + p) * NVL
    orow = u.ldsi + (w * 2 + p) * (NVL // 2)
    for j in range(L):
        kq = u.lds + (LDS_KQ + j * 256 + 8 * i)

        def block(off):
            a = fx.Vector(fx.ptr_load(kq + off, result_type=v4f))
            b = fx.Vector(fx.ptr_load(kq + (off + 4), result_type=v4f))
            return [
                _pair(a[0], a[1]),
                _pair(a[2], a[3]),
                _pair(b[0], b[1]),
                _pair(b[2], b[3]),
            ]

        k, q = block(0), block(128)
        decay = fx.ptr_load(u.lds + (LDS_GB + 2 * j))
        beta = fx.ptr_load(u.lds + (LDS_GB + 2 * j + 1))
        # S = fl(S decay); u = fl(fl(v - S k) beta); S = fma(k, u, S); o = S q
        ow = []
        for v in range(NVL):
            if v % 4 == 0:
                x = fx.Vector(
                    fx.ptr_load(vrow + (LDS_V + j * GDN_DV + v), result_type=v4f)
                )
                vj = [x[e] for e in range(4)]
            S[v] = [s * decay for s in S[v]]
            uu = (vj[v % 4] - _row_sum(_dot_block(S[v], k))) * beta
            up = _pair(uu, uu)
            S[v] = [fmath.fma(k[n], up, S[v][n]) for n in range(4)]
            o = _row_sum(_dot_block(S[v], q))
            if v % 2:
                ow.append(_bf_word(o_even, o))  # noqa: F821
            else:
                o_even = o  # noqa: F841
            words = [_bf_word(s[0], s[1]) for s in S[v]]
            if _NO_SNAPSHOTS:
                _pin_i32(words)
            else:
                bo.buffer_store(
                    _vec(words), r_is, snap0 + (j * SSM_STEP // 2 + voff[v] * HK2)
                )
                held.append(words)
                if len(held) > SNAP_HOLD:
                    _pin_i32(held.pop(0))
        # o of the lane's NVL rows as bf16 pair words (every lane of the row half stores the same)
        for n in range(0, NVL // 2, 4):
            fx.ptr_store(_vec(ow[n : n + 4]), orow + (LDS_O + j * (GDN_DV // 2) + n))
        _stamp(c, TL_TOKEN + j, first)
    for words in held:
        _pin_i32(words)
    c.barrier()  # o of the L tokens is in LDS
    _stamp(c, TL_B1, first)


def _conv_wave(c, u, kind, tokens, last):
    """The conv of q, k (of the unit's key head) or v (of its value head) for the request's
    ``tokens`` (consecutive): lane = channels 4 lane .. + 3. q / k: l2norm -> LDS KQ; v -> LDS V.
    The wave of the last token stores the channels' windows (q / k: the key head's first unit).
    ``kind``: "v", or the wave-uniform "this is k" of a wave that takes q or k."""
    L, lane, NVL, isv = c.L, c.lane, u.NVL, isinstance(kind, str)
    tokens = list(tokens)
    j0, n = tokens[0], len(tokens)
    assert tokens == list(range(j0, j0 + n)), tokens
    if isv:
        assert kind == "v", kind
        ch = 2 * GDN_KEY_DIM + u.hv * GDN_DV + 4 * lane
    else:
        k_at, q_at = fx.Int32(GDN_KEY_DIM), fx.Int32(0)
        ch = kind.select(k_at, q_at) + u.kh * GDN_DK + 4 * lane
    p_win = u.ptr_now(LY.P_ICONV) if last else None
    wt, st, spair = u.conv_params(ch)
    # the tokens' inputs, and the up to 3 inputs before them that their windows reach back to
    need = list(range(max(j0 - 3, 0), j0 + n))
    xw = dict(
        zip(need, c.poll([(u.ip, u.row(j) * IP_PAIRS + ch // 2, 2) for j in need]))
    )
    if isv and last:
        _stamp(c, TL_POLLED, None if u.first is None else u.first & (lane == 0))
    y, xf, xbits = [], [], []
    for e in range(4):
        f, b = {}, {}
        for j in need:
            word = xw[j][e // 2]
            lo, hi = bf2_f32(word)
            f[j] = hi if e % 2 else lo
            b[j] = (word >> 16) & 0xFFFF if e % 2 else word & 0xFFFF
        # the window columns before token j0: committed inputs, then earlier tokens of the step
        hist = (st[3 * e : 3 * e + 3] + [f[j] for j in need if j < j0])[-3:]
        y.append(_conv(hist, [f[j] for j in tokens], wt[e]))
        xf.append(f)
        xbits.append(b)
    for i, j in enumerate(tokens):
        e4 = [y[e][i] for e in range(4)]
        if isv:
            # rows 4 lane + e -> row-wave lane order: (e0, e2) and (e1, e3) are neighbours there
            at = (lane // u.PER) * 2 * NVL + 2 * (lane % u.PER)
            at = u.lds + (LDS_V + j * GDN_DV + at)
            fx.ptr_store(fx.Vector.from_elements([e4[0], e4[2]], fx.Float32), at)
            fx.ptr_store(fx.Vector.from_elements([e4[1], e4[3]], fx.Float32), at + NVL)
            continue
        rn = _f(1.0) / _sqrt(_wave_sum(_sumsq4(e4)) + L2_EPS)
        scale = kind.select(_f(1.0), _f(SCALE))  # (times 1.0 is exact)
        fx.ptr_store(
            fx.Vector.from_elements([(x * rn) * scale for x in e4], fx.Float32),
            u.lds
            + (LDS_KQ + j * 256 + kind.select(fx.Int32(0), fx.Int32(128)) + 4 * lane),
        )
    if last and u.first is not None:
        who = u.first & (lane == 0)
        _stamp(c, TL_CONV if isv else TL_KQ, who if isv else who & kind)
    if last:
        # after everything the row waves wait for: no register of these stores is redefined
        assert need[0] == 0 and j0 + n == L, (tokens, L)
        u.store_windows(
            p_win,
            ch,
            spair,
            [st[3 * e + 1 : 3 * e + 3] for e in range(4)],
            [[xbits[e][j] for j in range(L)] for e in range(4)],
            [[xf[e][j] for j in range(L)] for e in range(4)],
            live=None if isv else u.owns_key_head(),
        )
    _arrive(c, u)
    _idle(c)


def _out_wave(c, u, tokens, last):
    """The gates, z and, after the recurrence, the gated RMS norm and the outputs of the
    request's ``tokens`` (ints or wave-uniform), one after the other: lane = norm lane, V rows 4
    lane .. ``last``: whether they include the last token (a stamping build's marks)."""
    lane, layer, hv, NVL = c.lane, u.layer, u.hv, u.NVL
    mark = None if u.first is None else u.first & (lane == 0) & last
    toks = list(tokens)
    jg = toks[0] + lane % len(toks) if len(toks) > 1 else toks[0]  # the lane's gate
    gbase = u.row(jg) * IP_PAIRS
    zc = GDN_CONV_DIM + hv * GDN_DV + 4 * lane
    # the weights first: their loads are in flight while the inputs are waited for
    nw, _ = _ld_bf(rsrc(u.ptr_now(LY.P_NORM_W)), 4 * lane, 4)
    a_log = _f(
        bo.buffer_load(rsrc(u.ptr_now(LY.P_NEG_A)), hv, vec_width=1, dtype=T.f32)
    )
    dt = _f(
        fx.BFloat16(
            bo.buffer_load(rsrc(u.ptr_now(LY.P_DT_BIAS)), hv, vec_width=1, dtype=T.bf16)
        )
    )
    og, amax = c.mb(layer, "og"), c.mb(layer, "og_amax")
    S = c.S
    quarter = lane >> 3  # of the wave: a store instruction's lanes
    lead = (
        lane & 7
    ) == 0  # the lane that stores the maximum of its 8 norm lanes (32 rows)
    got = c.poll(
        [(u.ip, u.row(j) * IP_PAIRS + zc // 2, 2) for j in toks]
        + [
            (u.ip, gbase + (GDN_QKVZ + hv) // 2, 1),
            (u.ip, gbase + (GDN_QKVZ + GDN_HV + hv) // 2, 1),
        ]
    )
    zw, bw, aw = got[: len(toks)], got[-2], got[-1]
    # ---- decay = exp(-exp(A_log) softplus(a + dt_bias)), beta = sigmoid(b)
    odd = (hv & 1) == 1
    b = odd.select(*bf2_f32(bw[0])[::-1])
    a = odd.select(*bf2_f32(aw[0])[::-1])
    x = a + dt
    sp = (x <= 20.0).select(_log_t(_exp_t(x) + 1.0), x)
    g = sp * (-_exp_t(a_log))
    fx.ptr_store(_exp_t(g), u.lds + (LDS_GB + 2 * jg))
    fx.ptr_store(_f(1.0) / (_f(1.0) + _exp_neg_t(b)), u.lds + (LDS_GB + 2 * jg + 1))
    _stamp(c, TL_GATE, mark)
    # ---- sigmoid(z), before the barrier, so that no helper computes during the recurrence (this
    # wave is seldom the one the barrier waits for; measured neutral against computing it after)
    sig = []
    for n in range(len(toks)):
        zs = list(bf2_f32(zw[n][0])) + list(bf2_f32(zw[n][1]))
        sig.append([_sigmoid_t(z) for z in zs])
    _pin(s for row in sig for s in row)
    _arrive(c, u)
    c.barrier()
    c.barrier()
    # ---- og = bf16(((o rstd) w) sigmoid(z)), rstd = rsq(sum o^2 / 128 + eps), and the partials
    oat = u.ldsi + ((lane // u.PER) * NVL + lane % u.PER)
    stores = []
    for n, j in enumerate(toks):
        t = u.row(j)
        part = t * CORE_TASKS + hv * SPLIT  # the (row, head)'s 4 maxima
        # rows 4 lane + e: (e0, e2) and (e1, e3) are the two halves of one word each
        w0 = fx.ptr_load(oat + (LDS_O + j * (GDN_DV // 2)))
        w1 = fx.ptr_load(oat + (LDS_O + j * (GDN_DV // 2) + NVL // 2))
        (x0, x2), (x1, x3) = bf2_f32(w0), bf2_f32(w1)
        x = [x0, x1, x2, x3]
        tot = _norm_sum(c, x)
        rstd = hw_rsq(fmath.fma(tot, _f(1.0 / GDN_DV), _f(EPS)))
        y = [((x[e] * rstd) * nw[e]) * sig[n][e] for e in range(4)]
        words = [_bf_word(y[0], y[1]), _bf_word(y[2], y[3])]
        m = None
        if not LY.og_codes(c.key):  # (``_out_codes`` takes the head's max)
            ay = [fmath.absf(v) for wd in words for v in bf2_f32(wd)]
            m = fx.max(fx.max(ay[0], ay[1]), fx.max(ay[2], ay[3]))
            for k in (4, 2, 1):
                m = _xor_max(m, k)
        pair = t * OG_PAIRS + (hv * GDN_DV + 4 * lane) // 2
        stores.append((pair, part + quarter, words, m))
    _stamp(c, TL_OCOMP, mark)
    if LY.og_codes(c.key):
        _out_codes(c, u, og, amax, [(u.row(j), s[2]) for j, s in zip(toks, stores)])
        _stamp(c, TL_OUT, mark)
        return
    # the stores last, every operand in its own register: none waits for an earlier one
    for pair, part, words, m in stores:
        # 2 pairs a lane, a quarter of the wave an instruction (8 lanes x 16 B)
        for qt in range(4):
            _mstore(
                og,
                S * OG_PAIRS * 8,
                pair * 2,
                [words[0], c.tag, words[1], c.tag],
                quarter == qt,
            )
    for pair, part, words, m in stores:
        _mstore(amax, S * CORE_TASKS * 8, part * 2, [m.bitcast(fx.Int32), c.tag], lead)
    _stamp(c, TL_OUT, mark)


def _out_codes(c, u, og, amax, rows):
    """``og`` as FP8 codes (``layout.og_codes``): ``rows`` = [(row t, the lane's two bf16 pair
    words: elements hv * 128 + 4 lane ..)] of this wave's tokens. The scale of a row takes
    its 48 heads' maxima, which 48 CTAs hold: every wave publishes the maxima of ALL its
    rows first and only then waits for the other heads' (no wave waits before it has
    published, so the wait cannot deadlock). The code is that of ``per_token_group_quant_fp8``
    on the bf16 values; no clamp, as every |v| is at most the row's max."""
    lane, hv, S = c.lane, u.hv, c.S
    for t, words in rows:
        m = wave_umax(fx.max(bf16_mag(words[0]), bf16_mag(words[1]))) << 16
        _mstore(amax, S * GDN_HV * 8, (t * GDN_HV + hv) * 2, [m, c.tag], lane == 0)
    # partial q = lane + 32 i: head q % 48 of the wave's row q // 48
    np = len(rows) * GDN_HV
    specs, of = [], []
    for i in range(-(-np // LY.LANES)):
        q = lane + i * LY.LANES
        ok = q < np
        n = fx.min(q // GDN_HV, len(rows) - 1)
        t = rows[0][0] + n if len(rows) > 1 else rows[0][0]  # (consecutive tokens)
        specs.append((amax, t * GDN_HV + q % GDN_HV, 1, ok))
        of.append(n)
    got = c.poll(specs)
    out = []
    for n, (t, words) in enumerate(rows):
        m = fx.Int32(0)
        for k, w in zip(of, got):
            m = fx.max(m, (k == n).select(w[0], fx.Int32(0)))
        scale, inv = fp8_scale(wave_umax(m).bitcast(fx.Float32))
        code = fp8_quant4([v for w in words for v in bf2_f32(w)], inv, clamp=False)
        out.append((t, code, scale))
    for t, code, scale in out:
        for half in range(2):  # 16 lanes x 8 B an instruction
            _mstore(
                og,
                S * OG_PAIRS * 8,
                LY.og_code(t, hv * (GDN_DV // 4) + lane) * 2,
                [code, c.tag],
                (lane >> 4) == half,
            )
        at = LY.og_scale(S, t) * 2
        word = scale.bitcast(fx.Int32)
        _mstore(og, S * OG_PAIRS * 8, at, [word, c.tag], (hv == 0) & (lane == 0))


def norm_wide(S: int) -> bool:
    """SGLang's gated norm kernel takes ``next_pow2(ceil(48 S / (2 x 256 CUs)))`` rows a program; from
    2 rows on (S >= 12) its lanes hold 8 elements of a row, not 4, and the sum's tree differs."""
    return GDN_HV * S > 2 * BLOCKS


def _norm_sum(c, x):
    """sum o^2 over the head's 128 rows, in the tree SGLang's norm kernel uses at this batch.
    x = the lane's 4 rows."""
    if not norm_wide(c.S):
        return _wave_sum(_sumsq4(x))  # 4 a lane, the row of 16 lanes, the two rows
    # 8 a lane x 16 lanes there: lanes 2 b, 2 b + 1 here are its lane b, whose in-lane sum is
    # (fma(e0,e0,e2^2) + fma(e4,e4,e6^2)) + (fma(e1,e1,e3^2) + fma(e5,e5,e7^2)); then xor 8, 4, 2, 1
    t0 = _xor_add(fmath.fma(x[0], x[0], x[2] * x[2]), 1)
    t1 = _xor_add(fmath.fma(x[1], x[1], x[3] * x[3]), 1)
    s = xred(t0 + t1, 16, lambda a, b: a + b)
    for k in (8, 4, 2):
        s = _xor_add(s, k)
    return s


def _idle(c):
    """The stage's two barriers, for a wave with nothing (more) to do."""
    c.barrier()
    c.barrier()


def unit_roles(upc: int, L: int) -> list:
    """[(first role wave, waves, role(c, u, w))] of a job's ``16 / upc`` waves (module docstring)."""
    half = (
        [list(range(L))] if upc == 2 else [list(range(L // 2)), list(range(L // 2, L))]
    )
    nt, nh = len(half[0]), len(half)

    def qk(ts):
        return lambda c, u, w: _conv_wave(c, u, w == 1, ts, ts[-1] == L - 1)

    def v(ts):
        return lambda c, u, w: _conv_wave(c, u, "v", ts, ts[-1] == L - 1)

    def out(c, u, w):
        toks = half[0] if nh == 1 else [w * nt + i for i in range(nt)]
        _out_wave(c, u, toks, w == nh - 1)

    roles = [(WAVES // upc // 2, _row_wave)] + [(2, qk(ts)) for ts in half]
    roles += [(1, v(ts)) for ts in half] + [(nh, out)]
    res, w0 = [], 0
    for n, role in roles:
        res.append((w0, n, role))
        w0 += n
    assert w0 == WAVES // upc, (upc, w0)
    return res


@flyc.jit
def stage_core(c, layer, base=0, mode="bid"):
    """The GDN core of ``layer`` (module docstring). Its tasks ``0 .. core_ctas(R) - 1`` run on the
    CTAs ``c.placed(base, mode)`` names; the stage's LDS is ``lds_words(R)`` words at ``c.M.W0``."""
    R = c.R
    upc = units_per_cta(R)
    assert lds_words(R) <= c.M.WORK_WORDS, (R, c.M.WORK_WORDS)
    assert upc == 2 or c.L % 2 == 0, c.L
    rw = WAVES // upc  # waves a job
    slot = c.wave // rw
    wl = c.wave - slot * rw
    job = c.placed(base, mode) * upc + slot  # = its unit
    live = job < GDN_HV * R
    u = _Unit(c, layer, fx.min(job, GDN_HV * R - 1), slot)
    u.wl = wl  # the wave's index in the job
    # the helper waves' code first (module docstring)
    for w0, n, role in unit_roles(upc, c.L)[::-1]:
        if live & (wl >= w0) & (wl < w0 + n):
            role(c, u, wl - w0)
    if job >= GDN_HV * R:
        _idle(c)
