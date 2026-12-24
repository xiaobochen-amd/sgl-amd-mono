# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""QSA sparse attention of the Qwen3.8-Flash-Next gfx1250 monokernel: ``stage_qsa_attn``
(scores and chunk softmax) and ``stage_qsa_merge`` (P V, log-sum-exp merge, output gate).

What SGLang computes (``sparse_gqa_decode_splitk_triton`` + ``fused_sigmoid_mul``), per
row t (request r, position pos, seq = pos + 1) and q head hq (KV head hq // 12)::

    qs  = bf16(q * (1 / 16) * fl32(1.4426950408))            the scaled query
    s_i = qs . K[i]   (fp32)        over the row's tokens: 4 tokens of every selected block
                                    (block < seq // 4) and the tail 4 (seq // 4) .. pos
    o   = sum_i bf16(2^(s_i - m)) V[i] / sum_i 2^(s_i - m)    m: the max of a 64-token tile
    og  = bf16(bf16(o) * sigmoid(gate))

a split softmax: every tile's (sum bf16(p) V, max, sum p) partial, merged by log-sum-exp.
The two stages compute the same sums with the split turned around, so that the only
hand-off between them is P (bf16, 2 B a (head, token)) instead of the chunk partials of
o (fp32 pairs, 8 B a (head, dim) and chunk):

* ``stage_qsa_attn``, task (row, chunk c of 64 block tokens): 8 waves = (KV head, 16-token
  tile). ``S^T = K Q^T`` with K as the WMMA A operand straight from the KV pool (64-bit
  addresses, no staging) and the scaled Q rows from LDS; the softmax over the chunk
  (max exchanged through LDS); P leaves as plain bf16 words released by the chunk's
  (m, l) fp32 pairs (``part`` region).
* ``stage_qsa_merge``, task (row, KV head, 16 dims): the 16 waves split the row's 2048
  block tokens (128 a wave = two chunks). V^T is the WMMA B operand straight from the KV
  pool through ``global_load_tr16_b128`` (a per-lane gather of 16 B runs that lands
  transposed: lane (n, h) gets column n of rows 8 h .. 8 h + 7), issued as soon as ``sel``
  is there; ``O = P V`` per chunk, scaled by ``2^(m_c - ref)``; the waves' partials meet
  in LDS, where 8 waves sum them, divide, apply the gate and publish ``og`` and the
  task's max |og| (``og_amax``: 32 producers a row, ``OG_AMAX_PARTS``). With
  ``layout.og_codes`` they publish their max first, wait for the row's 32 and publish
  ``og`` as FP8 codes (``_merge_codes``).
* The row's local tokens (its tail and the tokens of this step, at most ``NLOC``) are one
  more chunk that every merge task computes itself (a 16 x 16 tile; K from ``kvnew`` for
  this step's tokens, never from the pool, which the prep stage's stores may not have
  reached): a block token at a position >= the request's first verify position is masked
  in the block chunks and attended here, if its block (the only one that can hold such
  tokens, ``pos0 // 4``) is in the row's selection.

* An FP8 K / V cache (``key.kv_fp8``): a row is read as its E4M3 bytes (half the loads for K,
  ``global_load_tr8_b64`` for V) and converted to bf16 in registers, exactly, as SGLang converts
  it before its dot products; the arithmetic is the same.

Numerics: not bitwise SGLang's. Scores are WMMA sums of exact bf16 products (fp32, another
order than Triton's dot); p is rounded to bf16 as in SGLang, relative to the chunk's max
(SGLang: the tile's running max inside a split); both sides therefore differ from the
exact softmax by at most ``2^-8 sum p |v| / sum p`` a rounding (see the kernel test).

Placement (die-aware, ``attn_task_cta`` / ``merge_task_cta`` are the host mirrors): a
row's 32 score tasks and 32 merge tasks sit on one cache die (a hand-off within a die
takes less than half of one across). S <= 4: every die holds two rows, the score tasks on its
slots [0, 64) and the merge tasks on [64, 128), so both run at once on all 256 CTAs.
S > 4: every CTA takes a score task and a merge task of one row, in rounds of 8 rows, as
one fused task (``_fused_task``: the merge task stages, takes its selection and loads V
under the score task), run by ``stage_qsa_attn``; ``stage_qsa_merge`` then does nothing.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_raw
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    fresh,
    global_load,
    hw_exp2,
    rsrc,
    uniform,
    wave_max,
    wave_umax,
    wmma_bf16,
    xshfl,
)
from sgl_amd_mono.common.plan import THREADS, WAVES, kernel_sources
from sgl_amd_mono.common.sync import _spin

from .. import layout as LY
from ..base import fp8_bf16x8, fp8_quant4, fp8_scale

SOURCES = kernel_sources(__name__)

# ---------------------------------------------------------------- geometry
QH, KVH, HD = 24, 2, 256  # q heads, KV heads, head dim
HPK = QH // KVH  # q heads a KV head: one WMMA tile of 16 rows, 4 unused
CHUNK = LY.ATT_CHUNK  # 64 block tokens a score task
NCHUNK = 2048 // CHUNK  # 32 score tasks a row
TILE = 16  # tokens a WMMA tile
NLOC = 8  # local token slots of a row (tail + this step's tokens: at most max(L, 3))
DTILES = HD // 16  # 16 dim tiles a KV head: the merge tasks of a (row, KV head)
MERGE_TASKS = KVH * DTILES  # 32 a row
OG_AMAX_PARTS = MERGE_TASKS  # og_amax pairs a row: pair t * OG_AMAX_PARTS + task
QS = LY.act_stride(
    HD
)  # LDS pitch (words) of a [..][256] bf16 row: conflict-free 32 B reads
# SGLang: (q * scale) * 1.4426950408 in fp32 (scale = 1 / 16: exact), then bf16
Q_SCALE = 1.4426950216293335 / 16.0
NEG = -3.0e38  # the max of a chunk with no visible token
NEG_HALF = -1.5e38
LOG2E = 1.4426950408889634

# ---- the ``part`` region, private to the two stages (int32 words; ``layout`` sizes it for gfx950's
# 33 x (24 x 256 + 48) fp32 pairs a row, of which this uses 7 %). Row t's block of PART_ROW words:
#   P   word (c * QH + hq) * P_HEAD + i          bf16 (p[2 i], p[2 i + 1]) of chunk c, head hq: plain
#                                                words, released by the chunk's (m, l) pairs
#   ML  word P_WORDS + (c * QH + hq) * 4 ..      two tagged pairs: fp32 m (the chunk's max, NEG when no
#                                                token of the chunk is attended), fp32 l (sum p)
# A row's P words only ever hold P (finite), whatever the launch's row count.
P_HEAD = CHUNK // 2  # 32 words a (chunk, head)
P_WORDS = NCHUNK * QH * P_HEAD  # 24576 words a row
PART_ROW = P_WORDS + NCHUNK * QH * 4
assert PART_ROW <= 2 * LY.ATT_TASKS * LY.PART_STRIDE

# ---- LDS (word offsets from ``c.M.W0``)
A_CNT = 0  # [1] the row's selection count once wave 0 has it (-1 before)
A_Q = 4  # [24][QS] the row's scaled q rows (a merge task alone: the KV head's 12)
A_MX = A_Q + QH * QS  # score task: [8 units][16 heads] tile max, then the tile's sum p
A_LT = A_MX + 8 * 16
A_ATT_END = A_LT + 8 * 16
NCH = NCHUNK + 1  # the row's chunks: the 32 block chunks and the local one


def _merge_lds(fused: bool) -> SimpleNamespace:
    """A merge task's LDS areas. Alone in its CTA (S <= 4) they start behind its own 12 q rows
    (and alias a score task's areas); ``fused`` with the score task of its CTA (S > 4) they
    sit behind that task's."""
    a = SimpleNamespace()
    # [NLOC + 1][QS] local K rows (row NLOC: zeros)
    a.KL = A_ATT_END if fused else A_Q + HPK * QS
    a.VT = a.KL + (NLOC + 1) * QS  # [16 dims][NLOC] bf16: local V^T
    a.FLG = a.VT + 16 * (
        NLOC // 2
    )  # [16 waves] the wave saw the in-step block selected
    a.GT = a.FLG + 16  # [32 lanes][8] sigmoid(gate) of the task's outputs
    # [16 waves][32 slots][4]: KV slot of (block slot, token) of the wave's tokens
    a.WL = a.GT + 32 * 8
    a.ML = (
        a.WL + WAVES * 128
    )  # [NCH][2][16 heads]: a chunk's max m and its sum p by head
    a.TOP = (
        a.ML + NCH * 32
    )  # [2][16 heads]: the row's max over the chunks, the merged sum p
    a.AMX = a.TOP + 32  # [8 waves] max |og| of the wave's outputs
    # [16 waves + local][32 lanes][8] fp32: a lane's O partial (head 8 h + v, dim n)
    a.PART = a.AMX + 16
    a.END = a.PART + (WAVES + 1) * 32 * 8
    return a


A_END = _merge_lds(True).END

# hook(c, k) points: score task 0 before the wait for sel, 1 end, 2 scores done, 3 chunk max known, 4 P
# issued; merge task 0 before the wait for sel, 1 V issued, 2 (m, l) there, 3 the row's max known, 4 end,
# 5 partial stored, 6 partials met, 7 og computed
TL_ATT, TL_MRG = 8, 16


# ---------------------------------------------------------------- task maps
def rounds(S: int) -> int:
    """Rounds of (score task, merge task) a CTA runs: 8 rows a round."""
    return 1 if S <= 4 else -(-((S + 1) // 2) // 4)


def _row_slot(S: int, t: int):
    """(die, group of 32 die slots, round) of row t's score tasks; its merge tasks sit in
    group + 2 of the same die (S <= 4) or in the same group (S > 4)."""
    return t % 2, (t // 2) % 4, 0 if S <= 4 else (t // 2) // 4


def attn_task_cta(S: int, t: int, ck: int) -> int:
    """The CTA of score task (row t, chunk ck) (host mirror of ``_attn_task_of``)."""
    die, g, _ = _row_slot(S, t)
    return LY.slot_cta(die * LY.DIE_CTAS + g * 32 + ck)


def merge_task_cta(S: int, t: int, pk: int) -> int:
    """The CTA of merge task (row t, pk = KV head * 16 + dim tile)."""
    die, g, _ = _row_slot(S, t)
    return LY.slot_cta(die * LY.DIE_CTAS + (g + 2 if S <= 4 else g) * 32 + pk)


def _attn_task_of(c, rho):
    """(live, row, chunk) of this CTA's score task in round ``rho``."""
    u = c.dslot & (LY.DIE_CTAS - 1)
    g, idx = u >> 5, u & 31
    if c.S <= 4:
        t = 2 * g + c.die
        return (g < 2) & (t < c.S), t, idx
    t = 2 * (4 * rho + g) + c.die
    return t < c.S, t, idx


def _merge_task_of(c, rho):
    """(live, row, KV head * 16 + dim tile) of this CTA's merge task in round ``rho``."""
    u = c.dslot & (LY.DIE_CTAS - 1)
    g, idx = u >> 5, u & 31
    if c.S <= 4:
        t = 2 * (g - 2) + c.die
        return (g >= 2) & (t < c.S), t, idx
    t = 2 * (4 * rho + g) + c.die
    return t < c.S, t, idx


# ---------------------------------------------------------------- device helpers
def _i32(v):
    return v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)


def _pin(vals):
    """A fake use of fp32 values with a memory clobber: what produced them stays before it and
    later LDS / global loads are not hoisted above it (bounds the registers in flight)."""
    for i in range(0, len(vals), 8):
        part = vals[i : i + 8]
        llvm.InlineAsmOp(
            None,
            [as_ir_value(fx.Float32(v)) for v in part],
            "",
            ",".join(["v"] * len(part)) + ",~{memory}",
            has_side_effects=True,
        )


def _ld8(p):
    """8 fp32 at an LDS pointer (two 16 B loads)."""
    return _cat(fx.ptr_load(p, result_type=fx.Vector.make_type(4, fx.Float32)), fx.ptr_load(p + 4, result_type=fx.Vector.make_type(4, fx.Float32)))  # fmt: skip


def _cat(a, b):
    a = fx.Vector(a)
    return a.shuffle(fx.Vector(b), list(range(2 * len(a))))


def _lds16(c, off):
    """The 32 B (16 bf16) at LDS word ``off`` of the stage area: a WMMA operand."""
    p = c.xs + (c.M.W0 + off)
    lo = fx.ptr_load(p, result_type=c.v4f)
    hi = fx.ptr_load(p + 4, result_type=c.v4f)
    return _cat(lo, hi).bitcast(fx.BFloat16)


def _tr16(addr):
    """``global_load_tr16_b128`` at the per-lane 64-bit address ``addr``: the lane's 16 B
    (8 bf16 of a row) land transposed inside its group of 8 lanes (out[8 g + i][j] =
    in[8 g + j][i]). With lane l at (row 8 (l // 16) + l % 8, first column 8 ((l % 16) // 8))
    of a 16 x 16 tile, lane (n, h) holds column n of rows 8 h .. 8 h + 7: half a WMMA B
    operand whose K are the rows."""
    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(addr).ir_value())
    return fx.Vector(
        rocdl_raw.global_load_tr_b128(T.vec(8, T.bf16), p), (8,), fx.BFloat16
    )


def _tr8(addr):
    """``global_load_tr8_b64`` at the per-lane address ``addr``: the lane's 8 B (8 FP8 codes of
    a row) land transposed -> 8 codes as two words. Its groups are not ``_tr16``'s: the 8 lanes
    that exchange are {b .. b + 3, b + 8 .. b + 11}. ``_tr_place`` gives the addresses for which
    lane (n, h) holds column n of rows 8 h .. 8 h + 7, as with ``_tr16``."""
    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(addr).ir_value())
    return fx.Vector(rocdl_raw.global_load_tr_b64(T.vec(2, T.i32), p), (2,), fx.Int32)


def _tr_place(c, fp8):
    """(row, first column / 8) of a 16 x 16 tile that this lane loads for ``_tr8`` (``fp8``) or
    ``_tr16``, so that lane (n, h) gets column n of rows 8 h .. 8 h + 7."""
    if fp8:
        return 8 * c.h + (c.m // 8) * 4 + c.m % 4, (c.m // 4) % 2
    return 8 * c.h + c.lane % 8, c.m // 8


def _kv_row(c, layer, slot, loc, off):
    """64-bit address of a KV row (pool slot ``loc``, Int32) + ``off`` bytes (Int32)."""
    row = KVH * HD * LY.kv_bytes(c.key)
    return c.ptr(layer, slot) + fx.Int64(loc) * row + fx.Int64(off)


def _kv_quad(w):
    """4 FP8 codes (a word) as 2 bf16 pair words, exact."""
    return fp8_bf16x8(w, 0).bitcast(fx.Int32)


def _load_k16(c, krow, n):
    """The lane's 16 elements 32 i .. of the KV row address ``krow``, i < n, issued (``_k16``
    makes the operand once they are needed): one 16 B load each from FP8, two from bf16."""
    per = LY.kv_bytes(c.key)
    kw = [
        fx.Vector(global_load(krow + fx.Int64(32 * per * (i // per) + 16 * (i % per)), 4))
        for i in range(per * n)
    ]  # fmt: skip
    return [kw[per * i : per * i + per] for i in range(n)]


def _k16(got):
    """One operand of ``_load_k16`` as 16 bf16 (FP8 codes: converted, exact)."""
    if len(got) == 2:
        return _cat(*got).bitcast(fx.BFloat16)
    w = got[0]
    return _cat(fp8_bf16x8(w[0], w[1]), fp8_bf16x8(w[2], w[3]))


def _v8(got):
    """8 bf16 of a V load of ``_merge_v`` (FP8 codes: converted, exact)."""
    return fp8_bf16x8(got[0], got[1]) if len(got) == 2 else got


def _row_scalars(c, t):
    """(request pool index, first verify position of the request, this row's position):
    wave-uniform values of row t from the launch tables."""
    r = t // c.L
    pos0 = uniform(fx.ptr_load(c.xi + (c.M.RQ_P0 + r)))
    req = uniform(fx.ptr_load(c.xi + (c.M.RQ_REQ + r)))
    return req, pos0, pos0 + t % c.L


def reuses_mtp_selection(c) -> bool:
    """A draft decode launch (one row a request) under SGLang's MTP index sharing: the rows attend
    the draft extend's captured selection (token indices in SGLang's shared buffer, ``G_MTP_INDICES``
    rows of ``mtp_index_stride`` int32: ``LY.MTP_INDEX_WIDTH`` frozen entries, -1 padded) and the
    positions drafted since (``G_MTP_CAPTURED_LEN`` .. the row's), and there is no ``sel``."""
    return c.key.mtp_index_stride != 0 and c.L == 1


def _mtp_row(c, req):
    return rsrc(c.gptr(LY.G_MTP_INDICES) + fx.Int64(req) * (c.key.mtp_index_stride * 4))


def _local_tokens(c, req, pos0, pos):
    """The row's NLOC local token slots: (``tok_of(i)`` -> position of slot i (i traced or int),
    bit mask of the slots that exist, bit mask of those attended whatever the selection); all
    wave-uniform. Block selection: positions ``min(pos0, tail) .. pos`` (the tail always, this
    step's earlier tokens if their block is selected). Reused selection: the frozen list's entries
    2048.. (the captured row's tail) and the positions drafted since the capture."""
    if reuses_mtp_selection(c):
        tw = c.key.mtp_index_stride - LY.MTP_INDEX_WIDTH
        nf = LY.MTP_INDEX_WIDTH - NCHUNK * CHUNK
        assert 0 <= tw and nf + tw <= NLOC, (tw, nf)
        idx = _mtp_row(c, req)
        cap = uniform(
            bo.buffer_load(
                rsrc(c.gptr(LY.G_MTP_CAPTURED_LEN)), req, vec_width=1, dtype=T.i32
            )
        )
        toks = [
            uniform(
                bo.buffer_load(
                    idx, fx.Int32(NCHUNK * CHUNK + j), vec_width=1, dtype=T.i32
                )
            )
            for j in range(nf)
        ]
        toks += [cap + j for j in range(tw)]
        bits = fx.Int32(0)
        for i in range(len(toks)):
            bits = bits | ((toks[i] >= 0) & (toks[i] <= pos)).select(
                fx.Int32(1 << i), fx.Int32(0)
            )

        def tok_of(i):
            r = toks[0]
            for j in range(1, len(toks)):
                r = (fx.Int32(i) == j).select(toks[j], r)
            return r

        return tok_of, bits, bits
    tail0 = ((pos + 1) // 4) * 4
    lo = fx.min(pos0, tail0)
    ex, al = fx.Int32(0), fx.Int32(0)
    for i in range(NLOC):
        ex = ex | (lo + i <= pos).select(fx.Int32(1 << i), fx.Int32(0))
        al = al | ((lo + i <= pos) & (lo + i >= tail0)).select(
            fx.Int32(1 << i), fx.Int32(0)
        )
    return (lambda i: lo + i), ex, al


def _scale_q(w):
    """A polled q word (two bf16) -> the word of the two scaled, re-rounded bf16."""
    lo, hi = bf2_f32(w)
    return bf16_pair(lo * Q_SCALE, hi * Q_SCALE)


@flyc.jit
def _poll_sel(c, sel, t, slots):
    """(count, [block, KV slot of the block's first token] x the lane's selection slots
    ``slots``) of row t: the lane's (block, loc) pairs and the row's count in one wait; a
    slot past the count is not waited for. Only wave 0 polls the count pair (a line that
    thousands of waves poll answers in microseconds) and hands it to the CTA's other waves
    through LDS word A_CNT, which they read in their poll loop (-1: not there yet; reset
    before the barrier that precedes the call)."""
    tag = c.tag
    r = rsrc(sel)
    row = t * (LY.SEL_STRIDE * 2)
    cntp = c.xi + (c.M.W0 + A_CNT)
    ns = len(slots)

    def load_ents():
        out = []
        for s in slots:
            e = fx.Vector(
                bo.buffer_load(
                    r, row + s * 4, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            out += [e[0], e[1], e[2], e[3]]
        return out

    def stale(v, o, n):
        p = (slots[0] < n) & ((v[o + 1] != tag) | (v[o + 3] != tag))
        for i in range_constexpr(1, ns):
            p = p | (
                (slots[i] < n) & ((v[o + 4 * i + 1] != tag) | (v[o + 4 * i + 3] != tag))
            )
        return p

    n = fx.Int32(0)
    ev = fx.Vector.filled(2 * ns, 0, fx.Int32)
    if c.wave == 0:

        def load0():
            # every lane loads the count pair (one line a wave): a lane that leaves the wait
            # early must not change what the others see
            cnt = fx.Vector(
                bo.buffer_load(
                    r,
                    fx.Int32(row + 2048),
                    vec_width=2,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            return fx.Vector.from_elements([cnt[0], cnt[1]] + load_ents(), fx.Int32)

        v = _spin(load0, lambda v: (v[1] != tag) | stale(v, 2, v[0]))
        if c.lane == 0:
            fx.ptr_store(v[0], cntp)
        n = v[0]
        ev = fx.Vector.from_elements(
            [v[2 + 4 * i + 2 * j] for i in range(ns) for j in range(2)], fx.Int32
        )
    else:

        def load_ent():
            return fx.Vector.from_elements(load_ents(), fx.Int32)

        def load_cnt():
            return fx.Vector.from_elements([fx.ptr_load(cntp)], fx.Int32)

        # the slots' pairs go out first; the count comes through LDS (a tight wait), and the
        # pairs are most often there by then
        ent0 = load_ent()
        n = _spin(load_cnt, lambda v: v[0] < 0)[0]
        v = _spin(load_ent, lambda v: stale(v, 0, n), first=ent0)
        ev = fx.Vector.from_elements(
            [v[4 * i + 2 * j] for i in range(ns) for j in range(2)], fx.Int32
        )
    return n, ev


def _row(c, t):
    """Row t's wave-uniform scalars and local token slots (``_local_tokens``)."""
    req, pos0, pos = _row_scalars(c, t)
    tok_of, exbits, albits = _local_tokens(c, req, pos0, pos)
    return SimpleNamespace(
        t=t, req=req, pos0=pos0, pos=pos, tok_of=tok_of, exbits=exbits, albits=albits
    )


# ---------------------------------------------------------------- the score task
def _attn_slot(c, ck):
    """The selection slot of a score lane: block m // 4 of tile wave % 4 of chunk ck."""
    return ck * (CHUNK // 4) + (c.wave % 4) * 4 + c.m // 4


def _merge_slot(c):
    """The selection slot of a merge lane: 32 a wave."""
    return c.wave * 32 + c.lane


@flyc.jit
def _attn_q(c, layer, t):
    """The row's 24 q rows, scaled and re-rounded, -> LDS (3072 pairs: 3 two-pair polls a
    thread); the selection count's LDS word is reset."""
    xs, W0, tid = c.xs, c.M.W0, c.tid
    qmb = c.mb(layer, "q")
    cps = [tid + i * THREADS for i in range(3)]
    got = c.poll([(qmb, t * (QH * HD // 2) + 2 * cp, 2) for cp in cps])
    for i in range_constexpr(3):
        w = 2 * cps[i]
        words = fx.Vector.from_elements(
            [_scale_q(got[i][0]), _scale_q(got[i][1])], fx.Float32
        )
        fx.ptr_store(words, xs + (W0 + A_Q + (w // (HD // 2)) * QS + w % (HD // 2)))
    if tid == 0:
        fx.ptr_store(fx.Int32(-1), c.xi + (W0 + A_CNT))


@flyc.jit
def _attn_scores(c, layer, rw, ck, ent):
    """Waves 0..7 = (KV head, 16-token tile) of chunk ck: the tile's K rows from the pool
    (issued at once), the scores of the KV head's 12 heads, the tile's max -> LDS.
    ``ent``: (count, block, KV slot) of the lane's selection slot ``_attn_slot`` when the
    caller has polled it (None: polled here; unused with a reused selection).
    -> (acc: acc[v] of lane (n, h) = score of (token v + 8 h of the tile, head n), the wave's
    bit mask of attended tokens)."""
    xs, W0 = c.xs, c.M.W0
    wave, m, h = c.wave, c.m, c.h
    t, req, pos0 = rw.t, rw.req, rw.pos0
    kvh, tile = wave // 4, wave % 4
    nb = LY.kv_bytes(c.key)
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    bits = fx.Int32(0)
    if wave < 8:
        # the lane's token m of the tile and its KV slot; a token of this step (>= pos0) is attended
        # as a local token (merge), from kvnew
        valid, locv = fx.Int32(0) != 0, fx.Int32(0)
        if const_expr(reuses_mtp_selection(c)):
            tok = fx.Int32(
                bo.buffer_load(
                    _mtp_row(c, req),
                    ck * CHUNK + tile * 16 + m,
                    vec_width=1,
                    dtype=T.i32,
                )
            )
            valid = (tok >= 0) & (tok < pos0)
            rtt = rsrc(c.gptr(LY.G_RTT) + fx.Int64(req) * (c.key.rtt_stride * 4))
            locv = fx.Int32(
                bo.buffer_load(
                    rtt, valid.select(tok, fx.Int32(0)), vec_width=1, dtype=T.i32
                )
            )
            locv = valid.select(locv, fx.Int32(0))
        else:
            slot = _attn_slot(c, ck)
            nsel, blk, loc = fx.Int32(0), fx.Int32(0), fx.Int32(0)
            if const_expr(ent is None):
                nsel, ev = _poll_sel(c, c.mb(layer, "sel"), t, [slot])
                blk, loc = ev[0], ev[1]
            else:
                nsel, blk, loc = ent
            valid = (slot < nsel) & (blk * 4 + m % 4 < pos0)
            locv = valid.select(loc + m % 4, fx.Int32(0))
        bits = fx.Int32(rocdl.ballot(T.i32, valid))
        krow = _kv_row(c, layer, LY.P_KBUF, locv, kvh * (HD * nb) + 16 * nb * h)
        # K step s: the lane's dims 32 s + 16 h .. + 15 of its token
        kw = _load_k16(c, krow, HD // 32)
        # rows 12..15 of the tile repeat row 11 (unused)
        qrow = kvh * HPK + fx.min(m, HPK - 1)
        for s in range_constexpr(HD // 32):
            a = _k16(kw[s])
            b = _lds16(c, A_Q + qrow * QS + 16 * s + 8 * h)
            acc = wmma_bf16(a, b, acc)
        mx = fx.Float32(NEG)
        for v in range_constexpr(8):
            ok = ((bits >> (8 * h + v)) & 1) != 0
            mx = fx.max(mx, ok.select(acc[v], fx.Float32(NEG)))
        mx = fx.max(mx, xshfl(mx, 16))
        if h == 0:
            fx.ptr_store(mx, xs + (W0 + A_MX + wave * 16 + m))
    return acc, bits


@flyc.jit
def _attn_publish(c, layer, t, ck, acc, bits, hook):
    """After the barrier behind ``_attn_scores``: the chunk's max, p = 2^(s - max) -> the P
    words, then (once they are in L2) the chunk's (m, l) pairs."""
    xs, W0 = c.xs, c.M.W0
    wave, m, h = c.wave, c.m, c.h
    unit = wave < 8
    kvh, tile = wave // 4, wave % 4
    if unit:
        mc = fx.ptr_load(xs + (W0 + A_MX + kvh * 64 + m))
        for tl in range_constexpr(1, 4):
            mc = fx.max(mc, fx.ptr_load(xs + (W0 + A_MX + kvh * 64 + tl * 16 + m)))
        safe = (mc > NEG_HALF).select(mc, fx.Float32(0.0))
        ps = []
        for v in range_constexpr(8):
            ok = ((bits >> (8 * h + v)) & 1) != 0
            ps.append(ok.select(hw_exp2(acc[v] - safe), fx.Float32(0.0)))
        ll = ((ps[0] + ps[1]) + (ps[2] + ps[3])) + ((ps[4] + ps[5]) + (ps[6] + ps[7]))
        ll = ll + xshfl(ll, 16)
        # P: the lane's 8 tokens of head m as 4 plain words (device scope), the wave's lanes in two
        # half-wave instructions (12 x 16 B: under the 256 B a fast store carries)
        pw = fx.Vector.from_elements(ps, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
        part = rsrc(c.mb(layer, "part"))
        pi = t * PART_ROW + (ck * QH + kvh * HPK + m) * P_HEAD + tile * 8 + 4 * h
        if (m < HPK) & c.half0:
            bo.buffer_store(pw, part, pi, cache_modifier=CM_DEV)
        if (m < HPK) & c.half1:
            bo.buffer_store(pw, part, pi, cache_modifier=CM_DEV)
        if h == 0:
            fx.ptr_store(ll, xs + (W0 + A_LT + wave * 16 + m))
        # the release: the P words are in L2 before the chunk's (m, l) pairs go out
        rocdl.s_wait_storecnt(0)
    if const_expr(hook is not None):
        hook(c, 4)
    c.barrier()
    if unit & (tile == 0):
        if (h == 0) & (m < HPK):
            mc = fx.ptr_load(xs + (W0 + A_MX + kvh * 64 + m))
            lc = fx.ptr_load(xs + (W0 + A_LT + kvh * 64 + m))
            for tl in range_constexpr(1, 4):
                mc = fx.max(mc, fx.ptr_load(xs + (W0 + A_MX + kvh * 64 + tl * 16 + m)))
                lc = lc + fx.ptr_load(xs + (W0 + A_LT + kvh * 64 + tl * 16 + m))
            ml = fx.Vector.from_elements([_i32(mc), c.tag, _i32(lc), c.tag], fx.Int32)
            i = t * PART_ROW + P_WORDS + (ck * QH + kvh * HPK + m) * 4
            bo.buffer_store(ml, rsrc(c.mb(layer, "part")), i, cache_modifier=CM_DEV)
    if const_expr(hook is not None):
        hook(c, 1)


@flyc.jit
def _attn_task(c, layer, t, ck, hook):
    """A score task alone in its CTA (S <= 4)."""
    rw = _row(c, t)
    _attn_q(c, layer, t)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 0)
    acc, bits = _attn_scores(c, layer, rw, ck, None)
    if const_expr(hook is not None):
        hook(c, 2)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 3)
    _attn_publish(c, layer, t, ck, acc, bits, hook)


# ---------------------------------------------------------------- the merge task
@flyc.jit
def _merge_pre(c, layer, rw, pk, lm, own_q):
    """What a merge task stages before the selection arrives: the KV head's 12 scaled q rows
    (``own_q``; a fused task uses the score task's), the local tokens' K rows and V^T."""
    xs, xi, xb, W0 = c.xs, c.xi, c.xb, c.M.W0
    tid = c.tid
    L = c.L
    t, req, pos0, tok_of, exbits = rw.t, rw.req, rw.pos0, rw.tok_of, rw.exbits
    kvh, dt = pk // DTILES, pk % DTILES
    fp8, nb = c.key.kv_fp8, LY.kv_bytes(c.key)
    kvnew = c.mb(layer, "kvnew")
    rtt = rsrc(c.gptr(LY.G_RTT) + fx.Int64(req) * (c.key.rtt_stride * 4))
    if const_expr(own_q):
        # 1536 pairs: 768 two-pair polls
        qmb = c.mb(layer, "q")
        cps = [tid, tid + THREADS]
        qok = [None, cps[1] < HPK * HD // 4]
        got = c.poll(
            [(qmb, t * (QH * HD // 2) + kvh * (HPK * HD // 2) + 2 * fx.min(cps[i], HPK * HD // 4 - 1), 2)
             + ((qok[i],) if qok[i] is not None else ()) for i in range(2)]
        )  # fmt: skip
        for i in range_constexpr(2):
            w = 2 * cps[i]
            words = fx.Vector.from_elements(
                [_scale_q(got[i][0]), _scale_q(got[i][1])], fx.Float32
            )
            qa = xs + (W0 + A_Q + (w // (HD // 2)) * QS + w % (HD // 2))
            if const_expr(i == 0):
                fx.ptr_store(words, qa)
            else:
                if qok[i]:
                    fx.ptr_store(words, qa)
    # ---- the local tokens' K rows (thread: token tid // 64, words 2 (tid % 64) ..) and V^T
    # (threads < 128: token tid // 16, dim tid % 16 of the task's tile) -> LDS: this step's
    # tokens from kvnew, earlier ones from the pool through req_to_token
    li, e2 = tid // 64, tid % 64
    qi = tok_of(li)
    exists = ((exbits >> li) & 1) != 0
    inb = exists & (qi >= pos0)
    tb = (t - t % L) + fx.max(qi - pos0, fx.Int32(0))
    kn = c.poll([(kvnew, tb * (KVH * HD) + kvh * (HD // 2) + 2 * e2, 2, inb)])[0]
    ploc = fx.Int32(
        bo.buffer_load(rtt, exists.select(qi, fx.Int32(0)), vec_width=1, dtype=T.i32)
    )
    ploc = (exists & (qi < pos0)).select(ploc, fx.Int32(0))
    krow = _kv_row(c, layer, LY.P_KBUF, ploc, kvh * (HD * nb) + e2 * (4 * nb))
    kc = _kv_quad(global_load(krow, 1)) if fp8 else fx.Vector(global_load(krow, 2))
    k0 = exists.select(inb.select(kn[0], kc[0]), fx.Int32(0))
    k1 = exists.select(inb.select(kn[1], kc[1]), fx.Int32(0))
    fx.ptr_store(
        fx.Vector.from_elements([k0, k1], fx.Int32),
        xi + (W0 + lm.KL + li * QS + 2 * e2),
    )
    if tid < 64:
        fx.ptr_store(
            fx.Vector.from_elements([fx.Int32(0), fx.Int32(0)], fx.Int32),
            xi + (W0 + lm.KL + NLOC * QS + 2 * e2),
        )
    vi, vd = tid // 16, tid % 16
    vq = tok_of(fx.min(vi, NLOC - 1))
    vex = (tid < NLOC * 16) & (((exbits >> fx.min(vi, NLOC - 1)) & 1) != 0)
    vinb = vex & (vq >= pos0)
    vtb = (t - t % L) + fx.max(vq - pos0, fx.Int32(0))
    vword = kvh * (HD // 2) + dt * 8 + vd // 2
    vn = c.poll([(kvnew, vtb * (KVH * HD) + KVH * HD // 2 + vword, 1, vinb)])[0][0]
    vloc = fx.Int32(
        bo.buffer_load(rtt, vex.select(vq, fx.Int32(0)), vec_width=1, dtype=T.i32)
    )
    vloc = (vex & (vq < pos0)).select(vloc, fx.Int32(0))
    if const_expr(fp8):
        vrow = _kv_row(c, layer, LY.P_VBUF, vloc, (vword // 2) * 4)
        two = _kv_quad(global_load(vrow, 1))
        vc = (vword % 2 == 0).select(two[0], two[1])
    else:
        vc = fx.Int32(global_load(_kv_row(c, layer, LY.P_VBUF, vloc, vword * 4), 1))
    vw = vex.select(vinb.select(vn, vc), fx.Int32(0))
    vw = (vd % 2 == 0).select(vw, vw >> 16)
    if tid < NLOC * 16:
        fx.ptr_store(
            fx.Vector.from_elements([vw], fx.Int32).bitcast(fx.BFloat16)[0],
            xb + ((W0 + lm.VT) * 2 + vd * NLOC + vi),
        )
    if tid == 0:
        fx.ptr_store(fx.Int32(-1), xi + (W0 + A_CNT))


@flyc.jit
def _merge_tokens(c, layer, rw, lm, ent):
    """The selection of a merge wave: lane l of wave w takes block slot 32 w + l; the KV slot
    of each of its 4 tokens (0: not attended here: past the count, or a token of this step)
    goes through the wave's own LDS scratch to the lanes that load them (``_merge_v``), and
    whether the wave saw the in-step block selected to LDS. ``ent``: (count, block, KV slot)
    of the lane's slot ``_merge_slot`` (None: the reused selection's list)."""
    xi, W0 = c.xi, c.M.W0
    lane, wave = c.lane, c.wave
    req, pos0 = rw.req, rw.pos0
    wl = W0 + lm.WL + wave * 128
    if const_expr(ent is None):
        # the frozen list: the lane takes 4 entries, their KV slots through req_to_token
        rtt = rsrc(c.gptr(LY.G_RTT) + fx.Int64(req) * (c.key.rtt_stride * 4))
        tk = fx.Vector(
            bo.buffer_load(
                _mtp_row(c, req), wave * 128 + lane * 4, vec_width=4, dtype=T.i32
            )
        )
        toks = []
        for i in range_constexpr(4):
            ok = (tk[i] >= 0) & (tk[i] < pos0)
            lc = fx.Int32(
                bo.buffer_load(
                    rtt, ok.select(tk[i], fx.Int32(0)), vec_width=1, dtype=T.i32
                )
            )
            toks.append(ok.select(lc, fx.Int32(0)))
        fx.ptr_store(fx.Vector.from_elements(toks, fx.Int32), xi + (wl + lane * 4))
        if lane == 0:
            fx.ptr_store(fx.Int32(0), xi + (W0 + lm.FLG + wave))
    else:
        nsel, blk, loc = ent
        sv = _merge_slot(c) < nsel
        nb = sv.select(
            fx.max(fx.min(pos0 - blk * 4, fx.Int32(4)), fx.Int32(0)), fx.Int32(0)
        )
        toks = [(nb > i).select(loc + i, fx.Int32(0)) for i in range(4)]
        fx.ptr_store(fx.Vector.from_elements(toks, fx.Int32), xi + (wl + lane * 4))
        hit = fx.Int32(rocdl.ballot(T.i32, sv & (blk == pos0 // 4)))
        if lane == 0:
            fx.ptr_store(hit, xi + (W0 + lm.FLG + wave))


def _merge_v(c, layer, pk, lm):
    """V^T of the wave's 128 tokens x the task's 16 dims, issued: 8 transposed 16 x 16 tiles,
    the lane at the token row and dims of ``_tr_place`` (the tokens' KV slots from the wave's
    LDS scratch, ``_merge_tokens``)."""
    kvh, dt = pk // DTILES, pk % DTILES
    wl = c.M.W0 + lm.WL + c.wave * 128
    trow, half = _tr_place(c, c.key.kv_fp8)
    nb = LY.kv_bytes(c.key)
    vcol = kvh * (HD * nb) + (dt * 16 + 8 * half) * nb
    load = _tr8 if c.key.kv_fp8 else _tr16
    vt = []
    for kt in range(8):
        tl = fx.ptr_load(c.xi + (wl + kt * 16 + trow))
        vt.append(load(_kv_row(c, layer, LY.P_VBUF, tl, vcol)))
    return vt


@flyc.jit
def _merge_local(c, layer, rw, pk, lm, qb):
    """One wave, once every wave's ``_merge_tokens`` is behind a barrier: the local chunk
    (scores, softmax, P V unscaled -> partial WAVES, (m, l) -> chunk NCHUNK of the table) and
    the sigmoid of the task's gate logits -> LDS. ``qb``: LDS word of the KV head's q rows."""
    xs, xi, W0 = c.xs, c.xi, c.M.W0
    lane, m, h = c.lane, c.m, c.h
    t = rw.t
    kvh, dt = pk // DTILES, pk % DTILES
    straddle = fx.ptr_load(xi + (W0 + lm.FLG))
    for w in range_constexpr(1, WAVES):
        straddle = straddle | fx.ptr_load(xi + (W0 + lm.FLG + w))
    lbits = rw.albits | (straddle != 0).select(rw.exbits, fx.Int32(0))
    krow = (m < NLOC).select(m, fx.Int32(NLOC))
    qrow = fx.min(m, HPK - 1)
    sl = fx.Vector.filled(8, 0.0, fx.Float32)
    for s in range_constexpr(HD // 32):
        sl = wmma_bf16(
            _lds16(c, lm.KL + krow * QS + 16 * s + 8 * h),
            _lds16(c, qb + qrow * QS + 16 * s + 8 * h),
            sl,
        )
    # sl[v] of lane (n, 0) = score of (local token v, head n)
    oks = [(h == 0) & (((lbits >> v) & 1) != 0) for v in range(8)]
    mx = fx.Float32(NEG)
    for v in range_constexpr(8):
        mx = fx.max(mx, oks[v].select(sl[v], fx.Float32(NEG)))
    safe = (mx > NEG_HALF).select(mx, fx.Float32(0.0))
    ps = [oks[v].select(hw_exp2(sl[v] - safe), fx.Float32(0.0)) for v in range(8)]
    ll = ((ps[0] + ps[1]) + (ps[2] + ps[3])) + ((ps[4] + ps[5]) + (ps[6] + ps[7]))
    z4 = fx.Vector.filled(4, 0, fx.Int32)
    pa = _cat(
        fx.Vector.from_elements(ps, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32), z4
    )
    vb = _cat(fx.ptr_load(xi + (W0 + lm.VT + m * (NLOC // 2)), result_type=c.v4i), z4)
    ol = wmma_bf16(
        pa.bitcast(fx.BFloat16),
        vb.bitcast(fx.BFloat16),
        fx.Vector.filled(8, 0.0, fx.Float32),
    )
    fx.ptr_store(ol, xs + (W0 + lm.PART + (WAVES * 32 + lane) * 8))
    if h == 0:
        fx.ptr_store(
            (m < HPK).select(mx, fx.Float32(NEG)), xs + (W0 + lm.ML + NCHUNK * 32 + m)
        )
        fx.ptr_store(
            (m < HPK).select(ll, fx.Float32(0.0)),
            xs + (W0 + lm.ML + NCHUNK * 32 + 16 + m),
        )
    # sigmoid of the output gate logits of this lane's 8 outputs (head kvh * 12 + 8 h + v, dim 16 dt + m)
    qp = c.mb(layer, "qp")
    gw = c.poll(
        [(qp, t * (LY.QP_ROWS // 2) + ((kvh * HPK + 8 * h + v) * 512 + HD + dt * 16 + m) // 2, 1, 8 * h + v < HPK)
         for v in range(8)]
    )  # fmt: skip
    sg = []
    for v in range_constexpr(8):
        glo, ghi = bf2_f32(gw[v][0])
        g = (m % 2 == 0).select(glo, ghi)
        sg.append(fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(g * -LOG2E)))
    fx.ptr_store(fx.Vector.from_elements(sg, fx.Float32), xs + (W0 + lm.GT + lane * 8))


@flyc.jit
def _merge_codes(c, layer, t, pk, lm, hq, yb):
    """Waves 0 .. 7, behind the barrier that follows their ``AMX`` stores: ``og`` as FP8 codes
    (``layout.og_codes``). ``yb``: the lane's output, head ``hq`` of the task's KV head, dim n =
    lane % 16 of its 16, rounded to bf16. The row's scale takes the maxima of its 32 merge
    tasks: this task's is published first, and the 32 run in the same round on 32 CTAs, so
    the wait cannot deadlock. The code is that of ``per_token_group_quant_fp8`` on the bf16
    values; no clamp, as every |v| is at most the row's max."""
    og = c.mb(layer, "og")
    n = c.m
    # dims n .. n + 3 for the lanes that publish (n % 4 = 0), read while every lane is active
    yb1 = xshfl(yb, 1)
    quad = [yb, yb1, xshfl(yb, 2), xshfl(yb1, 2)]
    if (c.wave == 0) & (c.lane == 0):
        am = _ld8(c.xs + (c.M.W0 + lm.AMX))
        task = fx.max(fx.max(am[0], am[1]), fx.max(am[2], am[3]))
        task = fx.max(task, fx.max(fx.max(am[4], am[5]), fx.max(am[6], am[7])))
        c.put(c.mb(layer, "og_amax"), t * OG_AMAX_PARTS + pk, task, split=False)
    part = c.poll([(c.mb(layer, "og_amax"), t * OG_AMAX_PARTS + c.lane, 1)])[0][0]
    scale, inv = fp8_scale(wave_umax(part).bitcast(fx.Float32))
    code = fp8_quant4(quad, inv, clamp=False)
    head, dt = (pk // DTILES) * HPK + hq, pk % DTILES
    if (hq < HPK) & (n % 4 == 0):  # at most 8 lanes x 8 B
        i = head * (HD // 4) + dt * 4 + n // 4
        c.put(og, LY.og_code(t, i), code, split=False)
    if (pk == 0) & (c.wave == 0) & (c.lane == 0):
        c.put(og, LY.og_scale(c.S, t), scale, split=False)


@flyc.jit
def _merge_close(c, layer, rw, pk, lm, vt, hook):
    """From the chunks' (m, l) pairs to ``og``: P of the wave's two chunks, O = P V scaled to
    the row's max, the waves' partials met in LDS, the division, the gate, ``og`` and the
    task's max |og|. ``vt``: the wave's V^T in flight (``_merge_v``)."""
    xs, W0 = c.xs, c.M.W0
    lane, wave, m, h = c.lane, c.wave, c.m, c.h
    t = rw.t
    kvh, dt = pk // DTILES, pk % DTILES
    part = c.mb(layer, "part")
    codes = LY.og_codes(c.key)
    # ---- the wave's two chunks: (m, l) of the KV head's 12 heads (lane = chunk * 16 + head) -> the table
    ci, hd = lane // 16, lane % 16
    # the row's P words of (chunk 2 w, the KV head)
    prow = t * PART_ROW + (2 * wave * QH + kvh * HPK) * P_HEAD
    mlp = (
        t * (PART_ROW // 2)
        + P_WORDS // 2
        + ((2 * wave + ci) * QH + kvh * HPK + fx.min(hd, HPK - 1)) * 2
    )
    ml = c.poll([(part, mlp, 2, hd < HPK)])[0]
    mlt = xs + (W0 + lm.ML + (2 * wave + ci) * 32 + hd)
    fx.ptr_store((hd < HPK).select(ml[0].bitcast(fx.Float32), fx.Float32(NEG)), mlt)
    fx.ptr_store(
        (hd < HPK).select(ml[1].bitcast(fx.Float32), fx.Float32(0.0)), mlt + 16
    )
    if const_expr(hook is not None):
        hook(c, 2)
    # ---- P of the two chunks (released by their (m, l) pairs): the lane's head row, 4 K steps of 32
    # tokens, device-scope loads; rows 12..15 of the tile repeat row 11 (their outputs are unused)
    pr = rsrc(part)
    pl = prow + fx.min(m, HPK - 1) * P_HEAD + 4 * h
    pa = []
    for kk in range_constexpr(4):
        i = pl + (kk // 2) * (QH * P_HEAD) + (kk % 2) * 16
        lo4 = fx.Vector(
            bo.buffer_load(pr, i, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)
        )
        hi4 = fx.Vector(
            bo.buffer_load(pr, i + 8, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)
        )
        pa.append(_cat(lo4, hi4).bitcast(fx.BFloat16))
    c.barrier()
    # ---- wave 0, while P is in flight: the row's max over the chunks and the merged sum p, by head
    # (lane = head; its half takes the even or the odd chunks, the halves meet by a lane swap)
    if wave == 0:
        cs_ = [2 * i + h for i in range(NCH // 2 + 1)]
        mt = xs + (W0 + lm.ML + m)
        ms = [
            (cs_[i] < NCH).select(
                fx.ptr_load(mt + fx.min(cs_[i], NCH - 1) * 32), fx.Float32(NEG)
            )
            for i in range(len(cs_))
        ]
        top = ms[0]
        for i in range_constexpr(1, len(cs_)):
            top = fx.max(top, ms[i])
        top = fx.max(top, xshfl(top, 16))
        lsum = fx.Float32(0.0)
        for i in range_constexpr(len(cs_)):
            li_ = (cs_[i] < NCH).select(
                fx.ptr_load(mt + (fx.min(cs_[i], NCH - 1) * 32 + 16)), fx.Float32(0.0)
            )
            lsum = lsum + hw_exp2(ms[i] - top) * li_
        lsum = lsum + xshfl(lsum, 16)
        if h == 0:
            fx.ptr_store(top, xs + (W0 + lm.TOP + m))
            fx.ptr_store(lsum, xs + (W0 + lm.TOP + 16 + m))
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 3)
    # ---- O = P V of the two chunks, each scaled by 2^(m - top) of its heads (lane (n, h): heads 8 h + v)
    tv = _ld8(xs + (W0 + lm.TOP + 8 * h))
    acc = [fx.Float32(0.0)] * 8
    for cc in range_constexpr(2):
        d = fx.Vector.filled(8, 0.0, fx.Float32)
        for kk in range_constexpr(2 * cc, 2 * cc + 2):
            d = wmma_bf16(pa[kk], _cat(_v8(vt[2 * kk]), _v8(vt[2 * kk + 1])), d)
        mv = _ld8(xs + (W0 + lm.ML + (2 * wave + cc) * 32 + 8 * h))
        # a chunk with no attended token published no P: its (stale) words are not used
        used = mv[0] > NEG_HALF
        acc = [
            acc[v] + used.select(hw_exp2(mv[v] - tv[v]) * d[v], fx.Float32(0.0))
            for v in range(8)
        ]
    fx.ptr_store(
        fx.Vector.from_elements(acc, fx.Float32),
        xs + (W0 + lm.PART + (wave * 32 + lane) * 8),
    )
    if const_expr(hook is not None):
        hook(c, 5)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 6)
    # ---- waves 0..7, wave v the outputs of heads v and 8 + v (lane (n, h): head 8 h + v, dim n): the
    # sum of the 16 waves' partials and the local one, o = O / l, og = bf16(bf16(o) * sigmoid(gate)) ->
    # og (bf16 pairs: the even lanes, one store instruction a wave); max |og| -> LDS
    if wave < 8:
        hq = 8 * h + wave
        ol = fx.ptr_load(xs + (W0 + lm.PART + (WAVES * 32 + lane) * 8 + wave))
        osum = (
            hw_exp2(
                fx.ptr_load(xs + (W0 + lm.ML + NCHUNK * 32 + hq))
                - fx.ptr_load(xs + (W0 + lm.TOP + hq))
            )
            * ol
        )
        for p in range_constexpr(WAVES):
            osum = osum + fx.ptr_load(xs + (W0 + lm.PART + (p * 32 + lane) * 8 + wave))
        lt = fx.ptr_load(xs + (W0 + lm.TOP + 16 + hq))
        o = (lt > 0.0).select(osum / lt, fx.Float32(0.0))
        y = fx.Float32(o.to(fx.BFloat16)) * fx.ptr_load(
            xs + (W0 + lm.GT + lane * 8 + wave)
        )
        if const_expr(codes):
            # the instruction itself: LLVM fuses a cast that is the only use of ``y`` with the
            # multiply (``v_fma_mixlo_bf16``: rounded once, where SGLang rounds twice)
            yb = bf2_f32(fx.Int32(rocdl.cvt_pk_bf16_f32(y, y)))[0]
        else:
            yb = fx.Float32(y.to(fx.BFloat16))
        amax = wave_max((hq < HPK).select(fx.max(yb, -yb), fx.Float32(0.0)))
        # the pair (dim n, n + 1) of an even lane: its neighbour's value, read while every lane is
        # active (a cross-lane read under a lane mask sees only the masked lanes)
        pair = bf16_pair(y, xshfl(y, 1))
        if const_expr(hook is not None):
            _pin([pair])
            hook(c, 7)
        if const_expr(not codes):
            if (hq < HPK) & (m % 2 == 0):
                c.put(
                    c.mb(layer, "og"),
                    t * (QH * HD // 2) + (kvh * HPK + hq) * (HD // 2) + dt * 8 + m // 2,
                    pair,
                    split=False,  # at most 16 lanes x 8 B
                )
        if lane == 0:
            fx.ptr_store(amax, xs + (W0 + lm.AMX + wave))
        if const_expr(codes):
            c.barrier()
            _merge_codes(c, layer, t, pk, lm, hq, yb)
    if const_expr(codes):
        if wave >= 8:
            c.barrier()
    else:
        c.barrier()
        if wave == 0:
            if lane == 0:
                am = _ld8(xs + (W0 + lm.AMX))
                a4 = [fx.max(am[2 * i], am[2 * i + 1]) for i in range(4)]
                c.put(
                    c.mb(layer, "og_amax"),
                    t * OG_AMAX_PARTS + pk,
                    fx.max(fx.max(a4[0], a4[1]), fx.max(a4[2], a4[3])),
                    split=False,
                )
    if const_expr(hook is not None):
        hook(c, 4)


def _sel_entries(c, layer, t, slots):
    """``_poll_sel`` of the lane's ``slots`` -> [(count, block, KV slot)] (None each with a
    reused selection: there is no ``sel``)."""
    if reuses_mtp_selection(c):
        return [None] * len(slots)
    n, ev = _poll_sel(c, c.mb(layer, "sel"), t, slots)
    return [(n, ev[2 * i], ev[2 * i + 1]) for i in range(len(slots))]


@flyc.jit
def _merge_task(c, layer, t, pk, hook):
    """A merge task alone in its CTA (S <= 4): it stages before the selection arrives, issues
    its V loads when it does, and computes the local chunk while the score tasks run."""
    lm = _merge_lds(False)
    rw = _row(c, t)
    _merge_pre(c, layer, rw, pk, lm, True)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 0)
    (em,) = _sel_entries(c, layer, t, [_merge_slot(c)])
    _merge_tokens(c, layer, rw, lm, em)
    # issued at once: holding the V loads back behind the score tasks' K loads was
    # slower, as were nontemporal K loads
    vt = _merge_v(c, layer, pk, lm)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 1)
    if c.wave == 0:
        _merge_local(c, layer, rw, pk, lm, A_Q)
    _merge_close(c, layer, rw, pk, lm, vt, hook)


# ---------------------------------------------------------------- S > 4: both tasks of a CTA, fused
@flyc.jit
def _fused_task(c, layer, t, idx, hook, hook_m):
    """The score task (row t, chunk idx) and then the merge task (row t, KV head * 16 + dim
    tile = idx) of one CTA, with the merge task's waiting moved under the score task: it
    stages with it before the selection arrives, takes its selection slots in the same wait,
    issues its V loads once the score task's K loads are back (K is the critical path; V is
    needed later) and computes the local chunk on wave 8 while waves 0..7 publish P."""
    lm = _merge_lds(True)
    rw = _row(c, t)
    kvh = idx // DTILES
    _attn_q(c, layer, t)
    _merge_pre(c, layer, rw, idx, lm, False)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 0)
    if const_expr(hook_m is not None):
        hook_m(c, 0)
    # waves 8..15 have no score slot: they poll their merge slot twice
    sa = (c.wave < 8).select(_attn_slot(c, idx), _merge_slot(c))
    ea, em = _sel_entries(c, layer, t, [sa, _merge_slot(c)])
    acc, bits = _attn_scores(c, layer, rw, idx, ea)
    _merge_tokens(c, layer, rw, lm, em)
    if const_expr(hook is not None):
        hook(c, 2)
    c.barrier()
    if const_expr(hook is not None):
        hook(c, 3)
    vt = _merge_v(c, layer, idx, lm)
    if const_expr(hook_m is not None):
        hook_m(c, 1)
    if c.wave == 8:
        _merge_local(c, layer, rw, idx, lm, A_Q + kvh * (HPK * QS))
    _attn_publish(c, layer, t, idx, acc, bits, hook)
    _merge_close(c, layer, rw, idx, lm, vt, hook_m)


def _is_fused(c, fused) -> bool:
    return c.S > 4 if fused is None else bool(fused)


def _check(c):
    assert c.L <= LY.ATT_CHUNK // 16 and max(c.L, 3) <= NLOC
    assert A_END <= c.M.PERS - c.M.W0, (A_END, c.M.PERS - c.M.W0)


@flyc.jit
def stage_qsa_attn(c, layer, hook=None, hook_merge=None, fused=None):
    """Scores of the rows' block chunks: P (bf16) and (m, l) of every (row, chunk, head) ->
    the ``part`` region. Inputs: the ``q`` and ``sel`` mailboxes, the K pool (``P_KBUF``).
    S > 4 (``fused``; a test may force it either way): a CTA runs a row's score task and
    merge task as one (``_fused_task``), so this stage also does ``stage_qsa_merge``'s work
    (``og``, ``og_amax``; its inputs) and that stage does nothing.
    ``hook(c, k)`` / ``hook_merge(c, k)``: a test's callbacks at the points TL_ATT / TL_MRG."""
    _check(c)
    for rho in range_constexpr(rounds(c.S)):
        live, t, idx = _attn_task_of(c, rho)
        if live:
            if const_expr(_is_fused(c, fused)):
                _fused_task(c, layer, t, idx, hook, hook_merge)
            else:
                _attn_task(c, layer, t, idx, hook)


@flyc.jit
def stage_qsa_merge(c, layer, hook=None, fused=None):
    """The attention output ``og`` [S][24 x 256] (bf16 pairs) and each merge task's max |og|
    (``og_amax`` pair ``t * OG_AMAX_PARTS + task``, the scale of the following FP8 o_proj).
    Inputs: ``part`` (``stage_qsa_attn``), ``sel``, ``q``, ``kvnew``, the gate logits in
    ``qp``, the V pool (``P_VBUF``), the K pool and ``req_to_token`` for local tokens.
    S > 4: ``stage_qsa_attn`` has done it (see there). ``hook(c, k)``: a test's callback."""
    _check(c)
    if const_expr(not _is_fused(c, fused)):
        for rho in range_constexpr(rounds(c.S)):
            live, t, pk = _merge_task_of(c, rho)
            if live:
                _merge_task(c, layer, t, pk, hook)


_ = fresh
