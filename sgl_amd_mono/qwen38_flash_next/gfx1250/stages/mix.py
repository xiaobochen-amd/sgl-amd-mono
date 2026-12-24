# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B023, E501, SIM102
"""Hyper-connection (HC) mixer and combine of the Qwen3.8-Flash-Next gfx1250 monokernel.

``stage_mix`` runs at 97 sites a verify step (the attention side "a" and the MoE side
"m" of every layer, and the model-level final mixer); ``combine_rows`` is called by
the stages that produce a block output (the output projection, the MoE down stage).

The math, as SGLang runs it on gfx1250 (``GatedResidual``: ``grouped_gemma_rmsnorm``,
``hc_mix_twopass``, ``hc_combine_split``), with its rounding points::

    rstd[t, b] = rsqrt(mean(h[t, b]^2) + eps)                 from the producers' partials
    hn[t, k]   = bf16(h[t, k] * rstd[t, k // 2560] * (1 + wn[k]))
    tt[t, i]   = bf16(silu((sum_k hn[t, k] Wd[i, k]) / 4))    K = 10240, fp32 sums
    x[t, j]    = bf16(1/4 sum_b sigmoid(sum_i tt[t, i] Wu[b 2560 + j, i]) hn[t, b 2560 + j])
    gate[t, b] = 2 sigmoid((sum_k hn[t, k] Winj[b, k]) / 4)
    h'[t, b 2560 + j] = bf16(fma(gate[t, b], y[t, j], h[t, b 2560 + j]))      (combine)

Numerics: fp32 accumulation of exact bf16 products in this file's order (the 4
branches' partials summed in branch order; 16 waves a branch), hardware rsqrt / exp /
reciprocal; SGLang's kernels use another order, so the results agree to fp32
accumulation tolerance before each bf16 rounding
(``test/kernels/qwen38_gfx1250/s1/ref.py``).

Weights are read in place, row-major bf16 as SGLang keeps them: ``hc_norm.weight``
[10240], ``input_mix_weight_down`` [320, 10240], ``input_mix_weight_up`` [10240, 320],
``block_inject_weight`` [4, 10240].

Task map (``mix_geom``: 124 CTAs of a cache die, or 84 with two row tiles a down task)
--------------------------------------------------------------------------------------
A site is latency bound: streaming its 13 MB of weights is the small part, but a wave's
instruction rate does not depend on what the CTA's other 15 waves do, a hand-off
between CTAs takes a round trip (on one cache die about half of that across) and
a poll notices it up to one poll period later. So: ONE hand-off inside the site up to 8
rows (down -> up) and two past them (down -> down -> up, below), the tasks that work on a
row on die-ordered slots of one die (``placed(base, "die")``), every task's weights
requested before it polls, and the work of a task spread over all 16 waves so that no
wave's path is long.

A CTA's loads return in issue order and at a limited rate, so a task that starts with
cold weights sees its inputs late. In a launch the kernel therefore places the down
tasks, where it can, on CTAs that the stage before leaves idle (``tiles=2``: 44 CTAs
suffice), and has the others ask for their own lines ahead of time (``mix_ahead``).

Rows are the slow direction (a task's polls, stores and column tiles grow with them), and
they are independent: with ``dies=2`` both cache dies run the whole task map, each for half
of the rows. It costs a second read of the weights, and pays where the other die's CTAs are
idle as well: the MoE site of 9 .. 16 rows. (Every index into a mailbox region is by the
site's row ``T0 + t``; the LDS and the loops are by the die's row t.)

* **down**: task (row tile rg, branch b) = ``rg * 4 + b``: the 21 row tiles (20
  low-rank tiles of 16 rows + the inject tile of 4) x the 4 branches (K slices of
  2560); with ``tiles=2`` a task holds the row tiles 2 (k // 4) and + 1 of its branch
  and multiplies both with the one staged activation. Wave w holds the tile's five 32-K steps 5 w .. 5 w + 4 of the branch (40
  VGPRs in flight before the residual stream arrives). The CTA polls the branch of
  H (a lane 4 elements a load, every wave the K range it multiplies) and the
  branch's sum-of-squares partials (a wave a row, a lane two partials a load),
  norms into LDS, multiplies (5 chained WMMAs a wave), sums the 16 waves and
  publishes the fp32 partial of its (tile, branch). The inject tile's branch-3
  task polls the other three inject partials and publishes the combine gate.
* **up**: 640 wave-level tasks of 4 output columns x the 4 branches (16 weight rows
  = one WMMA tile, K = 320 = 10 chained steps, 80 weight VGPRs in flight), 16 a CTA
  (40 CTAs). Up to 8 rows the CTA sums the 4 branch partials of every low-rank value
  itself (one poll round, a value a lane, two partials a load), SiLU, bf16 -> LDS: no
  reducer and no second hand-off. Past 8 rows (``mix_geom.SUMS``) reading them, 10 KB of
  tagged partials a row and CTA, takes longer than a hand-off: there the branch-3 down
  task of a row tile polls the other three partials, sums, and publishes tt; an up CTA
  reads an eighth of the bytes. The 4
  branches of an output column sit in one lane pair (l, l ^ 16), so the gate, the
  product with hn and the branch mean need no LDS: the wave that ran the WMMAs
  publishes ``mixx`` (and the final mixer's global ``x_out``).

Private layout of the site's mailbox regions (frozen sizes, ``layout.region_pairs``):

* ``mixd`` [10][S][320] pairs: pair ``4 (t 320 + i) + b`` = the fp32 down partial of
  branch b of low-rank value (t, i) (the 4 branches of a value side by side: an up
  task loads two a load). ``SUMS``: branches 0..2 only, and slot 4, pair
  ``(4 S + t) 320 + i / 2`` = the bf16 pair tt[t, i], tt[t, i + 1]. Slot 9, pairs ``(9 S + t) 320 + 160 + b`` = rstd[t, b]
  (fp32; published by the down tasks of row tile 0, polled by the up tasks: both
  sides then norm with the same bits).
* ``injp`` [10][S][4] pairs: slot s < 3 = fp32 inject partial of branch s, pair
  ``(s S + t) 4 + b``; slot 9 = the combine gate ``(9 S + t) 4 + b`` (fp32):
  ``combine_rows`` polls one pair a thread for it.
* ``mixx`` [S][1280] bf16 pairs: the block input x (the site's output). With
  ``layout.mixx_codes`` site "a" of a layer publishes x as FP8 codes and scales instead
  (``_up_codes``).
"""

from math import gcd
from types import SimpleNamespace
from typing import NamedTuple, Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

# the guarded poll loop and the masked loads' range, as ``base.Ctx.poll`` uses them
from sgl_amd_mono.common.ops import ballot
from sgl_amd_mono.common.sync import MASK_OOB, _spin_masked

from .. import layout as LY
from ..base import (
    CM_DEV,
    THREADS,
    WAVE,
    WAVES,
    bf2_f32,
    bf16_mag,
    bf16_pair,
    bf16_round,
    fp8_quant4,
    fp8_scale,
    fresh,
    h_quads,
    h_words,
    hw_rsq,
    load_b,
    mul_b,
    pin,
    rsrc,
    sigmoid,
    src_rstd,
    uniform,
    unit_bf16,
    wave_sum,
    wave_umax,
    xred,
    xshfl,
)
from ..config import EPS, HC, HC_DIM, HC_LOWRANK, HIDDEN

__all__ = [
    "combine_apply",
    "combine_fetch",
    "combine_rows",
    "mix_ahead",
    "mix_geom",
    "stage_mix",
    "GATE_SLOT",
    "MixPlace",
    "TL_MIX",
    "TL_ARR",
    "TL_HN",
    "TL_MM",
    "TL_PART",
    "TL_DARR",
    "TL_TT",
    "TL_X",
    "TL_ALL",
]

KS = HC  # K slices of the down / inject projection: the 4 branches
KSL = HIDDEN  # 2560 K a slice = 80 WMMA steps = 5 a wave
DN_STEPS = KSL // 32 // WAVES  # 5 chained steps a wave
Q_WAVE = DN_STEPS * 32 // 4  # 40 H quads (4 elements) of a row are one wave's K
DOWN_TILES = HC_LOWRANK // 16  # 20 row tiles of the down weight
UP_COLS = 4  # output columns of an up wave task (x the 4 branches = 16 weight rows)
UP_GROUPS = HIDDEN // UP_COLS  # 640
UP_STEPS = HC_LOWRANK // 32  # 10 WMMA steps of the up projection
GATE_SLOT = LY.MIX_KSPLIT - 1  # slot 9 of ``injp`` (the gate) and of ``mixd`` (rstd)
RSTD_PAIR = HC_LOWRANK // 2  # first rstd pair of a row in ``mixd`` slot 9
B_AHEAD = 6  # WMMA B operands read from LDS ahead of their WMMA (8 VGPRs each)
HN_CHUNK = 10  # H quads a thread polls and norms a round (S <= 8: all of them)
HN_LIVE = 15  # ... and two rounds together: LLVM has a round's loads out before the last stores
# After this many H quads a thread is back at the same columns, HN_ROWS rows further on
HN_PERIOD = Q_WAVE // gcd(Q_WAVE, WAVE)
HN_ROWS = HN_PERIOD * WAVE // Q_WAVE
TT_CHUNK = 5  # values (two loads each) a thread sums a poll round (S <= 8: all of them)
TT_ROWS = 8  # up to here the up tasks sum the branches, past it the down side (``mix_geom.SUMS``)
TT_SLOT = KS  # slot of ``mixd`` with the down side's tt, behind the partials' four
UP_TASKS = -(-UP_GROUPS // WAVES)  # up tasks of a site: 16 wave tasks each
LINE = 128  # bytes of an L2 line
# cache policy of ``mix_ahead``'s prefetches: TH = 1, SCOPE = device. With TH = 0 a prefetch
# is speculative and dropped when the CTA's TLB does not hold the page (ISA manual, 4.1.6),
# which is the case for a weight's first access.
AHEAD_POLICY = 1 | (2 << 3)
assert KSL % (32 * WAVES) == 0 and KS < GATE_SLOT

# timeline points of a stamping build (thread 0 of a CTA), counted from the site's
# ``tl`` (default TL_MIX). A down task: the residual stream has arrived (its poll
# returned); its normed branch is in LDS; its WMMAs are done (accumulators stored);
# it has published its partial. An up task: the partials have arrived (its first
# poll returned); tt is in LDS; it has published mixx (= the site).
TL_MIX = 16
TL_ARR, TL_HN, TL_MM, TL_PART, TL_DARR, TL_TT, TL_X = range(7)
TL_ALL = (TL_ARR, TL_HN, TL_MM, TL_PART, TL_DARR, TL_TT, TL_X)


class MixPlace(NamedTuple):
    """Where a site's tasks run (``stage_mix``'s arguments of the same names)."""

    base: int = 0
    base_up: Optional[int] = None
    tiles: int = 1
    dies: int = 1


def down_tasks(inject: bool = True, tiles: int = 1) -> int:
    """The down tasks of a site: its row tiles, ``tiles`` a task, for every branch."""
    return -(-(DOWN_TILES + (1 if inject else 0)) // tiles) * KS


def down_tiles(S: int, ctas: int) -> int:
    """The fewest row tiles a down task has to hold for the down tasks of a site of S
    rows to fit on ``ctas`` CTAs; 0: they do not fit (a tile takes an exchange slot a
    column tile)."""
    for tiles in range(1, min(2, LY.RED_SLOTS // LY.nct(S)) + 1):
        if down_tasks(True, tiles) <= ctas:
            return tiles
    return 0


def mix_geom(S: int, inject: bool = True, tiles: int = 1) -> SimpleNamespace:
    """The task map and LDS offsets of a mixer site of S rows (free of FlyDSL: the
    host side uses it too). ``inject``: the site has a combine (not the final mixer).
    ``tiles``: the row tiles a down task holds (1 or 2)."""
    g = SimpleNamespace()
    g.S, g.NCT = S, LY.nct(S)
    g.ROWS, g.T0 = S, 0  # the site's rows, and the first of these S (``_site``)
    g.inject = inject
    g.TILES = DOWN_TILES + (1 if inject else 0)
    g.PER = tiles
    g.D = down_tasks(inject, tiles)  # down tasks: (rg // PER) * KS + branch
    g.U = UP_TASKS
    g.TASKS = g.D + g.U
    g.SUMS = S > TT_ROWS  # the branch-3 down tasks sum the branches and publish tt
    # LDS (words): the accumulator exchange slots [ct] (below W0), then the work area
    assert tiles in (1, 2) and tiles * g.NCT <= LY.RED_SLOTS
    # (activation rows: 16 slots a column tile, rows >= S unwritten. A lane of a WMMA
    # column >= S reads its own slot: clamped to row S - 1 the lanes of a half would
    # read one address, which the LDS serves one lane at a time)
    rows = WAVES * g.NCT
    g.RSTD = LY.RED_SLOTS * LY.RED_SLOT  # rstd of the task's branch [S][32 lanes] f32
    # an up task has no rstd there; ``_up_codes``: the waves' max |x| [16 rows][16], 1 / scale [16]
    g.UMAX = g.RSTD
    g.UINV = g.UMAX + WAVES * WAVES
    g.HN = g.RSTD + WAVE * LY.MAX_T  # a normed branch [rows][2560] bf16 (down tasks)
    g.HN_STRIDE = LY.act_stride(KSL)
    g.TACT = g.HN + rows * g.HN_STRIDE  # tt [rows][320] bf16 (up tasks)
    g.TACT_STRIDE = LY.act_stride(HC_LOWRANK)
    g.END = g.TACT + rows * g.TACT_STRIDE
    assert g.END <= LY.lds_map(S).PERS, (S, g.END)
    return g


def _div(x, n: int):
    """x // n of a non-negative traced value (a shift when n is a power of two: the
    signed division LLVM would emit takes five instructions)."""
    return x >> (n.bit_length() - 1) if n & (n - 1) == 0 else x // n


def _mod(x, n: int):
    """x % n of a non-negative traced value (a mask when n is a power of two)."""
    return x & (n - 1) if n & (n - 1) == 0 else x % n


def _brow(c, act_off, stride, k):
    """``ct -> LDS word`` of this lane's bf16 B operand of the 32-K step at K ``k``:
    as ``base.bcol``, but row slot ``m + 16 ct`` unclamped (``mix_geom``)."""
    return lambda ct: act_off + (c.m + 16 * ct) * stride + k // 2 + c.h * 8


def _chain(c, tiles, nct):
    """Each row tile's ``units`` multiplied in order into one accumulator a column tile,
    from zero (``base.mma_units`` with the B operands, the same for every tile, read
    ahead) -> [tile][column tile]. An LDS load takes a while to return, and left to
    itself LLVM issues a unit's B load right before its WMMA, so the chain takes one LDS
    latency a step. Here the B operands of the first ``B_AHEAD`` units are requested up
    front and one more after each WMMA (``pin`` keeps a load behind the WMMA traced
    before it; what LLVM makes of it at S <= 16: the loads of 3 - 4 units in flight at
    every WMMA)."""
    ahead = B_AHEAD if nct == 1 else B_AHEAD // 2
    n = len(tiles[0])
    accs = [c.zero_acc(nct) for _ in tiles]

    def operand(j):
        return [load_b(c, tiles[0][j], ct) for ct in range(nct)]

    bw = {j: operand(j) for j in range(min(ahead, n))}
    for j in range(n):
        b = bw.pop(j)
        accs = [
            [mul_b(c, units[j], b[ct], acc[ct], ct) for ct in range(nct)]
            for units, acc in zip(tiles, accs)
        ]
        if j + 1 < n:
            for acc in accs:
                pin(acc)
        if j + ahead < n:
            bw[j + ahead] = operand(j + ahead)
    return accs


def _ld2(r, word):
    """Two i32 words (4 bf16) at word index ``word`` of buffer ``r``."""
    w = fx.Vector(bo.buffer_load(r, word, vec_width=2, dtype=T.i32))
    return [w[0], w[1]]


def _quad_f32(words):
    """Two bf16 pair words -> the 4 f32."""
    lo0, hi0 = bf2_f32(words[0])
    lo1, hi1 = bf2_f32(words[1])
    return [lo0, hi0, lo1, hi1]


def _pin(v):
    """``v`` (f32) through an opaque register move: computed here, not later."""
    return fresh(v.bitcast(fx.Int32)).bitcast(fx.Float32)


def _norm_pair(h0, h1, w0, w1, r):
    """The bf16 pair word (hn0, hn1) = h * rstd * (1 + wn), rounded to nearest even
    (SGLang's order: ``(x * norm_factor) * (1 + w)``)."""
    one = fx.Float32(1.0)
    return bf16_pair(h0 * r * (one + w0), h1 * r * (one + w1))


# ====================================================================== down
def hn_folds(S: int, tiles: int) -> bool:
    """Whether the down tasks take the H of 9 .. 16 rows in ONE poll round that loads again
    only what is missing (``_poll_wave``), a thread's quads sharing the norm weights and
    the addresses of the first HN_PERIOD. Measured at 12 and 16 rows: a site of one-tile
    tasks gains 0.4 - 0.7 us; one with two tiles a task loses 0.2 - 0.4 us, and keeps
    ``c.poll``'s rounds."""
    return tiles == 1 and 8 < S <= 16 and S % HN_ROWS == 0


def hn_chunk(S: int, fold: bool) -> int:
    """H quads a thread polls and norms a round (``fold``: ``hn_folds``)."""
    ni = -(-S * Q_WAVE // WAVE)
    if fold:
        return ni
    return min(ni, HN_CHUNK) if ni <= HN_LIVE else HN_LIVE // 2


@flyc.jit
def _reload(r, off, n, words, stale):
    """The ``2 n`` words of a poll spec: loaded again on the lanes where ``stale``, into
    the registers of the old ones."""
    if stale:
        words = fx.Vector(
            bo.buffer_load(r, off, vec_width=2 * n, dtype=T.i32, cache_modifier=CM_DEV)
        )
    return words


def _poll_wave(c, specs):
    """``c.poll(specs)`` in one batch, whose wave waits as one and loads again only what
    is not current yet.

    Many rows make a re-poll of everything longer than the hand-off it waits for. Here
    the pairs that are current stay in their registers. The loop's exit is wave-uniform, so a re-poll's words take the registers of the ones
    before (a lane that left alone would keep its own: 4 VGPRs a two-pair spec more). A
    lane that has nothing current yet re-polls only its last spec, as in ``c.poll``: every
    lane has to need that one (no ``ok``)."""
    tag, oob = c.tag, fx.Int32(MASK_OOB // 4)
    oks = [sp[3] if len(sp) > 3 else None for sp in specs]
    assert oks[-1] is None
    rs = [rsrc(sp[0], MASK_OOB) for sp in specs]
    offs = [fx.Int32(sp[1]) * 2 for sp in specs]

    def unpack(v):
        out, e = [], 0
        for sp in specs:
            out.append([v[e + q] for q in range(2 * sp[2])])
            e += 2 * sp[2]
        return out

    def stale(ws):
        """Of each spec: a pair the lane needs is not current yet."""
        out = []
        for w, ok in zip(ws, oks):
            bad = w[1] != tag
            for q in range(3, len(w), 2):
                bad = bad | (w[q] != tag)
            out.append(bad if ok is None else bad & ok)
        return out

    def load(prev):
        words = []
        if prev is None:
            for sp, r, off, ok in zip(specs, rs, offs, oks):
                w = fx.Vector(
                    bo.buffer_load(
                        r,
                        off if ok is None else ok.select(off, oob),
                        vec_width=2 * sp[2],
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                words += [w[q] for q in range(2 * sp[2])]
            return fx.Vector.from_elements(words, fx.Int32)
        ws = unpack(prev)
        st = stale(ws)
        some = None  # something of this lane is current
        for w, bad, ok in zip(ws, st, oks):
            cur = ~bad if ok is None else ~bad & ok
            some = cur if some is None else some | cur
        for k, (sp, w) in enumerate(zip(specs, ws)):
            go = st[k] if k == len(specs) - 1 else st[k] & some
            w = _reload(rs[k], offs[k], sp[2], fx.Vector.from_elements(w, fx.Int32), go)
            words += [w[q] for q in range(2 * sp[2])]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = None
        for st in stale(unpack(v)):
            bad = st if bad is None else bad | st
        return ballot(bad) != 0

    got = unpack(_spin_masked(load, pending, 1))
    out = []
    for w, ok in zip(got, oks):
        vals = w[::2]
        out.append(vals if ok is None else [ok.select(x, fx.Int32(0)) for x in vals])
    return out


def _hn_items(c, g, i0, i1, fold=False):
    """The H quads of rounds [i0, i1) of the down staging: lane -> (ok, row, quad of
    the branch) of round i. A wave stages the K range it multiplies itself (its 5
    steps = quads [40 w, 40 w + 40) of every row): item lane + 32 i of the wave's
    S x 40, so it reads only its own LDS writes and needs no barrier for them."""
    nw = g.S * Q_WAVE
    out = []
    for i in range(i0, i1):
        if fold and i - i0 >= HN_PERIOD:
            ok, t, it = out[i - i0 - HN_PERIOD]
            out.append((ok, t + HN_ROWS, it))
            continue
        ix = fx.min(c.lane + i * WAVE, nw - 1)
        t = ix // Q_WAVE
        # (a multiple of HN_ROWS rows: every lane has an item in every round)
        ok = None if fold else c.lane + i * WAVE < nw
        out.append((ok, t, c.wave * Q_WAVE + ix - t * Q_WAVE))
    return out


def _hn_wn(r_wn, k0, items, fold=False):
    """The norm weights (4 f32) of each item's elements."""
    own = items[:HN_PERIOD] if fold else items
    ws = [_quad_f32(_ld2(r_wn, k0 // 2 + it * 2)) for _, _, it in own]
    return [ws[i % len(ws)] for i in range(len(items))]


def _hn_idx(g, k0, items):
    """Pair index of each item's first bf16 pair in the streams [S][5120 pairs]."""
    return [(g.T0 + t) * (HC_DIM // 2) + k0 // 2 + it * 2 for _, t, it in items]


def _h_spec(haddr, ix, ok):
    """The poll spec of an item: two bf16 pairs of the mailbox from pair ``ix``."""
    return (haddr, ix, 2) if ok is None else (haddr, ix, 2, ok)


def _hn_fetch(c, g, src, k0, items):
    """The 4 f32 of H of each item (a poll round for a mailbox source)."""
    kind, haddr = src[0], src[1]
    if kind == "embed":
        hvs = h_quads(c, src, [(t, it) for _, t, it in items])
        return [[hv[e] for e in range(4)] for hv in hvs]
    idx = _hn_idx(g, k0, items)
    if kind == "mb":
        got = c.poll([_h_spec(haddr, ix, it[0]) for ix, it in zip(idx, items)], 24)
        return [_quad_f32(gw) for gw in got]
    r_h = rsrc(haddr)
    return [_quad_f32(_ld2(r_h, ix)) for ix in idx]


def _rstd_word(c, g, kind, t, br):
    """LDS word of rstd[t, br] for this lane: the lane's copy of the task's branch
    (``_down_stage_hn``), or the [S][4] table of an embedding source
    (``base.src_rstd``)."""
    if kind == "embed":
        return g.RSTD + t * HC + br
    return g.RSTD + t * WAVE + c.lane


def _hn_put(c, g, t, it, hv, wn, r):
    """HN[t][it] := the normed values of one item."""
    o = g.HN + t * g.HN_STRIDE + it * 2
    fx.ptr_store(_norm_pair(hv[0], hv[1], wn[0], wn[1], r), c.xs + o)
    fx.ptr_store(_norm_pair(hv[2], hv[3], wn[2], wn[3], r), c.xs + (o + 1))


@flyc.jit
def _hn_store(c, g, kind, br, items, hvs, wns):
    """HN[t][quad] := the bf16 norm of the 4 elements ``hvs`` with norm weights
    ``wns`` and the row's rstd, for each of the thread's ``items``."""
    # every item's rstd is requested before the first store (LLVM keeps a load
    # behind the LDS stores traced before it: one LDS latency an item otherwise)
    rs = [fx.ptr_load(c.xs + _rstd_word(c, g, kind, it[1], br)) for it in items]
    for i in range_constexpr(len(items)):
        ok, t, it = items[i]
        r = rs[i]
        hv, wn = hvs[i], wns[i]
        if const_expr(ok is None):
            _hn_put(c, g, t, it, hv, wn, r)
        else:
            if ok:
                _hn_put(c, g, t, it, hv, wn, r)


@flyc.jit
def _down_stage_hn(c, g, src, r_wn, mixd, rg, br, tl, tlp):
    """LDS HN [S][2560] bf16 := the normed branch ``br`` of H (every wave the K range
    it multiplies: no barrier after it), and RSTD for that branch (with a barrier:
    a wave norms every row). "mb" / "global" sources: ONE poll round for the
    branch's sum-of-squares partials (a wave a row, a lane two partials a load) and
    the wave's part of H (a lane 4 elements a load; rounds past ``hn_chunk`` in
    further polls, so the registers they hold stay bounded: S > 16); "embed": the
    embedding rows. The tasks of row tile 0 publish rstd."""
    S = g.S
    kind = src[0]
    k0 = br * KSL
    ni = (S * Q_WAVE + WAVE - 1) // WAVE
    fold = hn_folds(S, g.PER)
    n0 = hn_chunk(S, fold)
    items = _hn_items(c, g, 0, n0, fold)
    # the norm weights of the thread's elements are requested before the poll
    wns = _hn_wn(r_wn, k0, items, fold)
    if const_expr(kind == "embed"):
        src_rstd(c, src, g.RSTD)  # ends with the barrier
        hvs = _hn_fetch(c, g, src, k0, items)
    else:
        _, haddr, skind, saddr, npart = src
        # the branch's sum-of-squares partials: a wave a row, a lane two adjacent
        # partials a load (64 a round); the waves without a row load nothing
        npl = (npart + 2 * WAVE - 1) // (2 * WAVE)
        rows = [r0 + c.wave for r0 in range(0, S, WAVES)]
        sidx, soks = [], []
        for row in rows:
            for i in range(npl):
                off = 2 * c.lane + 2 * WAVE * i
                soks.append((row < S) & (off < npart))
                sidx.append(
                    ((g.T0 + fx.min(row, S - 1)) * HC + br) * npart
                    + fx.min(off, npart - 2)
                )
        # ONE poll round: the partials, then the wave's part of H (the spec a lane
        # re-polls while nothing has arrived is the last one: a lane's own H)
        specs = []
        if const_expr(skind == "mb"):
            specs += [(saddr, sidx[j], 2, soks[j]) for j in range(len(sidx))]
        if const_expr(kind == "mb"):
            specs += [
                _h_spec(haddr, ix, it[0])
                for ix, it in zip(_hn_idx(g, k0, items), items)
            ]
        if const_expr(fold and kind == "mb"):
            got = _poll_wave(c, specs)
        else:
            got = c.poll(specs, 24) if specs else []
        if const_expr(TL_ARR in tlp):
            c.stamp(tl + TL_ARR)
        if const_expr(skind == "mb"):
            svals = [
                got[j][0].bitcast(fx.Float32) + got[j][1].bitcast(fx.Float32)
                for j in range(len(sidx))
            ]
            got = got[len(sidx) :]
        else:
            r_ss = rsrc(saddr)
            svals = []
            for j in range_constexpr(len(sidx)):
                w = fx.Vector(bo.buffer_load(r_ss, sidx[j], vec_width=2, dtype=T.f32))
                svals.append(w[0] + w[1])
        if const_expr(kind == "mb"):
            hvs = [_quad_f32(gw) for gw in got]
        else:
            hvs = _hn_fetch(c, g, src, k0, items)
        for ci in range_constexpr(len(rows)):
            # wave-uniform: only the waves with a row reduce
            if rows[ci] < S:
                acc = fx.Float32(0.0)
                for i in range_constexpr(npl):
                    j = ci * npl + i
                    acc = acc + soks[j].select(svals[j], fx.Float32(0.0))
                # a copy a lane: the readers' 32 lanes then load 32 words, not one
                fx.ptr_store(
                    hw_rsq(wave_sum(acc) * (1.0 / HIDDEN) + EPS),
                    c.xs + (g.RSTD + rows[ci] * WAVE + c.lane),
                )
        c.barrier()
    if rg == 0:
        if c.tid < S:
            rv = fx.ptr_load(c.xs + _rstd_word(c, g, kind, c.tid, br))
            c.put(
                mixd,
                (GATE_SLOT * g.ROWS + g.T0 + c.tid) * HC_LOWRANK + RSTD_PAIR + br,
                rv,
                False,
            )
    _hn_store(c, g, kind, br, items, hvs, wns)
    for i0 in range_constexpr(n0, ni, n0):
        more = _hn_items(c, g, i0, min(i0 + n0, ni))
        wn2 = _hn_wn(r_wn, k0, more)
        _hn_store(c, g, kind, br, more, _hn_fetch(c, g, src, k0, more), wn2)


@flyc.jit
def _down_emit(c, g, mixd, injp, rg, br, tile, wave0):
    """The partials of row tile ``rg`` from exchange slot ``tile``: value v = (row t,
    weight row r) on thread v of the waves from ``wave0`` on (rounds of 512; a wave
    without values skips): the fp32 sum over the 16 waves -> ``mixd`` pair
    4 (t 320 + i) + br (``g.SUMS``: the branch-3 task polls the three other partials,
    sums in branch order and publishes tt instead). The inject tile (4 rows): -> ``injp``
    slot ``br``, and its branch-3 task polls the three other partials, sums in
    branch order and publishes the combine gate."""
    S, nct = g.S, g.NCT
    nv = 16 * S
    ps = fresh(c.tid0)
    for i in range_constexpr((nv + THREADS - 1) // THREADS):
        off = i * THREADS - wave0 * WAVE
        v0 = c.wave * WAVE + off
        if (v0 >= 0) & (v0 < nv):
            v = ps + off
            # (16 S is below a wave's 32 values when S = 1: a row a lane half)
            ok = v < nv
            vc = fx.min(v, nv - 1)
            t = _div(vc, 16)
            r = _mod(vc, 16)
            own = c.red_rows(0, WAVES, r, t, tile, nct)
            if rg < DOWN_TILES:
                i0 = ((g.T0 + t) * HC_LOWRANK + rg * 16 + r) * KS
                if const_expr(not g.SUMS):
                    if ok:
                        c.put(mixd, i0 + br, own)
                else:
                    if br < KS - 1:
                        if ok:
                            c.put(mixd, i0 + br, own)
                    else:
                        w = c.poll([(mixd, i0, 2, ok), (mixd, i0 + 2, 1, ok)])
                        d = w[0][0].bitcast(fx.Float32) + w[0][1].bitcast(fx.Float32)
                        d = (d + w[1][0].bitcast(fx.Float32)) + own
                        a = d * (1.0 / HC)
                        y = a * sigmoid(a)
                        yn = xshfl(y, 1)  # weight row r + 1
                        if ok & ((r & 1) == 0):
                            o = (
                                (TT_SLOT * g.ROWS + g.T0 + t) * HC_LOWRANK
                                + rg * 8
                                + _div(r, 2)
                            )
                            c.put_bf(mixd, o, y, yn, False)
            else:
                ok = ok & (r < HC)
                if br < KS - 1:
                    if ok:
                        c.put(injp, (br * g.ROWS + g.T0 + t) * HC + r, own)
                else:
                    rc = ok.select(r, fx.Int32(0))
                    got = c.poll(
                        [
                            (injp, (s * g.ROWS + g.T0 + t) * HC + rc, 1, ok)
                            for s in range(KS - 1)
                        ]
                    )
                    d = got[0][0].bitcast(fx.Float32)
                    for s in range_constexpr(1, KS - 1):
                        d = d + got[s][0].bitcast(fx.Float32)
                    gate = fx.Float32(2.0) * sigmoid((d + own) * (1.0 / HC))
                    if ok:
                        c.put(injp, (GATE_SLOT * g.ROWS + g.T0 + t) * HC + r, gate)


def _down_units(c, g, layer, p_down, p_inj, rg, step0):
    """The wave's 5 weight steps of row tile ``rg``, in flight (no traffic for a tile
    past the site's last)."""
    if g.inject:
        is_inj = rg == DOWN_TILES
        addr = is_inj.select(c.ptr(layer, p_inj), c.ptr(layer, p_down))
        row = is_inj.select(c.m & (HC - 1), rg * 16 + c.m)
        nb = is_inj.select(fx.Int32(HC * HC_DIM * 2), fx.Int32(HC_LOWRANK * HC_DIM * 2))
        if g.PER * (g.D // KS) > g.TILES:
            nb = (rg < g.TILES).select(nb, fx.Int32(0))
        r_w = rsrc(addr, fx.Int64(nb))
    else:
        row = rg * 16 + c.m
        r_w = rsrc(c.ptr(layer, p_down), HC_LOWRANK * HC_DIM * 2)
    base = fresh(row * (HC_DIM // 2) + c.h * 8 + step0 * 16) & 0x1FFFFFFF
    return [
        unit_bf16(
            c,
            r_w,
            None,
            e,
            HC_DIM,
            _brow(c, g.HN, g.HN_STRIDE, (c.wave * DN_STEPS + e) * 32),
            base=base,
        )
        for e in range(DN_STEPS)
    ]


@flyc.jit
def _mix_down(c, g, layer, hc, src, p_norm, p_down, p_inj, k, tl, tlp):
    """Down task ``k`` of this CTA: row tiles ``PER (k // 4)`` .., branch k % 4."""
    nct = g.NCT
    rg = _div(k, KS) * g.PER
    br = _mod(k, KS)
    step0 = (
        br * (KSL // 32) + c.wave * DN_STEPS
    )  # this wave's first 32-K step of the row
    mixd = c.mb(layer, hc + ".mixd")
    # ---- the weights first: the wave's 5 steps a tile in flight before any poll
    tiles = [
        _down_units(c, g, layer, p_down, p_inj, rg + j, step0) for j in range(g.PER)
    ]
    # ---- the residual stream's branch, normed, into LDS
    _down_stage_hn(c, g, src, rsrc(c.ptr(layer, p_norm)), mixd, rg, br, tl, tlp)
    if const_expr(TL_HN in tlp):
        c.stamp(tl + TL_HN)
    # ---- multiply; the 16 waves' accumulators through the exchange slots
    accs = _chain(c, tiles, nct)
    for j in range_constexpr(g.PER):
        c.store_acc(accs[j], j, nct)
    if const_expr(TL_MM in tlp):
        c.stamp(tl + TL_MM)
    c.barrier()
    injp = c.mb(layer, hc + ".injp")
    if const_expr(g.PER == 1):
        _down_emit(c, g, mixd, injp, rg, br, 0, 0)
    else:
        # the tiles' values side by side on the waves, where they fit
        nw = -(-16 * g.S // WAVE)
        for j in range_constexpr(g.PER):
            if rg + j < g.TILES:
                w0 = j * nw if g.PER * nw <= WAVES else 0
                _down_emit(c, g, mixd, injp, rg + j, br, j, w0)
    if const_expr(TL_PART in tlp):
        c.stamp(tl + TL_PART)


# ====================================================================== up
def _up_units(c, g, layer, p_up, cg, wlive):
    """The 10 weight steps of an up task wave, in flight (80 VGPRs): WMMA row M is
    weight row (M // 4) * 2560 + 4 cg + M % 4 (branch M // 4, column 4 cg + M % 4)."""
    j0 = cg * UP_COLS
    r_wu = c.rsrc_if(c.ptr(layer, p_up), wlive, HC_DIM * HC_LOWRANK * 2)
    row = (c.m >> 2) * HIDDEN + j0 + (c.m & 3)
    base = fresh(row * (HC_LOWRANK // 2) + c.h * 8) & 0x1FFFFFFF
    return [
        unit_bf16(
            c,
            r_wu,
            None,
            s,
            HC_LOWRANK,
            _brow(c, g.TACT, g.TACT_STRIDE, 32 * s),
            base=base,
        )
        for s in range(UP_STEPS)
    ]


def _up_hn(c, g, layer, hc, src, p_norm, cg, wlive):
    """This lane's normed streams hn[ct][lane branch 0 / 1][column] of an up task
    wave: rows t = m + 16 ct (clamped), branches 2 h and 2 h + 1, columns 4 cg .. 4 cg + 3 (the
    residual words and rstd in one poll round)."""
    S, nct = g.S, g.NCT
    j0 = cg * UP_COLS
    r_wn = rsrc(c.ptr(layer, p_norm))
    brs = [c.h * 2, c.h * 2 + 1]
    wns = [_quad_f32(_ld2(r_wn, (b * HIDDEN + j0) // 2)) for b in brs]
    kind, haddr = src[0], src[1]
    mixd = c.mb(layer, hc + ".mixd")
    one = fx.Float32(1.0)
    hn = []
    for ct in range_constexpr(nct):
        t = fx.min(c.m + 16 * ct, S - 1)
        okt = wlive & (c.m + 16 * ct < S)
        hspecs = [
            (haddr, (g.T0 + t) * (HC_DIM // 2) + (b * HIDDEN + j0) // 2, 2, okt)
            for b in brs
        ]
        # the lane's two branches' rstd are adjacent pairs: one load
        rspec = (
            mixd,
            (GATE_SLOT * g.ROWS + g.T0 + t) * HC_LOWRANK + RSTD_PAIR + brs[0],
            2,
            okt,
        )
        if kind == "mb":
            got = c.poll(hspecs + [rspec])
            hq = [_quad_f32(got[bi]) for bi in range(2)]
            rs = [got[2][bi].bitcast(fx.Float32) for bi in range(2)]
        else:
            if kind == "global":
                r_h = rsrc(haddr)
                hq = [_quad_f32(_ld2(r_h, sp[1])) for sp in hspecs]
            else:
                hv = h_quads(c, src, [(t, j0 // 4)])[0]
                hq = [[hv[e] for e in range(4)]] * 2
            got = c.poll([rspec])
            rs = [got[0][bi].bitcast(fx.Float32) for bi in range(2)]
        # pinned (an opaque move): LLVM would otherwise sink the norm below the
        # barrier, into the part that runs after the partials have arrived
        hn.append(
            [
                [
                    _pin(bf16_round(hq[bi][e] * rs[bi] * (one + wns[bi][e])))
                    for e in range(4)
                ]
                for bi in range(2)
            ]
        )
    return hn


@flyc.jit
def _up_take_tt(c, g, mixd):
    """LDS TACT := the tt the down side published (``g.SUMS``): thread q (rounds of 512)
    takes the bf16 pairs 2 q, 2 q + 1 of [S][160] in one load, all in one poll round."""
    half = HC_LOWRANK // 2
    nq = g.S * half // 2
    qs = [c.tid + i * THREADS for i in range(-(-nq // THREADS))]
    at = [fx.min(q, nq - 1) for q in qs]
    ts = [q // (half // 2) for q in at]
    ps = [(q - t * (half // 2)) * 2 for q, t in zip(at, ts)]
    got = c.poll(
        [
            (mixd, (TT_SLOT * g.ROWS + g.T0 + t) * HC_LOWRANK + p, 2, q < nq)
            for q, t, p in zip(qs, ts, ps)
        ]
    )
    for j in range_constexpr(len(qs)):
        if qs[j] < nq:
            o = g.TACT + ts[j] * g.TACT_STRIDE + ps[j]
            fx.ptr_store(got[j][0].bitcast(fx.Float32), c.xs + o)
            fx.ptr_store(got[j][1].bitcast(fx.Float32), c.xs + (o + 1))


@flyc.jit
def _up_stage_tt(c, g, mixd, tl, tlp):
    """LDS TACT [S][320] bf16 := tt = bf16(silu(d / 4)), d the sum of the 4 branch
    partials of a value (``mixd`` pairs 4 v .. 4 v + 3, v = t * 320 + i; summed in
    branch order). Thread v (rounds of 512) holds value v, its partials in two loads; a
    lane pair (l, l ^ 1) holds the bf16 pair (i, i + 1), which its even lane stores.
    ``TT_CHUNK`` values a lane a poll round. (``g.SUMS``: the down side did all that,
    ``_up_take_tt``.) Ends with the barrier."""
    nv = g.S * HC_LOWRANK
    first = g.T0 * HC_LOWRANK  # the site's value of the die's first row
    if const_expr(g.SUMS):
        _up_take_tt(c, g, mixd)
        if const_expr(TL_DARR in tlp):
            c.stamp(tl + TL_DARR)
    ni = 0 if g.SUMS else (nv + THREADS - 1) // THREADS
    for i0 in range_constexpr(0, ni, TT_CHUNK):
        vs = [c.tid + i * THREADS for i in range(i0, min(i0 + TT_CHUNK, ni))]
        got = c.poll(
            [(mixd, (first + v) * KS + 2 * e, 2, v < nv) for v in vs for e in range(2)],
            2 * TT_CHUNK,
        )
        if const_expr(i0 == 0 and TL_DARR in tlp):
            c.stamp(tl + TL_DARR)
        for j in range_constexpr(len(vs)):
            w = [got[2 * j + b // 2][b % 2].bitcast(fx.Float32) for b in range(KS)]
            d = ((w[0] + w[1]) + w[2]) + w[3]
            a = d * (1.0 / HC)
            y = a * sigmoid(a)
            yn = xshfl(y, 1)  # value v + 1: the other element of the bf16 pair
            v = vs[j]
            if (v < nv) & ((c.lane & 1) == 0):
                t = v // HC_LOWRANK
                fx.ptr_store(
                    bf16_pair(y, yn),
                    c.xs + (g.TACT + t * g.TACT_STRIDE + _div(v - t * HC_LOWRANK, 2)),
                )
    c.barrier()


@flyc.jit
def _up_codes(c, g, mixx, u, cg, wlive, x):
    """The wave's 4 columns ``x`` (lane (n, h): row n, for both h) -> ``a.mixx`` as FP8 codes
    (``layout.mixx_codes``): one pair a row. A row's scale needs the maxima of the site's 40
    up tasks: the waves leave theirs in LDS, wave t reduces row t and publishes the task's
    partial, and only then waits for the row's 40. An up task waits for nothing else of
    another up task, so that cannot deadlock. Two LDS barriers, for every wave.

    The code is that of ``per_token_group_quant_fp8`` on the bf16 values; no clamp, as every
    |x| is at most the row's max."""
    assert UP_TASKS == LY.MIX_UPS and UP_TASKS % 2 == 0
    S, n = g.S, c.m
    words = [
        bf16_pair(x[0], x[1]).bitcast(fx.Int32),
        bf16_pair(x[2], x[3]).bitcast(fx.Int32),
    ]
    mag = fx.max(bf16_mag(words[0]), bf16_mag(words[1])) << 16  # (as fp32 bits)
    if (n < S) & (c.h == 0):
        fx.ptr_store(
            wlive.select(mag, fx.Int32(0)), c.xi + (g.UMAX + n * WAVES + c.wave)
        )
    c.barrier()
    if c.wave < S:
        t = g.T0 + c.wave
        own = wave_umax(fx.ptr_load(c.xi + (g.UMAX + c.wave * WAVES + n)))
        if c.lane == 0:
            c.put(mixx, LY.mixx_amax(g.ROWS, t, u), own, split=False)
        half = UP_TASKS // 2
        at = LY.mixx_amax(g.ROWS, t, fx.min(c.lane, half - 1) * 2)
        part = c.poll([(mixx, at, 2, c.lane < half)])[0]
        top = wave_umax(fx.max(part[0], part[1]))
        scale, inv1 = fp8_scale(top.bitcast(fx.Float32))
        if c.lane == 0:
            fx.ptr_store(inv1, c.xs + (g.UINV + c.wave))
        if (u == 0) & (c.lane == 0):
            c.put(mixx, LY.mixx_scale(g.ROWS, t), scale, split=False)
    c.barrier()
    inv = fx.ptr_load(c.xs + (g.UINV + fx.min(n, S - 1)))
    code = fp8_quant4([v for w in words for v in bf2_f32(w)], inv, clamp=False)
    if wlive & (n < S) & (c.h == 0):  # at most 16 lanes x 8 B
        c.put(mixx, LY.mixx_code(g.T0 + n, cg), code, split=False)


@flyc.jit
def _up_finish(c, g, mixx, x_out, units, hn, u, cg, wlive, codes):
    """The up projection of the wave's 4 columns x 4 branches (10 chained WMMAs), the
    sigmoid gate, the product with hn and the branch mean, all in the wave: lane
    (n, h) holds row t = n of branches 2 h (accumulator VGPRs 0..3) and 2 h + 1
    (4..7), lane ^ 16 the other two branches. Lanes h = 0 publish (``codes``: ``_up_codes``)."""
    S, nct = g.S, g.NCT
    j0 = cg * UP_COLS
    acc = _chain(c, [units], nct)[0]
    for ct in range_constexpr(nct):
        t = c.m + 16 * ct
        part = []
        for e in range_constexpr(UP_COLS):
            p0 = sigmoid(acc[ct][e]) * hn[ct][0][e]
            p1 = sigmoid(acc[ct][UP_COLS + e]) * hn[ct][1][e]
            s2 = p0 + p1
            part.append((s2 + xshfl(s2, 16)) * (1.0 / HC))
        if const_expr(codes):
            assert nct == 1 and x_out is None and S <= WAVES
            _up_codes(c, g, mixx, u, cg, wlive, part)
        else:
            if wlive & (t < S) & (c.h == 0):
                for e in range_constexpr(UP_COLS // 2):
                    i = (g.T0 + t) * (HIDDEN // 2) + j0 // 2 + e
                    c.put_bf(mixx, i, part[2 * e], part[2 * e + 1], False)
                    if const_expr(x_out is not None):
                        bo.buffer_store(
                            bf16_pair(part[2 * e], part[2 * e + 1]).bitcast(fx.Int32),
                            rsrc(x_out),
                            i,
                        )


@flyc.jit
def _mix_up(c, g, layer, hc, src, p_norm, p_up, x_out, u, tl, tlp):
    """Up task ``u`` of this CTA: wave w takes output columns [4 cg, 4 cg + 4), cg =
    u * 16 + w, of the 4 branches."""
    mixd, mixx = c.mb(layer, hc + ".mixd"), c.mb(layer, hc + ".mixx")
    cg = u * WAVES + c.wave
    wlive = cg < UP_GROUPS
    cg = wlive.select(cg, fx.Int32(0))
    units = _up_units(c, g, layer, p_up, cg, wlive)
    hn = _up_hn(c, g, layer, hc, src, p_norm, cg, wlive)
    _up_stage_tt(c, g, mixd, tl, tlp)
    if const_expr(TL_TT in tlp):
        c.stamp(tl + TL_TT)
    # a layer's block input for the FP8 projections; the final mixer's goes to ``x_out``
    codes = LY.mixx_codes(c.key) and hc == "a" and x_out is None
    _up_finish(c, g, mixx, x_out, units, hn, u, cg, wlive, codes)
    if const_expr(TL_X in tlp):
        c.stamp(tl + TL_X)


# ====================================================================== the stage
def _site(c, inject, tiles, dies):
    """``mix_geom`` of the rows this CTA works on: the site's, or with ``dies=2`` its die's
    half of them, from row T0 on."""
    if dies == 1:
        return mix_geom(c.S, inject, tiles)
    assert dies == LY.DIES and c.S % dies == 0
    g = mix_geom(c.S // dies, inject, tiles)
    assert g.END <= c.M.PERS
    g.ROWS, g.T0 = c.S, c.die * g.S
    return g


def _task(c, base, n, mode, dies):
    """This CTA's task index in the part of a site placed at ``base``, ``n`` tasks (``dies=2``:
    at die slot ``base`` of either die, without wrapping)."""
    if dies == 1:
        return c.placed(base, mode)
    assert mode == "die" and 0 <= base <= LY.DIE_CTAS - n, (base, n, mode)
    return ((c.dslot & (LY.DIE_CTAS - 1)) + (LY.DIE_CTAS - base)) % LY.DIE_CTAS


@flyc.jit
def stage_mix(
    c,
    layer,
    hc,
    src,
    p_norm,
    p_down,
    p_up,
    p_inj=None,
    x_out=None,
    base=0,
    mode="die",
    tl=TL_MIX,
    tlp=TL_ALL,
    base_up=None,
    tiles=1,
    dies=1,
):
    """The HC mixer site ``hc`` ("a" / "m") of pointer-table row ``layer``:
    x[t] = mean_b sigmoid(W_up silu(W_down hn[t] / 4))_b * hn[t]_b -> mailbox
    ``<hc>.mixx`` [S][2560] (bf16 pairs; or FP8 codes: ``layout.mixx_codes``), and the
    combine gate of the site's later
    ``combine_rows`` -> ``<hc>.injp`` slot 9.

    ``src``: the residual streams, ``(kind, addr, ssq_kind, ssq_addr, nparts)`` (kind
    "mb" / "global") or ``("embed", table)`` (``base.py``, residual sources).
    ``p_norm`` / ``p_down`` / ``p_up`` / ``p_inj``: the site's ``layout.P_HC*`` slots;
    ``p_inj=None``: no combine (the final mixer). ``x_out``: a global bf16 [S][2560]
    buffer that also gets x (the final mixer's ``G_FIN_OUT``).

    ``base`` / ``mode`` / ``base_up`` / ``tiles`` / ``dies`` (``MixPlace``): the placement. The down
    tasks (84; 44 with ``tiles=2``, two row tiles a task) are placed at ``base``, the 40
    up tasks at ``base_up``, default behind them. With "die" they fill consecutive slots
    of one cache die: keep both ranges on one die, and apart. ``dies=2``: both dies run
    the site, at the same slots, each for half of the rows. ``tl`` / ``tlp``: first
    timeline point and the enabled points of the site's stamps (a stamping build)."""
    assert dies == 1 or src[0] != "embed"  # (its rstd table is by the launch's rows)
    g = _site(c, p_inj is not None, tiles, dies)
    k = _task(c, base, g.D, mode, dies)
    u = _task(c, base + g.D if base_up is None else base_up, g.U, mode, dies)
    if k < g.D:
        _mix_down(c, g, layer, hc, src, p_norm, p_down, p_inj, k, tl, tlp)
    if u < g.U:
        _mix_up(c, g, layer, hc, src, p_norm, p_up, x_out, u, tl, tlp)


def _ask(addr):
    """Prefetch the L2 line at ``addr``: nothing returns and nothing waits for it."""
    p = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(addr)))
    rocdl.global_prefetch(
        p.result, cache_policy=ir.IntegerAttr.get(T.i32, AHEAD_POLICY)
    )


@flyc.jit
def _ask_down(c, g, down, inj, k):
    """The lines of down task ``k``: 16 rows (the inject tile: 4) x 40 lines a tile."""
    row_lines, per = HC_DIM * 2 // LINE, KSL * 2 // LINE
    br = _mod(k, KS)
    for j in range_constexpr(g.PER):
        rg = _div(k, KS) * g.PER + j
        row0, rows, base = rg * 16, fx.Int32(16), down
        if const_expr(g.inject):
            is_inj = rg == DOWN_TILES
            row0 = is_inj.select(fx.Int32(0), row0)
            rows = is_inj.select(fx.Int32(HC), rows)
            base = is_inj.select(inj, down)
        rows = (rg < g.TILES).select(rows, fx.Int32(0))
        for i in range_constexpr(-(-16 * per // THREADS)):
            q = c.tid + i * THREADS
            row = q // per
            if row < rows:
                line = (row0 + row) * row_lines + br * per + q - row * per
                _ask(base + fx.Int64(line) * LINE)


@flyc.jit
def _ask_up(c, up, u):
    """The lines of up task ``u``: 64 rows of 640 B in a piece, one a branch."""
    row_lines, per = HC_LOWRANK * 2 // LINE, WAVES * UP_COLS * HC_LOWRANK * 2 // LINE
    for i in range_constexpr(-(-HC * per // THREADS)):
        q = c.tid + i * THREADS
        if q < HC * per:
            b = q // per
            line = (b * HIDDEN + u * WAVES * UP_COLS) * row_lines + q - b * per
            _ask(up + fx.Int64(line) * LINE)


@flyc.jit
def mix_ahead(
    c,
    layer,
    part,
    p_down,
    p_up,
    p_inj=None,
    base=0,
    mode="die",
    base_up=None,
    tiles=1,
    dies=1,
):
    """The CTAs of a later ``stage_mix`` with the same arguments prefetch the weight
    lines that their own ``part`` ("down" / "up") tasks will load. The same CTAs, not idle
    ones: those would fill the L2, but not the TLB of the CTA that loads. Call it a stage
    or two ahead."""
    assert part in ("down", "up"), part
    g = _site(c, p_inj is not None, tiles, dies)
    if const_expr(part == "down"):
        k = _task(c, base, g.D, mode, dies)
        down = c.ptr(layer, p_down)
        inj = c.ptr(layer, p_inj) if g.inject else None
        if k < g.D:
            _ask_down(c, g, down, inj, k)
    else:
        u = _task(c, base + g.D if base_up is None else base_up, g.U, mode, dies)
        up = c.ptr(layer, p_up)
        if u < g.U:
            _ask_up(c, up, u)


# ====================================================================== combine
def _add(a, b):
    return a + b


@flyc.jit
def combine_fetch(c, layer, hc, src, rg, q=None, tpt=THREADS, live=None):
    """First half of ``combine_rows``: the inputs that do not depend on the block
    output, i.e. each thread's residual word and combine gate (one poll round a
    round of ``tpt`` threads). A producer whose waves are free before its block
    output exists calls this early and ``combine_apply`` once it has the output.
    -> ``pre``: a tuple a round, for ``combine_apply`` only."""
    S = c.S
    assert tpt % WAVE == 0
    injp = c.mb(layer, hc + ".injp")
    q0 = c.tid if q is None else q
    nq = 32 * S
    pre = []
    for i in range_constexpr((nq + tpt - 1) // tpt):
        qq = q0 + i * tpt
        # wave-uniform: a wave is one row, the waves past the rows skip
        wok = uniform(qq) < nq
        if const_expr(live is not None):
            wok = wok & live
        qc = fx.min(qq, nq - 1)
        t = _div(qc, 32)
        b = _div(_mod(qc, 32), 8)
        p = _mod(qc, 8)
        row = b * HIDDEN + rg * 16 + p * 2
        hi = t * (HC_DIM // 2) + row // 2
        hw = fx.Int32(0)
        gt = fx.Float32(0.0)
        if wok:
            gspec = (injp, (GATE_SLOT * S + t) * HC + b, 1)
            # one poll round: the residual word and the gate
            if const_expr(src[0] == "mb"):
                got = c.poll([(src[1], hi, 1), gspec])
                hw, gt = got[0][0], got[1][0].bitcast(fx.Float32)
            else:
                hw = h_words(c, src, t, [row // 2])[0]
                gt = c.poll([gspec])[0][0].bitcast(fx.Float32)
        pre.append((wok, t, b, p, hi, hw, gt))
    return pre


@flyc.jit
def combine_apply(c, pre, rg, block_val, dst, dst_ssq, out_global=False):
    """Second half of ``combine_rows`` (same ``rg`` and threads as the
    ``combine_fetch`` that returned ``pre``): the new streams and their partials."""
    for i in range_constexpr(len(pre)):
        wok, t, b, p, hi, hw, gt = pre[i]
        if wok:
            h0, h1 = bf2_f32(hw)
            v0, v1 = block_val(p, t)
            # SGLang's block output is a bf16 tensor, and its combine kernel contracts
            # the multiply-add (hipcc): bf16(fma(gate, bf16(y), h))
            o0 = bf16_round(fmath.fma(gt, bf16_round(v0), h0))
            o1 = bf16_round(fmath.fma(gt, bf16_round(v1), h1))
            ss = o0 * o0 + o1 * o1
            for off in (4, 2, 1):
                ss = xred(ss, off, _add)
            c.put_bf(dst, hi, o0, o1)
            if const_expr(out_global):
                bo.buffer_store(bf16_pair(o0, o1).bitcast(fx.Int32), rsrc(c.h_out), hi)
            if p == 0:
                si = (t * HC + b) * LY.NPART + rg
                c.put(dst_ssq, si, ss)
                if const_expr(out_global):
                    bo.buffer_store(ss, rsrc(c.gptr(LY.G_HOUT_SSQ)), si)


@flyc.jit
def combine_rows(
    c,
    layer,
    hc,
    src,
    rg,
    block_val,
    dst,
    dst_ssq,
    out_global=False,
    q=None,
    tpt=THREADS,
    live=None,
):
    """The HC combine of the 16 block-output columns [16 rg, 16 rg + 16) for every row
    and branch: ``dst[t, b 2560 + 16 rg + r] = bf16(fma(gate[t, b], y[t, 16 rg + r],
    H))`` (bf16 pairs of mailbox ``dst``), with the gate the site's mixer published
    (``<hc>.injp`` slot 9), plus the sum of squares of the 16 new values of every
    (row, branch): partial ``rg`` of ``dst_ssq`` [S][4][160] (fp32), which the next
    mixer's RMS norm reads instead of a pass over the streams.

    Called by a producer stage for each of its row tiles, on the ``tpt`` threads that
    share the tile (``q``: the thread's index among them, default the thread id;
    ``tpt`` a multiple of 32; ``live``: a condition, e.g. an ``Emit``'s). Thread q
    (rounds of ``tpt``) owns row t = q // 32, branch (q % 32) // 8 and column pair
    p = q % 8 (a wave = one row; the waves past the rows skip), so a GEMM driver's
    emitter passes ``q=e.q, tpt=e.tpt``. ``block_val(p, t) -> (v0, v1)``: fp32 block
    output columns 16 rg + 2 p, + 1 of row t (called only on the waves that hold a
    row; rounded to bf16 here, as the block output tensor of SGLang's combine is).
    ``src``: the streams the site's mixer read. ``out_global``: also store the new
    streams to the launch's ``h_out`` and the partials to ``G_HOUT_SSQ`` (the last
    layer of a launch).

    = ``combine_fetch`` (the polls) + ``combine_apply``: a producer can run the
    first before its block output exists."""
    pre = combine_fetch(c, layer, hc, src, rg, q, tpt, live)
    combine_apply(c, pre, rg, block_val, dst, dst_ssq, out_global)
