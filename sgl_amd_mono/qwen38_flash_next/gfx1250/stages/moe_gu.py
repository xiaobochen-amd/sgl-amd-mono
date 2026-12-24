# SPDX-License-Identifier: Apache-2.0
"""MoE expert gate/up stage of the gfx1250 launch.

For every expert slot of the step (the union of the rows' top-10 + the shared expert) the gate and up
projections of all S rows, ``silu(g) * u``, requantized to MXFP8 and published for the routed
(row, expert) pairs only: the ``mid`` hand-off (``moe_route.MID_*``).

Numerics are stock SGLang's on gfx1250 (aiter's A8W4 grouped MoE, stage-1 kernel
``mxfp4_tdm_fp8_t64x256x128_w1x4_*_K2560_e513_act1_q1r4``): MXFP8 activations x MXFP4 weights through
``v_wmma_scale_f32_16x16x128_f8f6f4``, reading SGLang's FusedMoE ``w13_weight`` / ``w13_weight_scale``
in place (GUGU rows, 16x16 tile shuffle, n32k4 scales), the 20 K chunks chained through
one accumulator in ascending K as aiter's kernel chains them, its epilogue
``g * (0.5 * (1 + tanh(g / 2))) * u`` (``v_tanh_f32``), the block amax over the 32 channels of an MX
block, ``emit_mx_e8m0_scale(RoundUp, FP8_E4M3)`` and ``v_cvt_scalef32_pk8_fp8_f32``.

Tasks. A wave takes one (slot, super-row) = 32 interleaved w13 rows = 16 channels (two 16-row WMMA tiles
sharing the n32k4 scale dword), all rows as the WMMA's N columns. The two waves of a "pair" take the two
super-rows of one MX block (32 channels); the block amax is the only thing they exchange (LDS). A CTA
has 8 pairs; block task ``i = slot' * 20 + block`` (slot' 0 = the shared expert, 1 + s = routed slot s)
runs in round ``i // 2048`` on pair ``(i // 256) % 8`` of the CTA at position ``i % 256`` (positions
0..127 on one cache die, 128..255 on the other, XCDs interleaved). Pad rows (channels 640..767) are
never read: 1.64 MB + 0.10 MB of scales an expert.

The expert stream runs at the device's memory rate, and so does the down stage's: together they are most of the
MoE block, so the memory must not idle between them. A wave without a task (more than half of a CTA's at S <= 4)
loads down weights meanwhile (``down_early``): what some CTAs have more of than others once the CTA's last gate/up
load is out, the rest behind its ``mid`` records. (Not earlier: a CTA's memory pipeline is first in, first out,
and records that wait behind weights hold up every consumer.)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from .. import layout as LY
from ..base import CM_NT, WAVES, fresh, rsrc, uniform
from . import moe_down
from .moe_route import (
    HIDDEN,
    MID_CODE,
    MID_DW,
    MID_PAIR,
    WAVE,
    X_CHUNKS,
    XQ_STRIDE,
    XS_STRIDE,
    all_rank_weights,
    cat,
    e8m0_round_up,
    ld4,
    lds4,
    max_slots,
    moe_lds,
    moe_state,
    ranks,
    route_ids,
    row_ranks,
    s4_stamp,
    slot_expert,
    tables,
    union,
)

INTER = 640
INTER_PAD = 768
GU_BLOCKS = INTER // 32  # MX blocks (= block tasks) an expert
GU_BYTES = (
    2 * INTER_PAD * (HIDDEN // 2)
)  # packed FP4 bytes of an expert's w13 (1536 rows x 1280 B)
GU_SBYTES = (
    2 * INTER_PAD // 32
) * HIDDEN  # n32k4 scale bytes of an expert (48 super-rows x 2560 B)
TILE_WORDS = 16 * (HIDDEN // 2) // 4  # dwords of a 16-row tile
SR_SWORDS = HIDDEN // 4  # scale dwords of a super-row
PAIRS = WAVES // 2  # block tasks a CTA a round
POSITIONS = 256
GU_WINDOW = 4  # K chunks in flight a wave (4 x b128 + 1 scale dword each: 8.7 KB)
FLT_MAX = 3.4028234663852886e38


def gu_position(bid):
    """CTA ``bid``'s position 0..255 in the task order: 0..127 = the die of XCDs {0, 5, 6, 7}, 128..255 =
    {1, 2, 3, 4} (``bid % 8`` is the XCD), consecutive positions on consecutive XCDs of the die."""
    xcd = bid & 7
    die = (xcd >= 1) & (xcd <= 4)
    a = die.select(xcd - 1, (xcd == 0).select(fx.Int32(0), xcd - 4))
    return die.select(fx.Int32(128), fx.Int32(0)) + (bid >> 3) * 4 + a


def position_host(bid):
    xcd = bid & 7
    die = 1 <= xcd <= 4
    a = xcd - 1 if die else (0 if xcd == 0 else xcd - 4)
    return (128 if die else 0) + (bid >> 3) * 4 + a


def silu_mul(g, u):
    """aiter's stage-1 epilogue (``batched_silu_swiglu``, silu, limit = inf): the clamps are kept (they are
    the identity on finite values), then g * (0.5 * (1 + tanh(g / 2))) * u."""
    g = fx.minnumf(fx.Float32(g), fx.Float32(float("inf")))
    u = fx.Float32(rocdl.fmed3(T.f32, fx.Float32(u).ir_value(), fx.Float32(float("-inf")).ir_value(),
                               fx.Float32(float("inf")).ir_value()))  # fmt: skip
    th = fx.Float32(rocdl.tanh(T.f32, (g * fx.Float32(0.5)).ir_value()))
    sig = fx.Float32(0.5) * (fx.Float32(1.0) + th)
    return g * sig * u


def amax_tree(vals):
    """max |v| as aiter's ``emit_amax_e8m0_native_scale`` reduces it (ternary maxnum tree, capped at FLT_MAX)."""
    level = [abs(fx.Float32(v)) for v in vals]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 3):
            acc = level[i]
            for v in level[i + 1 : i + 3]:
                acc = fx.maxnumf(acc, v)
            nxt.append(acc)
        level = nxt
    return fx.minnumf(level[0], fx.Float32(FLT_MAX))


def wmma_a8w4(a, b, acc, sa, sb, sel_a, sel_b):
    """``v_wmma_scale_f32_16x16x128_f8f6f4``: A = 128 FP4 a lane (weights), B = 64 E4M3 a lane (rows),
    E8M0 scale dwords ``sa`` (lane half ``sel_a``) / ``sb`` (lane half ``sel_b``)."""
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(8, T.f32), a, b, acc, sa, sb, fmtA=4, fmtB=0, scaleAType=sel_a, scaleBType=sel_b,
            fmtScaleA=0, fmtScaleB=0,
        )
    )  # fmt: skip


def gu_wave_map(c):
    """(pair, which) of this wave: pair 0 = waves 15 / 14, pair 7 = waves 1 / 0 (the waves that rank rows have
    a task last)."""
    return uniform(PAIRS - 1 - (c.wave >> 1)), uniform((WAVES - 1 - c.wave) & 1)


def gu_lane_off(c):
    """This lane's word offsets in a super-row's weights / scale dwords, as opaque registers known to be
    small: LLVM then folds ``offset + constant`` into the load instructions' offset fields (one address
    register for all the loads of a task instead of one a load; ``base.tile_base``'s rule)."""
    st = moe_state(c)
    if "gu_off" not in st:
        lane = c.lane
        st["gu_off"] = (
            fresh((lane % 16) * 4 + (lane // 16) * 64) & 0x1FFFFFFF,
            fresh(lane) & 0x1FFFFFFF,
        )
    return st["gu_off"]


def gu_issue(c, rw, rs, kc):
    """K chunk ``kc`` of a super-row: the two tiles' A operands (8 dwords a lane each) and the scale dword.
    ``rw`` / ``rs``: buffer resources at the super-row's first weight / scale byte, so the lane offset is
    the same register for every load and the rest is in the instruction's offset field."""
    off, soff = gu_lane_off(c)
    tiles = []
    for t in range(2):
        lo = ld4(rw, off + (t * TILE_WORDS + kc * 256), CM_NT)
        hi = ld4(rw, off + (t * TILE_WORDS + kc * 256 + 128), CM_NT)
        tiles.append(cat([lo, hi]))
    at = soff + kc * 32
    sa = bo.buffer_load(rs, at, vec_width=1, dtype=T.i32, cache_modifier=CM_NT)
    return tiles, fx.Int32(sa)


def gu_chain(c, rw, rs, pend, last_issued=None):
    """The super-row's two accumulators a column tile: 20 chunks chained in ascending K, ``GU_WINDOW``
    chunks of weights in flight (``pend``: the first window, issued already). ``last_issued()`` runs once the
    last chunk's loads are out."""
    NCT, lane, xi = c.NCT, c.lane, c.xi
    L = moe_lds(c)
    m, h = lane % 16, lane // 16
    xq = xi + L.XQ
    xs = xi + L.XS
    accs = [
        [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(NCT)] for _ in range(2)
    ]
    pend = list(pend)
    rocdl.sched_barrier(0)
    for kc in range(X_CHUNKS):
        if kc + GU_WINDOW < X_CHUNKS:
            pend.append(gu_issue(c, rw, rs, kc + GU_WINDOW))
            if kc + GU_WINDOW == X_CHUNKS - 1 and last_issued is not None:
                last_issued()
        a, sa = pend[kc]
        sb = fx.ptr_load(xs + (kc * XS_STRIDE + lane))
        for ct in range(NCT):
            # the row slot of this lane's column (conflict-free in LDS; slots >= S: never published)
            p = xq + ((ct * 16 + m) * XQ_STRIDE + kc * 32 + h * 4)
            b = cat([cat([lds4(p), lds4(p + 8)]), cat([lds4(p + 16), lds4(p + 24)])])
            for t in range(2):
                accs[t][ct] = wmma_a8w4(a[t], b, accs[t][ct], sa, sb, t, ct)
        rocdl.sched_barrier(0)
    return accs


def gu_ptrs(c, layer):
    """The layer's w13 / w13-scale and w2 / w2-scale base addresses, loaded at the stage's start, off the
    task path (a side-effecting use keeps LLVM from sinking a scalar load to its first use, in front of the
    weight loads)."""
    key = ("ptrs", layer)
    if key not in moe_state(c):
        slots = (LY.P_GU, LY.P_GU_S, LY.P_DN, LY.P_DN_S)
        moe_state(c)[key] = [c.ptr(layer, slot) for slot in slots]
        for v in moe_state(c)[key]:
            moe_down.pin_s(v)
    return moe_state(c)[key]


def gu_rsrc(c, layer, e, sr, live=None):
    """Buffer resources at super-row ``sr`` of expert ``e``'s w13 / w13 scales (``live`` false: zero-size,
    loads return zeros without traffic)."""
    pw, ps = gu_ptrs(c, layer)[:2]
    w13 = pw + fx.Int64(e) * GU_BYTES + fx.Int64(sr) * (2 * TILE_WORDS * 4)
    s13 = ps + fx.Int64(e) * GU_SBYTES + fx.Int64(sr) * (SR_SWORDS * 4)
    if live is None:
        return rsrc(w13), rsrc(s13)
    nb = live.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    return rsrc(w13, nb), rsrc(s13, nb)


@flyc.jit
def gu_finish(c, layer, accs, rks, blk, which, par):
    """A wave's super-row from its accumulators to the published ``mid`` pairs: ``silu(g) * u``, the MX
    block's amax with the pair's other wave (LDS, one barrier), E8M0 scale, E4M3 codes, and the stores of
    the rows routed to the task's expert (``rks``: their ranks, ``moe_route.row_ranks``)."""
    S, NCT, lane, wave = c.S, c.NCT, c.lane, c.wave
    L = moe_lds(c)
    m, h = lane % 16, lane // 16
    sr = 2 * blk + which
    amx = c.xs + (L.AMX + par * (WAVES * 16 * NCT))
    vals, own = [], []
    for ct in range_constexpr(NCT):
        v = [
            silu_mul(accs[t][ct][2 * p], accs[t][ct][2 * p + 1])
            for t in range(2)
            for p in range(4)
        ]
        a16 = amax_tree(v)
        a16 = fx.maxnumf(a16, a16.shuffle_xor(16, 32))
        vals.append(v)
        own.append(a16)
        if lane < 16:
            fx.ptr_store(a16, amx + ((wave * NCT + ct) * 16 + lane))
    c.barrier()
    mid = c.mb(layer, "mid")
    put = c.put  # bound here: a method called on ``c`` inside a traced block would make ``c`` block state
    for ct in range_constexpr(NCT):
        other = fx.ptr_load(amx + (((wave ^ 1) * NCT + ct) * 16 + m))
        e8 = e8m0_round_up(fx.maxnumf(own[ct], other))
        codes = fx.Vector(
            rocdl.cvt_scalef32_pk8_fp8_f32(
                T.vec(2, T.i32),
                fx.Vector.from_elements(vals[ct], fx.Float32).ir_value(),
                (e8 << 23).bitcast(fx.Float32).ir_value(),
            )
        )
        tok = ct * 16 + m
        tc = fx.min(tok, fx.Int32(S - 1))
        rk = rks[ct]
        ok = (tok < S) & (rk < MID_PAIR)
        rec = (tc * MID_PAIR + fx.min(rk, fx.Int32(MID_PAIR - 1))) * MID_DW
        # a store instruction stays under 256 B: at most 16 lanes x 8 B
        if const_expr(S <= 8):
            if ok:
                put(mid, rec + 4 * sr + h, codes[0], False)
                put(mid, rec + 4 * sr + 2 + h, codes[1], False)
        else:
            for hh in range_constexpr(2):
                if ok & (h == hh):
                    put(mid, rec + 4 * sr + h, codes[0], False)
                    put(mid, rec + 4 * sr + 2 + h, codes[1], False)
        if ok & (h == 0) & (which == 0):
            put(mid, rec + MID_CODE + blk, e8 << ((blk % 4) * 8), False)


def gu_task(c, layer, e, blk, which, par, last_issued=None):
    """One wave's (expert ``e``, MX block ``blk``, super-row ``which`` of the block) from the weight loads to the
    published ``mid`` pairs. ``last_issued``: ``gu_chain``'s."""
    rw, rs = gu_rsrc(c, layer, e, 2 * blk + which)
    pend = [gu_issue(c, rw, rs, kc) for kc in range(GU_WINDOW)]
    rks = row_ranks(c, e)
    gu_finish(c, layer, gu_chain(c, rw, rs, pend, last_issued), rks, blk, which, par)


# ---- the CTA's rank for the down tasks (``moe_down``, "Shares by rank"). Wave 15, of the first pair, has a task in
# every round the CTA has any: it counts the CTA in behind the last loads of its last task, or at once if it has
# none. Exactly one claim a CTA and layer.
def count_in(c, layer, ntask, pos, r):
    """In the live branch of round ``r`` (-1: in the branch of a wave without a task in round 0): claim, if wave
    15 has no task in round ``r + 1``."""
    go = ((r + 1) * PAIRS * POSITIONS + pos >= ntask) & (c.wave == WAVES - 1)
    moe_state(c)[("claim", layer)] = go, moe_down.claim(c, layer, go)


def keep_count(c, layer):
    """In the same branch, where the wave waits for nothing else; the barrier behind the stage publishes the rank."""
    moe_down.keep_claim(c, layer, *moe_state(c).pop(("claim", layer)))


# ---------------------------------------------------------------- the CTA's progress, for its idle waves
def count_wave(c, at):
    """Count this wave in the CTA's counter at LDS words ``at`` .. + 31 (a copy a lane)."""
    fx.atomic_add(c.xi + (at + c.lane), fx.Int32(1), syncscope="workgroup")


def last_issued_at(c):
    return moe_lds(c).PROG


def mid_out_at(c):
    return moe_lds(c).PROG + WAVE


@flyc.jit
def down_early(c, layer, ntask, pos, ws, off):
    """A wave without a gate/up task: its rank's down weights, tile by tile (``moe_down.rank_issue``), behind the
    CTA's own gate/up traffic. Takes the round's barrier (``gu_finish``) in between. The waits end: they are for
    waves of this CTA whose loads are out."""
    busy = uniform((ntask - pos + (POSITIONS - 1)) // POSITIONS)
    busy = 2 * fx.min(fx.max(busy, fx.Int32(0)), fx.Int32(PAIRS))
    _, least, most = moe_down.tile_split(c.S)
    if const_expr(most > least):
        moe_down.lds_wait(c, last_issued_at(c), busy)
        ws = moe_down.rank_issue(c, layer, least, most, ws, off)
    c.barrier()
    moe_down.lds_wait(c, mid_out_at(c), busy)
    return moe_down.rank_issue(c, layer, 0, least, ws, off)


@flyc.jit
def stage_gate_up(c, layer):
    """Every CTA: ``route_ids``, then this CTA's block tasks in rounds of up to 8 (a pair of waves each). The
    first window of round 0's weights goes out before the route tables are built. With ``moe_down.whole_tiles``
    the waves take their down weights along (``moe_state``: "down")."""
    moe_state(c).pop(
        "gu_off", None
    )  # taken inside this layer: another layer's do not dominate it
    gu_ptrs(c, layer)
    S = c.S
    s4_stamp(c, 8)
    keys = route_ids(c, layer)
    un = union(c)
    ns = un[3] + 1
    ntask = ns * GU_BLOCKS
    pos = uniform(gu_position(c.bid))
    pair, which = gu_wave_map(c)
    barrier = c.barrier

    def task(i):
        """(expert, block) of block task ``i``."""
        slotp = fx.Int32(fx.Uint32(i) // GU_BLOCKS)
        sl = uniform((slotp == 0).select(ns - 1, slotp - 1))
        return slot_expert(c, un, sl), i - slotp * GU_BLOCKS

    i0 = uniform(pair * POSITIONS + pos)
    live = uniform((i0 < ntask).select(fx.Int32(1), fx.Int32(0))) != 0
    e, blk = task(i0)
    rw, rs = gu_rsrc(c, layer, e, 2 * blk + which, live)
    s4_stamp(c, 10, WAVES - 1)
    pend = [gu_issue(c, rw, rs, kc) for kc in range(GU_WINDOW)]
    tables(c, un)
    all_rank_weights(c, keys)
    s4_stamp(c, 5)
    early = moe_down.whole_tiles(S)
    ranked = LY.down_ranked(S)
    if const_expr(ranked):
        moe_state(c)[("claimed", layer)] = True
    ws, off = moe_down.no_weights(S), moe_down.lane_off(c)
    if live:
        rks = row_ranks(c, e)
        counted = (lambda: count_wave(c, last_issued_at(c))) if early else None
        if const_expr(ranked):
            counted = lambda: count_in(c, layer, ntask, pos, 0)  # noqa: E731
        accs = gu_chain(c, rw, rs, pend, counted)
        s4_stamp(c, 11, WAVES - 1)
        gu_finish(c, layer, accs, rks, blk, which, 0)
        s4_stamp(c, 12, WAVES - 1)
        if const_expr(early):
            count_wave(c, mid_out_at(c))
            most = moe_down.tile_split(S)[2]
            ws = moe_down.rank_issue(c, layer, 0, most, ws, off)
        if const_expr(ranked):
            keep_count(c, layer)
    else:
        if const_expr(early):
            ws = down_early(c, layer, ntask, pos, ws, off)
        else:
            if const_expr(ranked):
                count_in(c, layer, ntask, pos, -1)
                keep_count(c, layer)
            barrier()
    if const_expr(early):
        moe_state(c)[("down", layer)] = ws
    for r in range_constexpr(1, -(-max_slots(S) * GU_BLOCKS // (PAIRS * POSITIONS))):
        i = uniform((r * PAIRS + pair) * POSITIONS + pos)
        if i < ntask:
            if const_expr(ranked):
                last = lambda: count_in(c, layer, ntask, pos, r)  # noqa: E731
                gu_task(c, layer, *task(i), which, r % 2, last)
                keep_count(c, layer)
            else:
                gu_task(c, layer, *task(i), which, r % 2)
        else:
            barrier()
    s4_stamp(c, 6)
    ranks(c)
