# SPDX-License-Identifier: Apache-2.0
"""MoE expert down projection, routed sum and hyper-connection combine of a gfx1250 launch (``stage_down``).

Numerics are stock SGLang's on gfx1250 (aiter's A8W4 grouped MoE + ``moe_gather_reduce`` + ``hc_combine``):

* down: per routed (row, expert) pair, ``v_wmma_scale_f32_16x16x128_f8f6f4`` of the expert's MXFP4 ``w2``
  (A operand, read in place from SGLang's FusedMoE ``w2_weight`` U8 [513, 2560, 384]: 16 x 16 byte-tile shuffle,
  K padded 640 -> 768, n32k4 E8M0 scales) against the pair's MXFP8 ``mid`` row (B operand: E4M3 codes + one
  E8M0 scale a 32-channel block, from the gate/up stage), the five real 128-K chunks chained through the
  accumulator in K order, then rounded to bf16: bit for bit aiter's stage-2 kernel
  (``mxfp4_tdm_fp8_t64x256x128_*_K768_e513``);
* sum: ``y[t] = bf16(sum_k w[t, k] * down[t, k])`` over the row's 11 pairs in SGLang's rank order (the top-10 in
  ``TOPI`` order, then the shared expert with its sigmoid gate), fp32, multiply and add rounded separately: bit
  for bit aiter's ``moe_gather_reduce``;
* combine: ``h2[t, b] = bf16(h1[t, b] + a[t, b] * y[t])`` (``hc_combine.cuh``: fp32, the multiply-add
  contracted), plus the per-(row, branch) sum-of-squares partials of the new streams. The gate
  ``a = 2 / (1 + exp(-inject logit / 4))`` is the mixer's: slot ``GATE_SLOT`` of ``m.injp`` (``stages/mix.py`` sums
  the inject partials and publishes the gate).

Two task maps (all 256 CTAs co-resident; ``bid % 8`` is the XCD, XCDs {0, 5, 6, 7} / {1, 2, 3, 4} are the two
cache dies). In both a die writes one half of the output channels, so no cache line of the streams or of their
partials is written from both dies (such a line arrives late at CTAs that already poll it).

**Whole tiles** (``whole_tiles``: S <= 4). A CTA computes and combines 16-channel output tiles of one row: all 11
of the row's experts for each tile, so the ordered sum needs no hand-off between CTAs.

* ``256 // S`` CTAs a row, 2 or 3 tiles a CTA at S = 4 (``tile_split``, ``tiles_of``). Rows of a step share few
  experts at S <= 4, so a tile a (row, expert) reads hardly more than a tile a slot.
* wave w < 11 has rank w: it stages the row's record of that rank through its own LDS rows (no CTA barrier) and
  multiplies it with the rank's weights of every tile (5 chunks, one WMMA column); the bf16 outputs go to LDS.
* one barrier; then a wave a tile (``CMB_WAVE0`` ..) sums the 11 ranks in order and publishes the combined streams.
* the weights are in flight before the stage starts: ``moe_gu.stage_gate_up`` has issued them (``rank_issue``;
  ``moe_state``: "down"), or, with the stage alone in a test launch, the stage issues them itself.

**Shared slots** (more rows). Each die owns half of the output channels: die d computes
output super-rows (32 channels) [40 d, 40 d + 40) of **every** expert slot and combines those channels. So each
die streams half of every expert (the stream is balanced over both dies and all their CTAs), and the combine of
a channel polls only partials produced on its own die.

* task slots: the routed experts' slots 0 .. ns - 2 of the route tables, then the shared expert as S one-row
  slots (``VSHARED``: every row is routed to it, and a task that publishes S rows' records gets them out
  later than a task of an expert with one routed row; as one-row slots its tasks are like the
  others', for S - 1 more reads of its 0.94 MB).
* down task (task slot s, super-row j of the die) = die task ``k = 40 s + j``. The die's 128 x 16 waves split
  the tasks into contiguous, balanced ranges: wave ``gw = 16 c + wave`` (c = the CTA's index on its die) owns
  tasks ``[ceil(gw n / 2048), ceil((gw + 1) n / 2048))``: one task a wave or none at R = 1, at most two at
  R = 2. A task = 20 ``b128`` weight loads + 5 scale words; a wave keeps its next two tasks in flight
  (<= 40 ``b128``), issued before anything is polled, and issues task r + 2 after task r's WMMAs.
* a CTA's waves cover a contiguous task range, i.e. at most ``down_nsl(S)`` slots; it stages those slots' routed
  mid rows (one poll, one ``b128`` a thread and item) into LDS: column n of a WMMA = row n of the step.
* outputs of a task: bf16 pairs to ``dpart`` at the (row, rank) pair's records (store instructions under
  256 B, all of a task's records within a few KB: ``dp_pair``).
* combine task (16-channel tile ``rg``) on the die's CTAs c < 80 after their down tasks: wave = row, lane =
  (branch, channel pair); it polls the row's 11 partial words, the residual word and the branch's gate.

**Shares by rank** (``LY.down_ranked``: launches of 5 to 16 rows). A CTA
is done with its share a fixed time after it comes out of gate/up, and the CTAs come out of it up to a few us
apart (one more pair of tasks, a slower XCD): with equal shares the last one out ends the layer. So a CTA counts
itself in when the last loads of its gate/up tasks are out (``claim``: one atomic add on its die's counter
``LY.CLAIMS``), and its rank ``r`` in that order, not its index, picks its tasks: die tasks ``[b(r), b(r + 1))``
of ``rank_bound``, ``LY.RANK_RAMP`` tasks more than the mean for the first CTA, as many fewer for the last. The
ranks of a die are a permutation of its CTAs whatever the order, so every task has one owner, and a task's
records do not depend on who computes them. The last ranks get the last slots: the last routed ones, whose
``mid`` records are the last to arrive, then the shared expert's (gate/up's first slot, so those are there). The
shared expert's rows go ``LY.SHARED_ROWS`` to a slot instead of one: its weights are read S / 4 times; what such
a task costs beside a routed one is not measured. The combine stays where it is.

Interfaces: ``mid`` and the LDS route tables are ``stages/moe_route.py``'s; ``h1``, ``m.injp``, ``dpart``, ``h2``,
``h2ssq`` are ``layout.scratch_layout`` regions. ``dpart`` (shared slots; whole tiles: a test's ``tap``)
holds the per-(row, rank) bf16 down outputs super-row-major: pair ``dp_pair(S, rg, t, rk) + j`` =
(bf16(out[16 rg + 2 j]), bf16(out[16 rg + 2 j + 1])) of row t's rank rk.

Context: ``base.Ctx``. LDS: the route tables at ``c.M.PERS`` (``moe_route.RouteLayout``; the combine reads
``TOPW`` until the stage returns), this stage's staging area (``down_lds_words(S)`` words: B scale
dwords, B code words) in the top of the work area, ``[M.PERS - down_lds_words(S), M.PERS)``: clear of the
gate/up stage's rows at ``M.ACT``, written only between the stage's entry and its barrier.

Launch API: ``plan = down_plan(c, layer, out_global)`` once the route tables are in LDS (right after ``route``:
its scalar loads then complete ahead of the stage; shared slots only), ``stage_down(c, layer, h1_src, out_global,
plan=plan)``.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf2_f32,
    fresh,
    global_load,
    lane_gather,
    read_lane_i32,
    rsrc,
    uniform,
    xred,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.common.sync import MASK_OOB, _spin

from .. import layout as LY
from ..config import HC, HC_DIM, HIDDEN, MOE_INTER, TOPK
from .moe_route import (
    MID_CODE,
    MID_DW,
    MID_SCALE,
    RouteLayout,
    max_slots,
    moe_lds,
    moe_state,
)

WAVE = THREADS // WAVES
assert (BLOCKS, THREADS, WAVE) == (256, 512, 32), (BLOCKS, THREADS, WAVE)

# ---- geometry (plain Python; the host mirrors below are what the tests check the device against)
NPAIR = LY.MOE_PAIR  # (row, expert) pairs a row: top-10 + the shared expert
MOE_INTER_PAD = (
    LY.MOE_INTER_PAD
)  # 768: SGLang pads the intermediate dimension for aiter
KCH = (
    MOE_INTER // 128
)  # 5 real 128-K chunks of w2 (the sixth is zero padding: skipped, exact)
DN_BYTES = HIDDEN * MOE_INTER_PAD // 2  # 983040: one expert of w2_weight
DN_SBYTES = (
    HIDDEN // 32
) * MOE_INTER_PAD  # 61440: one expert of w2_weight_scale (n32k4)
TILE_WORDS = 16 * (MOE_INTER_PAD // 2) // 4  # dwords of a 16-row tile of w2
SR_SWORDS = MOE_INTER_PAD // 4  # scale dwords of a 32-row super-row
SR = HIDDEN // 32  # 80 output super-rows an expert
SRD = SR // 2  # 40 a die
TASK_BYTES = (
    2 * KCH * 2 * 512 + KCH * 128
)  # weight + scale bytes a down task reads (10880)
DIE_CTAS = LY.DIE_CTAS
DIE_WAVES = DIE_CTAS * WAVES  # 2048
DIE_SHIFT = DIE_WAVES.bit_length() - 1
assert 1 << DIE_SHIFT == DIE_WAVES
NRG = HIDDEN // 16  # 160 combine tiles (= the sum-of-squares partials a (row, branch))
CMB_CTAS = NRG // 2  # 80 a die
DP_PAIRS = HIDDEN // 2  # 1280 bf16 pairs of a (row, rank) in ``dpart``
DP_TILE = 8  # pairs of a (tile, row, rank): the 16 channels of a combine tile, one 64 B cache line
# a ``mid`` record: pairs 0..159 code dwords, 160..179 one E8M0 scale a 32-channel block, pre-shifted to its byte
# of the chunk's scale dword; record p = t * 11 + rank at pair p * MID_DW
MID_U = (MID_CODE + MID_SCALE) // 2  # two-pair loads a record
P_DN, P_DN_S, G_HOUT_SSQ = LY.P_DN, LY.P_DN_S, LY.G_HOUT_SSQ
MIX_KSPLIT = LY.MIX_KSPLIT
GATE_SLOT = MIX_KSPLIT - 1  # the ``m.injp`` slot that carries the combine gate [S][4]
NPART = LY.NPART
assert NPART == NRG and NPAIR == TOPK + 1
TL0 = 8  # this stage's timeline marks: TL0 .. TL0 + 5


# The shared expert as S one-row task slots: every row is routed to it, so a task of the plain shared slot
# publishes S columns (S records, each polled by another combine wave). Such a task's rows arrive well
# after those of a task with one routed row, and every combine tile waits for
# one of them; with the stores left out, or with one column stored, the tasks are as fast as the others. As
# one-row slots its tasks look like every other expert's (one or two routed rows), for S - 1 more reads of its
# 0.94 MB.
VSHARED = True


def shared_rows(S):
    """Rows of the step in one of the shared expert's task slots."""
    return LY.SHARED_ROWS if LY.down_ranked(S) else 1


def task_slots(ns, S):
    """Slots the down tasks run over for a step of ``ns`` route slots (ints or traced values): the routed
    experts' slots 0 .. ns - 2, then the shared expert's (``shared_rows`` rows each when ``VSHARED``)."""
    return ns - 1 + -(-S // shared_rows(S)) if VSHARED else ns


def rank_bound(n, r, least=min):
    """First of the die's ``n`` tasks that belongs to rank ``r`` (0 .. ``DIE_CTAS``) or a later one: a rank's
    share falls linearly from ``n / 128 + LY.RANK_RAMP`` to ``n / 128 - LY.RANK_RAMP``. 0 at 0, ``n`` at
    ``DIE_CTAS``, and never decreasing: the ramp is at most the mean share. Ints, or traced values with
    ``least=fx.min``."""
    ramp = least(n >> RANK_SHIFT, LY.RANK_RAMP)
    return (n * r + ramp * r * (DIE_CTAS - r)) >> RANK_SHIFT


RANK_SHIFT = DIE_CTAS.bit_length() - 1
assert 1 << RANK_SHIFT == DIE_CTAS
WAVE_SHIFT = WAVES.bit_length() - 1
assert 1 << WAVE_SHIFT == WAVES


@functools.cache
def _most_ranked(slots, _ramp):
    """The largest share by rank of 1 .. ``slots`` task slots."""
    sizes = range(SRD, slots * SRD + 1, SRD)
    return max(
        rank_bound(n, r + 1) - rank_bound(n, r) for n in sizes for r in range(DIE_CTAS)
    )


def most_tasks(S):
    """Down tasks a CTA has at most."""
    slots = task_slots(max_slots(S), S)
    if LY.down_ranked(S):
        return _most_ranked(slots, LY.RANK_RAMP)
    return -(-slots * SRD // DIE_CTAS)


def down_rounds(S):
    """Down tasks a wave holds at most (its register rounds)."""
    if LY.down_ranked(S):
        return -(-most_tasks(S) // WAVES)
    return -(-task_slots(max_slots(S), S) * SRD // DIE_WAVES)


def down_nsl(S):
    """Task slots a CTA's contiguous task range spans at most."""
    return -(-(most_tasks(S) - 1) // SRD) + 1


ROW_WORDS = (
    MID_CODE + 4
)  # LDS stride of a staged mid row: (stride / 4) odd, see ``_lds_map``


def _lds_map(S):
    """(XS, XQ) word offsets in the stage's work area: B scale dwords [slot][chunk][32 rows], B code words
    [slot][16 NCT row slots][ROW_WORDS]. A ``ds_load_b128`` of a WMMA B operand reads 16 rows at once: they
    must sit on different LDS banks, so a row has its own slot for every column of the tile (columns >= S
    read their own, never written slot instead of being clamped to row S - 1: such lanes would all hit one
    address) and the stride is not a multiple of 32 dwords."""
    nsl = down_nsl(S)
    return 0, nsl * KCH * WAVE


def row_slots(S):
    return 16 * ((S + 15) // 16)


def down_lds_words(S):
    """LDS words of the stage's work area."""
    return _lds_map(S)[1] + down_nsl(S) * row_slots(S) * ROW_WORDS


def store_parts(S):
    """How a task's 32-byte (lane, tile) output is cut so that no store instruction writes 256 B or more
    (such a store takes much longer to arrive): (split the lane halves, bytes a lane a store)."""
    if S <= 7:
        return False, 16
    if S <= 15:
        return True, 16
    return True, 8


def dp_pair(S, rg, t, rk):
    """First ``dpart`` pair of (combine tile ``rg`` = 16 channels, row ``t``, rank ``rk``): super-row-major,
    ``[sr = rg // 2][rk][t][rg % 2][8 pairs]``. Everything a task (slot, super-row) writes is then close
    together: a routed row's two tiles are one 128 B record, the shared expert's S rows are S adjacent
    records, two rows of another slot lie within the super-row's block of ``11 S`` records. (With
    (row, rank)-major rows, 10 KB from record to record, a task with several rows published later still.) Works on Python ints and on
    traced values."""
    return (((rg // 2 * NPAIR + rk) * S + t) * 2 + rg % 2) * DP_TILE


def die_of(bid):
    """(die, index on the die) of CTA ``bid``: XCD ``bid % 8``, XCDs {0, 5, 6, 7} are die 0
    (``layout.die_slot``)."""
    return divmod(LY.die_slot(bid), DIE_CTAS)


def wave_tasks(gw, ns):
    """Die tasks [lo, hi) of die wave ``gw`` (= 16 c + wave) for ``ns`` task slots."""
    n = ns * SRD
    return -(-gw * n // DIE_WAVES), -(-(gw + 1) * n // DIE_WAVES)


def rank_tasks(r, wave, n):
    """Die tasks [lo, hi) of wave ``wave`` of the CTA of rank ``r``, of the die's ``n`` tasks."""
    lo = rank_bound(n, r)
    m = rank_bound(n, r + 1) - lo
    return lo + -(-wave * m // WAVES), lo + -(-(wave + 1) * m // WAVES)


def host_plan(ns, S, ranks=None):
    """{(task slot, super-row): (bid, wave, round)} for a step of ``ns`` route slots, as the device computes
    it. Shares by rank: ``ranks[die][index on the die]`` (default: the CTAs in order)."""
    ns = task_slots(ns, S)
    out = {}
    for bid in range(BLOCKS):
        d, c = die_of(bid)
        if LY.down_ranked(S):
            r = c if ranks is None else ranks[d][c]
            tasks = [rank_tasks(r, w, ns * SRD) for w in range(WAVES)]
        else:
            tasks = [wave_tasks(c * WAVES + w, ns) for w in range(WAVES)]
        lo_c, hi_c = tasks[0][0], tasks[-1][1]
        assert hi_c == lo_c or (hi_c - 1) // SRD - lo_c // SRD < down_nsl(S)
        for wave in range(WAVES):
            lo, hi = tasks[wave]
            assert hi - lo <= down_rounds(S)
            for r, k in enumerate(range(lo, hi)):
                key = (k // SRD, SRD * d + k % SRD)
                assert key not in out
                out[key] = (bid, wave, r)
    return out


# ---- device helpers
def _cat(parts):
    parts = list(parts)
    while len(parts) > 1:
        n = 2 * len(fx.Vector(parts[0]))
        parts = [
            fx.Vector(parts[i]).shuffle(fx.Vector(parts[i + 1]), list(range(n)))
            for i in range(0, len(parts), 2)
        ]
    return fx.Vector(parts[0])


def _v4i():
    return fx.Vector.make_type(4, fx.Int32)


def _lds_bytes(xi):
    return fx.recast_iter(
        fx.PointerType.get(
            elem_ty=fx.Int8.ir_type, address_space=fx.AddressSpace.Shared, alignment=1
        ),
        xi,
    )


def _pin(vecs):
    """A side-effecting use of the accumulators: the WMMAs that produce them stay where they are written (all
    lanes executing) instead of being sunk into the lane-masked stores that follow."""
    for v in vecs:
        llvm.InlineAsmOp(
            None, [as_ir_value(fx.Vector(v))], "", "v", has_side_effects=True
        )


def _poll_parts(c, specs):
    """(load_all, pending, unpack) of a poll of mailbox pairs: specs = [(region address, pair index, pairs
    (1 | 2), ok)]. A spec whose (per-lane) ``ok`` is false is not waited for and reads nothing (its load is
    out of the buffer's range: zeros, no traffic); ``unpack`` returns [[value words]] (0 where not ok)."""
    tag = c.tag
    oob = fx.Int32(MASK_OOB // 4)

    def load_all():
        words = []
        for base, i, n, ok in specs:
            off = fx.Int32(i) * 2
            if ok is not None:
                off = ok.select(off, oob)
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(base, MASK_OOB),
                    off,
                    vec_width=2 * n,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            words += [w[e] for e in range(2 * n)]
        return fx.Vector.from_elements(words, fx.Int32)

    oks = []
    for _, _, n, ok in specs:
        oks += [ok] * n

    def pending(v):
        bad = None
        for q, ok in enumerate(oks):
            bq = v[2 * q + 1] != tag
            if ok is not None:
                bq = bq & ok
            bad = bq if bad is None else (bad | bq)
        return bad

    def unpack(v):
        res, e = [], 0
        for _, _, n, ok in specs:
            vals = [v[e + 2 * q] for q in range(n)]
            if ok is not None:
                vals = [ok.select(x, fx.Int32(0)) for x in vals]
            res.append(vals)
            e += 2 * n
        return res

    return load_all, pending, unpack


def _poll(c, specs):
    """Poll mailbox pairs until every tag is current (guarded: ``common.sync._spin``) -> [[value words]]."""
    load_all, pending, unpack = _poll_parts(c, specs)
    return unpack(_spin(load_all, pending))


def _rank(c, slot, t):
    """``PRK[slot][t]``: the rank 0..10 of the slot's expert in row t's route, 255 when not routed."""
    rl = RouteLayout(c.S)
    at = (c.M.PERS + rl.PRK) * 4 + slot * rl.PRK_STRIDE + t
    return fx.Int32(fx.ptr_load(_lds_bytes(c.xi) + at)) & 0xFF


def _task_rank(c, P, s, t):
    """The rank of row ``t`` in task slot ``s`` (255: not routed): the route table's for an expert's slot;
    the shared expert's slot ``ns - 1 + v`` has row v only (rows 4 v .. 4 v + 3: ``shared_rows``)."""
    rk = _rank(c, fx.min(s, P["ns"] - 1), t)
    if VSHARED:
        v = s - (P["ns"] - 1)
        g = shared_rows(c.S)
        row = t if g == 1 else _udiv(t, g)
        rk = ((v >= 0) & (row != v)).select(fx.Int32(255), rk)
    return rk


def _dp_pair(S, sr, tt, t, rk):
    """``dp_pair(S, 2 sr + tt, t, rk)`` of traced values."""
    return (((sr * NPAIR + rk) * S + t) * 2 + tt) * DP_TILE


def _udiv(x, d):
    """x // d of a non-negative Int32 (an unsigned division: two scalar instructions for a constant d)."""
    return fx.Int32(fx.Uint32(x) // d)


def down_ptrs(c, layer):
    """The layer's w2 / w2-scale base addresses (``moe_gu.gu_ptrs`` loaded them, unless the stage is alone)."""
    ptrs = moe_state(c).get(("ptrs", layer))
    return ptrs[2:] if ptrs else (c.ptr(layer, P_DN), c.ptr(layer, P_DN_S))


# ---- the ranks (``LY.down_ranked``)
def claim_at(c):
    """LDS words [32] of the CTA's count, a copy a lane: gate/up's progress counter, which only ``whole_tiles``
    steps use. Between the gate/up stage's rows and the staging area of this one."""
    at = moe_lds(c).PROG
    assert not whole_tiles(c.S)
    assert at + WAVE <= (c.M.PERS - down_lds_words(c.S)) // 16 * 16
    return at


@flyc.jit
def claim(c, layer, go):
    """Where the wave-uniform ``go`` holds (one wave of a CTA, once a layer): count the CTA in on its die's
    counter. The count it found comes back behind the wave's loads in flight; nothing waits for it here. (The
    address goes through a lane register LLVM knows nothing of: it makes an atomic on a uniform address wait for
    its result on the spot. For the same reason the count becomes a rank where it is read, not here.)"""
    old = fx.Int32(0)
    if go & (c.lane == 0):
        at = c.mb(layer, LY.CLAIMS) + fx.Int64(
            fx.Uint32(fresh(c.die * LY.CLAIM_STRIDE))
        )
        op = llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            llvm.IntToPtrOp(_gptr_type(), as_ir_value(at)).result,
            as_ir_value(fx.Int32(1)),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        )
        old = fx.Int32(op.result)
    return old


@flyc.jit
def keep_claim(c, layer, go, old):
    """``claim``'s count (lane 0 has it) for the CTA's waves: they read it behind the next barrier."""
    if go:
        fx.ptr_store(uniform(old), c.xi + (claim_at(c) + c.lane))


def _gptr_type():
    return ir.Type.parse("!llvm.ptr<1>")


def _rank_plan(c, layer, ntask):
    """(k_lo, k_hi, c_lo, c_hi) of ``down_plan`` from the CTA's rank. The stage alone (a test launch): no gate/up
    stage has claimed one, so wave 0 does it here."""
    if ("claimed", layer) not in moe_state(c):
        go = c.wave == 0
        keep_claim(c, layer, go, claim(c, layer, go))
        c.barrier()
    r = uniform(fx.ptr_load(c.xi + (claim_at(c) + c.lane))) & (DIE_CTAS - 1)
    c_lo = rank_bound(ntask, r, fx.min)
    c_hi = rank_bound(ntask, r + 1, fx.min)
    m, up = c_hi - c_lo, WAVES - 1
    k_lo = c_lo + ((c.wave * m + up) >> WAVE_SHIFT)
    k_hi = c_lo + (((c.wave + 1) * m + up) >> WAVE_SHIFT)
    return k_lo, k_hi, c_lo, c_hi


def down_plan(c, layer, out_global=False):
    """The stage's wave-uniform plan (scalar registers): the step's slots, this wave's die tasks
    [k_lo, k_hi), the CTA's die tasks [c_lo, c_hi) and first slot, the pointers the stage reads through
    (the down weights and their scales; ``out_global``: the launch's sum-of-squares output) and the tag.
    Valid once the route tables are in LDS. A launch takes it right after ``route`` and hands it to
    ``stage_down`` (``plan=``): the scalar loads complete here (``_pin_s``) instead of
    in front of the stage's weight loads, where LLVM would sink them (a round trip)."""
    rl = RouteLayout(c.S)
    ns = uniform(fx.ptr_load(c.xi + (c.M.PERS + rl.NSV)))
    ntask = task_slots(ns, c.S) * SRD
    cl = c.dslot & (DIE_CTAS - 1)
    if LY.down_ranked(c.S):
        k_lo, k_hi, c_lo, c_hi = _rank_plan(c, layer, ntask)
    else:
        gw = cl * WAVES + c.wave
        c_lo = (cl * ntask + (DIE_CTAS - 1)) >> (DIE_SHIFT - 4)
        k_lo = (gw * ntask + (DIE_WAVES - 1)) >> DIE_SHIFT
        k_hi = ((gw + 1) * ntask + (DIE_WAVES - 1)) >> DIE_SHIFT
        c_hi = ((cl + 1) * ntask + (DIE_CTAS - 1)) >> (DIE_SHIFT - 4)
    dn, dns = down_ptrs(c, layer)
    P = {
        "ns": ns,
        "cl": cl,
        "k_lo": k_lo,
        "k_hi": k_hi,
        "c_lo": c_lo,
        "c_hi": c_hi,
        "s_lo": _udiv(c_lo, SRD),
        "dn": dn,
        "dns": dns,
        "hs": c.gptr(G_HOUT_SSQ) if out_global else None,
    }
    for v in (P["dn"], P["dns"], P["hs"], c.tag):
        if v is not None:
            pin_s(v)
    return P


def pin_s(v):
    """A side-effecting use of a wave-uniform scalar: the scalar load behind it completes here."""
    llvm.InlineAsmOp(None, [as_ir_value(v)], "", "r", has_side_effects=True)


def _task_bases(c, P, r):
    """(task slot, super-row, weight base, scale base) of the wave's task r (die task ``k_lo + r``): the byte
    addresses of its 32 rows of ``w2`` and of their scale words, in scalar registers."""
    rl = RouteLayout(c.S)
    k = P["k_lo"] + r
    s = _udiv(k, SRD)
    sr = c.die * SRD + (k - s * SRD)
    # (the shared expert's one-row slots all read the route slot ns - 1: expert 512)
    e = uniform(fx.ptr_load(c.xi + (c.M.PERS + rl.SLOT_E + fx.min(s, P["ns"] - 1))))
    wb = P["dn"] + fx.Int64(e) * DN_BYTES + fx.Int64(sr) * (2 * TILE_WORDS * 4)
    sb = P["dns"] + fx.Int64(e) * DN_SBYTES + fx.Int64(sr) * (SR_SWORDS * 4)
    return s, sr, wb, sb


def _task_loads(c, P, r):
    """The wave's task r (die task ``k_lo + r``, which exists: the caller branched on it): its weights into
    registers, in flight: [tile][chunk] <8 x i32> A operands and the chunks' scale words of this lane. Every
    load is one instruction: the task's base address in scalar registers, the lane's offset in one register
    that is never rewritten, the chunk in the instruction's offset field."""
    s, sr, wb, sb = _task_bases(c, P, r)
    lane_w = fx.Int64(fx.Uint32(c.m * 16 + c.h * 256))
    lane_s = fx.Int64(fx.Uint32(c.lane * 4))
    # the scale words first: a wait for them leaves the weight words in flight
    sa = [
        fx.Int32(global_load(sb + lane_s + fx.Int64(kc * 128), 1, True))
        for kc in range(KCH)
    ]
    a = [
        [
            _cat(
                [
                    fx.Vector(
                        global_load(
                            wb
                            + lane_w
                            + fx.Int64(tt * TILE_WORDS * 4 + kc * 1024 + i * 512),
                            4,
                            True,
                        )
                    )
                    for i in range(2)
                ]
            )
            for kc in range(KCH)
        ]
        for tt in range(2)
    ]
    return {"a": a, "sa": sa, "s": s, "sr": sr}


def stage_plan(S):
    """The mid staging's wave map: (combos (slot, row) a CTA stages, waves a combo, rounds, two-pair loads a
    lane and round). Wave w stages combo ``w % combos`` (part ``w // combos`` of it) when the CTA's waves
    outnumber the combos, else combo ``16 round + w``; a wave whose (slot, row) is not routed skips."""
    nc = down_nsl(S) * S
    wpc = max(1, WAVES // nc)
    return nc, wpc, -(-nc // WAVES), -(-MID_U // (WAVE * wpc))


def _stage_round(c, P, mid, rb):
    """Round ``rb`` of the mid staging for this wave: its (slot, row) combo, whether the row is routed to the
    slot (wave-uniform), and the poll of its part of the record: lane l's loads are pairs 2 u, 2 u + 1,
    u = l + 32 (part * loads + i)."""
    S = c.S
    NC, WPC, RB, LPL = stage_plan(S)
    combo = (c.wave % NC) if RB == 1 else (c.wave + WAVES * rb)
    part = (c.wave // NC) if WPC > 1 else 0
    cc = combo if NC % WAVES == 0 or RB == 1 else fx.min(combo, fx.Int32(NC - 1))
    j = _udiv(cc, S)
    t = cc - j * S
    s = P["s_lo"] + j
    rk = uniform(_task_rank(c, P, s, t))
    # the CTA has tasks of slot s (die tasks [40 s, 40 s + 40) meet [c_lo, c_hi)) and row t is routed to it
    routed = (P["c_hi"] > P["c_lo"]) & (P["c_hi"] > s * SRD) & (rk < NPAIR)
    if cc is not combo:
        routed = routed & (combo < NC)
    rec = (t * NPAIR + fx.min(rk, fx.Int32(NPAIR - 1))) * MID_DW
    us = [c.lane + WAVE * (part * LPL + i) for i in range(LPL)]
    parts = _poll_parts(c, [(mid, rec + 2 * u, 2, routed & (u < MID_U)) for u in us])
    return {"routed": routed, "cc": cc, "j": j, "t": t, "us": us, "parts": parts}


@flyc.jit
def _stage_store(c, XQ, XS, st, got):
    """A staged record part into LDS: u < 80: two code dwords -> XQ[slot][row][2 u ..]; 80 <= u < 90: two scale
    pairs (an E8M0 code each, pre-shifted to byte b % 4 of its chunk's scale dword; b = 2 u - 160 even) ->
    bytes b % 4, b % 4 + 1 of XS[slot][b // 4][row]."""
    p8 = _lds_bytes(c.xi)
    for i in range_constexpr(len(st["us"])):
        u = st["us"][i]
        if u < MID_CODE // 2:
            row = XQ + (st["j"] * row_slots(c.S) + st["t"]) * ROW_WORDS
            fx.ptr_store(got[i][0], c.xi + (row + 2 * u))
            fx.ptr_store(got[i][1], c.xi + (row + 2 * u + 1))
        if (u >= MID_CODE // 2) & (u < MID_U):
            b = 2 * u - MID_CODE
            at8 = (XS + (st["j"] * KCH + b // 4) * WAVE + st["t"]) * 4 + b % 4
            fx.ptr_store(fx.Uint8((got[i][0] >> (8 * (b % 4))) & 0xFF), p8 + at8)
            fx.ptr_store(
                fx.Uint8((got[i][1] >> (8 * (b % 4) + 8)) & 0xFF), p8 + (at8 + 1)
            )


@flyc.jit
def _stage_finish(c, P, mid, XQ, XS, st0, first):
    """The routed mid rows of the CTA's slots -> LDS (code words XQ[slot j][row t][164], scale dwords
    XS[slot j][chunk][row t]; column n of a WMMA = row n of the step; rows not routed to a slot keep stale
    bytes: their columns are never stored), then the CTA's barrier. Round 0's poll is ``st0``, its first loads
    ``first`` already issued (ahead of the wave's weight loads, so their words are not held back behind them)."""
    if const_expr(P["hook"] is not None):
        P["hook"](c)
    if st0["routed"]:
        load_all, pending, unpack = st0["parts"]
        _stage_store(c, XQ, XS, st0, unpack(_spin(load_all, pending, first=first)))
    for rb in range_constexpr(1, stage_plan(c.S)[2]):
        _stage_more(c, P, mid, XQ, XS, rb)
    c.barrier()
    c.stamp(TL0 + 2)


@flyc.jit
def _stage_more(c, P, mid, XQ, XS, rb):
    st = _stage_round(c, P, mid, rb)
    if st["routed"]:
        load_all, pending, unpack = st["parts"]
        _stage_store(c, XQ, XS, st, unpack(_spin(load_all, pending)))


def _b_operand(c, at):
    """This lane's B operand: 64 E4M3 codes of a staged row's 128-K chunk at LDS word ``at``."""
    return _cat(
        [
            fx.ptr_load(c.xi + (at + c.h * 4 + 8 * q), result_type=_v4i())
            for q in range(4)
        ]
    )


def _wmma(a, b, acc, sa, sb, tt, ct):
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(8, T.f32),
            a,
            b,
            acc,
            sa,
            sb,
            fmtA=4,
            fmtB=0,
            scaleAType=tt,
            scaleBType=ct,
        )
    )


@flyc.jit
def _put_task(c, dpart, base, words, ok):
    """A (lane, tile)'s four bf16 pair words -> ``dpart`` pairs base .. base + 3, for the lanes where ``ok``."""
    split, nbytes = store_parts(c.S)
    tag = c.tag
    r = rsrc(dpart)
    for hh in range_constexpr(2 if split else 1):
        go = (ok & (c.half1 if hh else c.half0)) if split else ok
        if go:
            if const_expr(nbytes == 16):
                for i in range_constexpr(2):
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [words[2 * i], tag, words[2 * i + 1], tag], fx.Int32
                        ),
                        r,
                        (base + 2 * i) * 2,
                        cache_modifier=CM_DEV,
                    )
            else:
                for i in range_constexpr(4):
                    bo.buffer_store(
                        fx.Vector.from_elements([words[i], tag], fx.Int32),
                        r,
                        (base + i) * 2,
                        cache_modifier=CM_DEV,
                    )


def _down_task(c, P, dpart, XQ, XS, ld):
    """One down task of this wave on its weights ``ld`` (in registers or in flight): the B operands and
    everything the stores need first (LDS and integer work that does not wait for the weights), then 5 chunks
    x 2 tiles of WMMAs chained in K order, bf16, and the routed columns' rows to ``dpart``."""
    S, NCT = c.S, (c.S + 15) // 16
    j = ld["s"] - P["s_lo"]
    # column n of tile ct = row slot 16 ct + n (slots >= S hold stale bytes: those columns are not stored)
    rows0 = XQ + (j * row_slots(S) + c.m) * ROW_WORDS
    bs = [
        [_b_operand(c, rows0 + 16 * ct * ROW_WORDS + kc * 32) for ct in range(NCT)]
        for kc in range(KCH)
    ]
    sbs = [
        fx.ptr_load(c.xi + (XS + (j * KCH + kc) * WAVE + c.lane)) for kc in range(KCH)
    ]
    oks, rows = [], []
    for ct in range(NCT):
        t = c.m + 16 * ct
        tc = fx.min(t, fx.Int32(S - 1))
        rk = _task_rank(c, P, ld["s"], tc)
        oks.append((t < S) & (rk < NPAIR))
        rows.append(
            _dp_pair(S, ld["sr"], 0, tc, fx.min(rk, fx.Int32(NPAIR - 1))) + c.h * 4
        )
    accs = [
        [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(NCT)] for _ in range(2)
    ]
    for kc in range(KCH):
        for ct in range(NCT):
            for tt in range(2):
                accs[tt][ct] = _wmma(
                    ld["a"][tt][kc],
                    bs[kc][ct],
                    accs[tt][ct],
                    ld["sa"][kc],
                    sbs[kc],
                    tt,
                    ct,
                )
    _pin([accs[tt][ct] for tt in range(2) for ct in range(NCT)])
    for ct in range(NCT):
        for tt in range(2):
            words = fx.Vector(accs[tt][ct]).to(fx.BFloat16).bitcast(fx.Int32)
            _put_task(
                c,
                dpart,
                rows[ct] + tt * DP_TILE,
                [words[i] for i in range(4)],
                oks[ct],
            )


@flyc.jit
def _chain(c, P, dpart, XQ, XS, k, prev):
    """The wave's tasks from k - 1 on: task k - 1's weights ``prev`` are in flight, the mids are staged. Task
    k's weights (if the wave has one) go out before task k - 1 computes: two tasks in flight."""
    if const_expr(k >= down_rounds(c.S)):
        _down_task(c, P, dpart, XQ, XS, prev)
    else:
        if P["k_hi"] > P["k_lo"] + k:
            nxt = _task_loads(c, P, k)
            _down_task(c, P, dpart, XQ, XS, prev)
            _chain(c, P, dpart, XQ, XS, k + 1, nxt)
        else:
            _down_task(c, P, dpart, XQ, XS, prev)


@flyc.jit
def _first_tasks(c, P, mid, dpart, XQ, XS, st0, first, l0):
    """The wave has task 0 (weights ``l0`` issued): task 1's weights if it has one, the staging, the tasks."""
    if const_expr(down_rounds(c.S) == 1):
        _stage_finish(c, P, mid, XQ, XS, st0, first)
        _down_task(c, P, dpart, XQ, XS, l0)
    else:
        if P["k_hi"] > P["k_lo"] + 1:
            l1 = _task_loads(c, P, 1)
            _stage_finish(c, P, mid, XQ, XS, st0, first)
            _down_task(c, P, dpart, XQ, XS, l0)
            _chain(c, P, dpart, XQ, XS, 2, l1)
        else:
            _stage_finish(c, P, mid, XQ, XS, st0, first)
            _down_task(c, P, dpart, XQ, XS, l0)


def stage_down(c, layer, h1_src, out_global, after_issue=None, plan=None, tap=False):
    """The layer's MoE down projection for the step's expert slots, the routed sum and the combine into the
    residual streams: ``mid`` (gate/up stage) + route tables (LDS) + ``h1`` + ``m.injp`` -> ``h2`` (bf16
    pairs [S][10240]), ``h2ssq`` (f32 [(t, b)][160]); ``out_global``: also the launch's ``h_out`` and its
    sum-of-squares partials. ``h1_src``: the ``h1`` mailbox's address or its ``("mb", addr, ...)`` source tuple.
    ``plan`` (shared slots): a ``down_plan`` the launch took earlier (default: taken here).

    Test builds: ``after_issue(c)`` runs in every wave once the loads it issues ahead are out (a test's producer
    feeding ``mid`` from inside the launch); ``tap``: the per-(row, rank) bf16 down outputs go to ``dpart`` on whole
    tiles too (on shared slots they are the hand-off to the combine)."""
    assert not isinstance(h1_src, tuple) or h1_src[0] == "mb", h1_src[0]
    h1_src = h1_src[1] if isinstance(h1_src, tuple) else h1_src
    if whole_tiles(c.S):
        _down_whole(c, layer, h1_src, out_global, after_issue, tap)
    else:
        _down_shared(c, layer, h1_src, out_global, after_issue, plan)


@flyc.jit
def _down_shared(c, layer, h1_src, out_global, after_issue, plan):
    """``stage_down`` on shared slots.

    A wave executes only the parts it has work in (a wave's instruction rate is a quarter of a SIMD's when all
    16 waves of a CTA run): a wave without a task issues and computes
    nothing, a wave whose (slot, row) is not routed skips the staging, and only the waves of rows t < S run
    the combine. Order in a wave: the staging poll's first loads, the weights of its first two tasks (both
    before anything is waited for), the staging, the tasks."""
    S = c.S
    # the staging area: the top of the work area, clear of the gate/up stage's rows (which start at M.ACT), so
    # a wave may enter this stage while other waves of its CTA are still in gate/up
    lds0 = (c.M.PERS - down_lds_words(S)) // 16 * 16
    assert RouteLayout(S).words <= c.M.TAIL - c.M.PERS and lds0 >= c.M.ACT
    XS, XQ = (lds0 + o for o in _lds_map(S))
    mid = c.mb(layer, "mid")
    dpart = c.mb(layer, "dpart")
    assert dict(LY.region_pairs(S, c.R))["dpart"] >= NPAIR * S * DP_PAIRS, S

    c.stamp(TL0)
    P = dict(down_plan(c, layer, out_global) if plan is None else plan)
    P["hook"] = after_issue
    assert not out_global or P["hs"] is not None, "take the plan with out_global"
    hs = P["hs"]
    st0 = _stage_round(c, P, mid, 0)
    first = st0["parts"][0]()
    if P["k_hi"] > P["k_lo"]:
        l0 = _task_loads(c, P, 0)
        c.stamp(TL0 + 1)
        _first_tasks(c, P, mid, dpart, XQ, XS, st0, first, l0)
    else:
        _stage_finish(c, P, mid, XQ, XS, st0, first)
    c.stamp(TL0 + 3)

    # combine of the die's 16-channel tile rg = 80 d + c on CTAs c < 80: wave = row
    if P["cl"] < CMB_CTAS:
        for ps in range_constexpr(-(-S // WAVES)):
            if c.wave + WAVES * ps < S:
                _combine_row(
                    c,
                    layer,
                    h1_src,
                    hs,
                    c.die * CMB_CTAS + P["cl"],
                    c.wave + WAVES * ps,
                )
        c.stamp(TL0 + 5)


@flyc.jit
def _combine_row(c, layer, h1_src, hout_ssq, rg, t):
    """The combine of row ``t`` (this wave's) and 16-channel tile ``rg``: lane = (branch b, channel pair p).
    One poll, five pairs a lane: lane (b, p) takes the row's down words of ranks b, b + 4, b + 8 (pair p), its
    residual word and its branch's gate; the lanes then gather the down words they need from their wave
    (``ds_bpermute``)."""
    S = c.S
    rl = RouteLayout(S)
    dpart = c.mb(layer, "dpart")
    injp = c.mb(layer, "m.injp")
    b = c.lane // 8
    p = c.lane % 8
    hidx = t * (HC_DIM // 2) + b * (HIDDEN // 2) + rg * 8 + p
    ND = -(-NPAIR // HC)
    cg = _poll(
        c,
        [
            (
                dpart,
                _dp_pair(S, rg >> 1, rg & 1, t, b + HC * i) + p,
                1,
                (b + HC * i) < NPAIR,
            )
            for i in range(ND)
        ]
        + [(h1_src, hidx, 1, None), (injp, (GATE_SLOT * S + t) * HC + b, 1, None)],
    )
    c.stamp(TL0 + 4)
    # y = sum over the ranks in order, fp32, multiply and add rounded separately (aiter's gather-reduce);
    # TOPW[t][10] is the shared expert's gate. Rank rk's word sits in lane (rk % 4, p); the lanes of branch 0
    # compute y, the others take theirs
    y0 = fx.Float32(0.0)
    y1 = fx.Float32(0.0)
    for rk in range_constexpr(NPAIR):
        wt = fx.ptr_load(c.xs + (c.M.PERS + rl.TOPW + t * 16 + rk))
        w = cg[rk // HC][0]
        v0, v1 = bf2_f32(lane_gather(w, (rk % HC) * 8 + p) if rk % HC else w)
        y0 = y0 + wt * v0
        y1 = y1 + wt * v1
    yw = (
        fx.Vector.from_elements([y0, y1], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )
    yw = lane_gather(yw, p)
    gate = cg[ND + 1][0].bitcast(fx.Float32)
    _publish_row(c, layer, hout_ssq, rg, t, hidx, yw, cg[ND][0], gate)


@flyc.jit
def _publish_row(c, layer, hout_ssq, rg, t, hidx, yw, hw, gate):
    """Row ``t``'s 16-channel tile ``rg`` of the new streams: lane (branch b, channel pair p) has the routed sum's
    bf16 pair ``yw``, its residual word ``hw`` (stream pair ``hidx``) and its branch's gate -> ``h2`` and ``h2ssq``;
    ``hout_ssq`` (the launch's last layer): also ``h_out`` and its partials."""
    tag = c.tag
    h2, h2ssq = c.mb(layer, "h2"), c.mb(layer, "h2ssq")
    b, p = c.lane // 8, c.lane % 8
    y0, y1 = bf2_f32(yw)
    r0, r1 = bf2_f32(hw)
    ow = (
        fx.Vector.from_elements(
            [fmath.fma(gate, y0, r0), fmath.fma(gate, y1, r1)], fx.Float32
        )
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )
    # publish: two half-wave stores (128 B each)
    if c.half0:
        bo.buffer_store(
            fx.Vector.from_elements([ow, tag], fx.Int32),
            rsrc(h2),
            hidx * 2,
            cache_modifier=CM_DEV,
        )
    if c.half1:
        bo.buffer_store(
            fx.Vector.from_elements([ow, tag], fx.Int32),
            rsrc(h2),
            hidx * 2,
            cache_modifier=CM_DEV,
        )
    o0, o1 = bf2_f32(ow)
    ss = o0 * o0 + o1 * o1
    for off in (4, 2, 1):
        ss = xred(ss, off, lambda a_, b_: a_ + b_)
    sidx = (t * HC + b) * NPART + rg
    if p == 0:
        bo.buffer_store(
            fx.Vector.from_elements([ss.bitcast(fx.Int32), tag], fx.Int32),
            rsrc(h2ssq),
            sidx * 2,
            cache_modifier=CM_DEV,
        )
    if const_expr(hout_ssq is not None):
        bo.buffer_store(ow, rsrc(c.h_out), hidx)
        if p == 0:
            bo.buffer_store(ss.bitcast(fx.Int32), rsrc(hout_ssq), sidx)


# ================================================================ whole tiles
CMB_WAVE0 = 13  # the first of the waves that combine, a wave a tile (gate/up's first pairs: no down weights)


def tile_split(S):
    """(CTAs a row, output tiles a CTA has at least, at most)."""
    cpr = BLOCKS // S // 8 * 8  # every XCD alike
    return cpr, NRG // cpr, -(-NRG // cpr)


def whole_tiles(S):
    """Whether ``stage_down`` takes the whole-tiles map: a wave holds its rank's weights of every tile of the CTA
    (45 VGPRs a tile) and there is a wave a tile to combine."""
    return tile_split(S)[2] <= WAVES - CMB_WAVE0


def tiles_of(bid, S):
    """Host mirror of ``_tiles``: (row, first tile, tiles) of a CTA; no tiles past the rows."""
    cpr = tile_split(S)[0]
    t, k = divmod(bid, cpr)
    die, slot = die_of(bid)
    j = die * (cpr // 2) + k // 8 * 4 + (slot + k // 16) % 4
    lo, hi = -(-j * NRG // cpr), -(-(j + 1) * NRG // cpr)
    return (t, lo, hi - lo) if t < S else (S - 1, 0, 0)


def _tiles(c):
    """(row, first output tile, tiles) of this CTA. A die has one half of the row's tiles, in order; the CTAs with
    one tile more alternate over the XCDs."""
    cpr = tile_split(c.S)[0]
    t = _udiv(c.bid, cpr)
    k = c.bid - t * cpr
    j = c.die * (cpr // 2) + (k >> 3) * 4 + ((c.dslot + (k >> 4)) & 3)
    lo = _udiv(j * NRG + cpr - 1, cpr)
    n = _udiv((j + 1) * NRG + cpr - 1, cpr) - lo
    return fx.min(t, fx.Int32(c.S - 1)), lo, (t < c.S).select(n, fx.Int32(0))


def lane_off(c):
    """This lane's word offsets in a tile's weights / scale dwords (opaque and small: ``moe_gu.gu_lane_off``)."""
    return (
        fresh(c.m * 4 + c.h * 64) & 0x1FFFFFFF,
        fresh(c.m) & 0x1FFFFFFF,
    )


def no_weights(S):
    """[tile] undefined weights (A operands, scale dwords a chunk): what a wave without a rank carries."""

    def v8():
        return fx.Vector(llvm.PoisonOp(T.vec(8, T.i32)).result)

    def v1():
        return fx.Int32(llvm.PoisonOp(T.i32).result)

    chunks = range(KCH)
    return [
        ([v8() for _ in chunks], [v1() for _ in chunks])
        for _ in range(tile_split(S)[2])
    ]


@flyc.jit
def lds_wait(c, at, n):
    """Wave-uniform: until the counter at LDS words ``at`` .. + 31 (a copy a lane) has reached ``n``."""
    p = fx.Int32(llvm.ptrtoint(T.i32, (c.xi + (at + c.lane)).llvm_ptr))

    def load():  # opaque: LLVM would move the load out of the loop
        asm = "ds_load_b32 $0, $1\n\ts_wait_dscnt 0"
        v = llvm.inline_asm(T.i32, [p.ir_value()], asm, "=&v,v", has_side_effects=True)
        return uniform(fx.Int32(v))

    v = load()
    while v < n:
        rocdl.s_sleep(4)
        v = load()


@flyc.jit
def rank_issue(c, layer, g0, g1, ws, off):
    """Wave w < 11: the weights of rank w's expert for the CTA's tiles g0 .. g1 - 1, in flight (a tile the CTA does
    not have reads a zero-size buffer). ``ws``: ``no_weights`` or an earlier call's result; returned with those
    tiles filled in. The route tables' TOPI has to be in LDS."""
    t, lo, n = _tiles(c)
    dn, dns = down_ptrs(c, layer)
    ws = list(ws)
    if const_expr(g1 > g0):
        if (c.wave < NPAIR) & (n > g0):
            top = c.M.PERS + RouteLayout(c.S).TOPI + t * 16
            e = uniform(fx.ptr_load(c.xi + (top + c.wave)))
            for g in range_constexpr(g0, g1):
                nb = (n > g).select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
                rg = lo + g
                wb = dn + fx.Int64(e) * DN_BYTES + fx.Int64(rg) * (TILE_WORDS * 4)
                # two tiles share a super-row's scale dwords, 16 lanes each
                sr = (rg >> 1) * (SR_SWORDS * 4) + (rg & 1) * 64
                sb = dns + fx.Int64(e) * DN_SBYTES + fx.Int64(sr)
                ws[g] = _tile_loads(rsrc(wb, nb), rsrc(sb, nb), off)
    return ws


def _tile_loads(rw, rs, off):
    """A tile's 5 chunks: ([A operands], [scale dwords])."""

    def ld(r, i, n):
        return bo.buffer_load(r, i, vec_width=n, dtype=T.i32, cache_modifier=CM_NT)

    sa = [fx.Int32(ld(rs, off[1] + kc * 32, 1)) for kc in range(KCH)]
    a = [
        _cat([fx.Vector(ld(rw, off[0] + kc * 256 + q * 128, 4)) for q in range(2)])
        for kc in range(KCH)
    ]
    return a, sa


@flyc.jit
def _rank_record(c, mid, t, at):
    """Wave w: the pairs of row ``t``'s record of rank w into this wave's LDS words ``at`` .. (code words, then the
    chunks' scale dwords), readable by this wave when it returns."""
    p8 = _lds_bytes(c.xi)
    us = [c.lane + WAVE * i for i in range(-(-MID_U // WAVE))]
    rec = (t * NPAIR + c.wave) * MID_DW
    got = _poll(c, [(mid, rec + 2 * u, 2, u < MID_U) for u in us])
    for i in range_constexpr(len(us)):
        u = us[i]
        if u < MID_CODE // 2:
            fx.ptr_store(fx.Vector.from_elements(got[i], fx.Int32), c.xi + (at + 2 * u))
        if (u >= MID_CODE // 2) & (u < MID_U):
            b = 2 * u - MID_CODE  # even: the scales of blocks b, b + 1
            at8 = (at + ROW_WORDS + b // 4) * 4 + b % 4
            fx.ptr_store(fx.Uint8((got[i][0] >> (8 * (b % 4))) & 0xFF), p8 + at8)
            fx.ptr_store(
                fx.Uint8((got[i][1] >> (8 * (b % 4) + 8)) & 0xFF), p8 + (at8 + 1)
            )
    rocdl.s_wait_dscnt(0)


@flyc.jit
def _rank_tiles(c, mid, t, n, ws, rec, out):
    """Wave w: rank w of row ``t`` through its weights ``ws`` of the CTA's ``n`` tiles -> LDS words ``out`` + [tile]
    [16 ranks][8 bf16 pairs]. The row is column 0 of the WMMAs (lanes 0 and 16); the other columns are not used and
    their lanes load nothing."""
    at = rec + c.wave * (ROW_WORDS + 12)
    _rank_record(c, mid, t, at)
    quads = [[fx.Vector.filled(4, 0, fx.Int32) for _ in range(4)] for _ in range(KCH)]
    sb = [fx.Int32(0) for _ in range(KCH)]
    if c.m == 0:
        quads = [
            [
                fx.Vector(
                    fx.ptr_load(
                        c.xi + (at + kc * 32 + c.h * 4 + 8 * q), result_type=_v4i()
                    )
                )
                for q in range(4)
            ]
            for kc in range(KCH)
        ]
        sb = [fx.ptr_load(c.xi + (at + ROW_WORDS + kc)) for kc in range(KCH)]
    b = [_cat(q) for q in quads]
    for g in range_constexpr(len(ws)):
        if n > g:
            a, sa = ws[g]
            acc = fx.Vector.filled(8, 0.0, fx.Float32)
            for kc in range_constexpr(KCH):
                acc = _wmma(a[kc], b[kc], acc, sa[kc], sb[kc], 0, 0)
            _pin([acc])
            words = fx.Vector(acc).to(fx.BFloat16).bitcast(fx.Int32)
            if c.m == 0:
                half = fx.Vector.from_elements([words[e] for e in range(4)], fx.Int32)
                fx.ptr_store(half, c.xi + (out + (g * 16 + c.wave) * 8 + c.h * 4))


@flyc.jit
def _tap_outputs(c, layer, t, lo, n, out):
    """A test's: the (row, rank) down outputs to ``dpart`` (``dp_pair``)."""
    dpart = c.mb(layer, "dpart")
    put = c.put
    for i in range_constexpr(-(-tile_split(c.S)[2] * 128 // THREADS)):
        v = c.tid + THREADS * i
        g, rk, p = v // 128, (v // 8) % 16, v % 8
        if (g < n) & (rk < NPAIR):
            rg = lo + g
            word = fx.ptr_load(c.xi + (out + v))
            put(dpart, _dp_pair(c.S, rg >> 1, rg & 1, t, rk) + p, word)


@flyc.jit
def _sum_tile(c, layer, hs, rg, t, hidx, hw, gate, out):
    """Tile ``rg`` of row ``t`` (its down outputs at LDS words ``out`` + [16 ranks][8]): the sum over the ranks in
    order, fp32, multiply and add rounded separately (aiter's gather-reduce), and the combine. A lane reads one of
    the row's weights and all lanes take all 11 from it: 32 lanes that load one LDS word are served one by one."""
    top = c.M.PERS + RouteLayout(c.S).TOPW + t * 16
    wl = fx.ptr_load(c.xi + (top + c.lane % 16))
    ys = [fx.ptr_load(c.xi + (out + r * 8 + c.lane % 8)) for r in range(NPAIR)]
    y0, y1 = fx.Float32(0.0), fx.Float32(0.0)
    for r in range_constexpr(NPAIR):
        wt = read_lane_i32(wl, r).bitcast(fx.Float32)
        v0, v1 = bf2_f32(ys[r])
        y0 = y0 + wt * v0
        y1 = y1 + wt * v1
    y = fx.Vector.from_elements([y0, y1], fx.Float32)
    yw = y.to(fx.BFloat16).bitcast(fx.Int32)[0]
    _publish_row(c, layer, hs, rg, t, hidx, yw, hw, gate)


@flyc.jit
def _down_whole(c, layer, h1_src, out_global, after_issue, tap):
    """``stage_down`` on whole tiles."""
    S, wave, lane = c.S, c.wave, c.lane
    most = tile_split(S)[2]
    # LDS, the top of the work area: [tile][16 ranks][8] outputs, then a record a rank
    out = (c.M.PERS - most * 128 - NPAIR * (ROW_WORDS + 12)) // 16 * 16
    rec = out + most * 128
    assert RouteLayout(S).words <= c.M.TAIL - c.M.PERS and out >= c.M.ACT
    mid, injp = c.mb(layer, "mid"), c.mb(layer, "m.injp")
    hs = c.gptr(G_HOUT_SSQ) if out_global else None
    if const_expr(hs is not None):
        pin_s(hs)
    c.stamp(TL0)
    t, lo, n = _tiles(c)
    ws = moe_state(c).get(("down", layer))
    if const_expr(ws is None):
        ws = rank_issue(c, layer, 0, most, no_weights(S), lane_off(c))
    c.stamp(TL0 + 1)
    if const_expr(after_issue is not None):
        after_issue(c)
    g = wave - CMB_WAVE0
    combines = (g >= 0) & (g < n)
    b, p = lane // 8, lane % 8
    hidx = t * (HC_DIM // 2) + b * (HIDDEN // 2) + (lo + g) * 8 + p
    hw, gate = fx.Int32(0), fx.Int32(0)
    if (wave < NPAIR) & (n > 0):
        _rank_tiles(c, mid, t, n, ws, rec, out)
    if combines:
        gslot = (GATE_SLOT * S + t) * HC + b
        got = _poll(c, [(h1_src, hidx, 1, None), (injp, gslot, 1, None)])
        hw, gate = got[0][0], got[1][0]
    c.stamp(TL0 + 2)
    c.barrier()
    c.stamp(TL0 + 3)
    if const_expr(tap):
        _tap_outputs(c, layer, t, lo, n, out)
    if combines:
        gt = gate.bitcast(fx.Float32)
        _sum_tile(c, layer, hs, lo + g, t, hidx, hw, gt, out + g * 128)
    c.stamp(TL0 + 5)
