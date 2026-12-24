# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""Kernel-side base library of the Qwen3.8-Flash-Next gfx1250 (MI455) monokernel.

Every stage is written against the per-launch context ``c`` (``Ctx``) built by the
launch (``kernel.py``) or by the stage harness (``harness.py``): the thread / lane /
wave / CTA ids, the pointer table, the LDS arena and its map, the step tag and the
guard. ``BASE_API.md`` next to this file is the reference; the rules a stage must
keep:

* a launch is 256 CTAs x 512 threads = 16 wave32; a wave has 256 VGPRs, so at most
  about 48 ``b128`` loads in flight a wave;
* hand-offs are tagged 8-byte pairs: device-scope stores of less than 256 bytes an
  instruction (``put`` stores a wave's pairs in two half-wave instructions), no
  ``wait_stores`` and no flag, polled device scope with one lane a pair, every wait
  under the guard;
* the only barrier is the LDS one (``c.barrier()``): ``gpu.barrier()`` drains the
  weight loads in flight;
* WMMA needs every lane: the control flow around a matrix unit is wave-uniform, and
  results are masked, never instructions.

Functions that branch on traced values are ``@flyc.jit`` (FlyDSL rewrites their
control flow); a stage function that does so must be too.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    clock,
    fresh,
    global_load,
    global_ptr,
    hw_exp,
    hw_rcp,
    hw_rsq,
    lanes_below,
    read_lane_i32,
    rsrc,
    sload64,
    uniform,
    uniform64,
    wave_incl_scan,
    wave_max,
    wave_sum,
    wave_umax,
    xred,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.common.sync import MASK_OOB, _spin, _spin_masked

from . import layout as LY
from .config import EPS, HC_DIM, HIDDEN, MonoBuild

__all__ = [
    "ACC",
    "CM_DEV",
    "CM_NT",
    "Ctx",
    "Emit",
    "POLL_MAX",
    "POLL_MODE",
    "THREADS",
    "TL_GEMM_EMIT",
    "TL_GEMM_ISSUED",
    "TL_GEMM_MMA",
    "TL_GEMM_STAGED",
    "TL_STAGE_POLLED",
    "TL_STAGE_SCALED",
    "Unit",
    "WAVE",
    "WAVES",
    "acc_axpy",
    "act_gemm",
    "act_gemm8",
    "bcol",
    "bcol8",
    "bf16_mag",
    "clamp448",
    "combine_rows",
    "emit_bf_rows",
    "emit_f32_rows",
    "fp8_bf16x8",
    "fp8_pack4",
    "fp8_quant4",
    "fp8_scale",
    "gemm_tile",
    "h_quads",
    "h_words",
    "hn_value",
    "load_b",
    "mag_f32",
    "make_ctx",
    "mma_units",
    "mul_b",
    "mx8_quant_block",
    "mx8_scale",
    "pin",
    "src_rstd",
    "stage_bf16",
    "stage_bf16_global",
    "stage_bf16_mb",
    "stage_f8",
    "stage_f8_mb",
    "stage_mx8",
    "tile_base",
    "unit_a8w4",
    "unit_bf16",
    "unit_f8",
    "bf2_f32",
    "bf16_pair",
    "bf16_round",
    "butterfly",
    "clock",
    "fresh",
    "global_load",
    "hw_exp",
    "hw_rcp",
    "hw_rsq",
    "lanes_below",
    "read_lane_i32",
    "rsrc",
    "sigmoid",
    "uniform",
    "uniform64",
    "wave_umax",
    "xred",
    "xshfl",
]

WAVE = LY.LANES
ACC = LY.ACC
# mailbox specs polled per batch: 2 VGPRs a pair stay live across the wait
POLL_MAX = 12
NEG_INF = -3.0e38
BSUM_CHUNK = 64  # values a ``block_sums`` round exchanges
# timeline points of the GEMM drivers (``c.stamp``; only in a stamping build): the
# first weights issued, the activation staged, a round's WMMAs done, its outputs put
TL_GEMM_ISSUED, TL_GEMM_STAGED, TL_GEMM_MMA, TL_GEMM_EMIT = 8, 9, 10, 11
# ... and of the staging functions: the first poll round returned in thread 0's wave,
# the rows' FP8 scales are in LDS
TL_STAGE_POLLED, TL_STAGE_SCALED = 12, 13
# How a pending poll re-polls. "full": every spec every round. A wide wait that does
# so floods the memory system (256 CTAs x 512 lanes x 5 items are 10 MB a round, next
# to the weights in flight). "probe": a lane none of whose specs is current re-polls
# only its last spec, and everything again once something of it is current.
POLL_MODE = "probe"


@fx.struct
class Smem:
    work: fx.Array[fx.Float32, LY.LDS_WORDS, 16]


def sigmoid(v):
    return hw_rcp(fx.Float32(1.0) + hw_exp(-v))


def _cta_index(block):
    """The CTA index that placement counts with: workgroup ``block`` with ``% 8`` = the
    XCD as ``layout.DIE_XCDS`` numbers them. A launch deals its workgroups to the XCDs in
    turn, but the XCD that gets the first one differs from launch to launch, so the XCD
    is read from the hardware: message RTN_GET_SE_HW_ID, bits 19:16 = the XCC id. XCCs
    0..3 and 4..7 are the two dies. Every workgroup of a launch is shifted alike, so this
    permutes the CTAs; it decides where a task runs, never a result."""
    hw = fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_sendmsg_rtn_b32 $0, 0x87\n\ts_wait_kmcnt 0x0",
            "=s",
            has_side_effects=True,
        )
    )
    xcd = (((hw >> 16) & 15) + LY.XCC0_XCD) & (LY.XCDS - 1)
    return (block & ~(LY.XCDS - 1)) | xcd


class Opaque:
    """A build-time object that traced control flow may carry. FlyDSL passes every
    object a traced ``if`` / ``while`` body calls a method on through the region as
    IR values: these carry none and come back themselves (their traced fields are
    defined before the region)."""

    def __extract_to_ir_values__(self):
        return []

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        assert not values and exemplar is not None
        return exemplar


def _i32(v):
    """The 32 bits of an f32 / int value as Int32."""
    return v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)


class Ctx(Opaque):
    """The per-launch context every stage takes as ``c``.

    Build-time (Python) fields: ``key`` (MonoBuild), ``R``, ``L``, ``S`` (= ``NT`` rows),
    ``NCT`` (WMMA column tiles of the rows), ``G`` (256 CTAs), ``plan``, ``GI`` (the
    pointer table's global row), ``regions`` (scratch layout), ``M`` (LDS map, word
    offsets: ``layout.lds_map``).

    Traced fields: ``tid`` (0..511), ``lane`` (0..31), ``wave`` (0..15, wave-uniform:
    an SGPR), ``m`` = lane % 16 (WMMA A row / B column), ``h`` = lane // 16, ``bid``
    (CTA, wave-uniform), ``dslot`` / ``die`` (die-ordered slot, die), ``tag`` (this
    launch's mailbox tag), ``step``; the launch arguments ``h_in``, ``h_out``,
    ``ptab``, ``scratch``, ``epoch``, ``launch_id``; the LDS arena as ``xs`` (f32),
    ``xi`` (i32), ``xb`` (bf16, element index = 2 x word) and ``red`` (the accumulator
    exchange area).

    ``fresh()`` re-materializes the thread ids through an opaque move; call it between
    stages, never under traced control flow (no method assigns a field there).
    """

    def __init__(self, key: MonoBuild, h_in, h_out, ptab, scratch, epoch, launch_id):
        LY.check_target()
        self.key = key
        self.R, self.L = key.nreq, key.ntok
        self.S = self.NT = key.nreq * key.ntok
        self.NCT = LY.nct(self.S)
        self.G = BLOCKS
        self.plan = key.layers
        self.GI = len(self.plan)
        self.regions, self.scratch_bytes = LY.scratch_layout(
            len(self.plan) + 2, self.S, self.R
        )
        self.M = LY.lds_map(self.S)
        self.h_in, self.h_out, self.ptab = h_in, h_out, ptab
        self.scratch, self.epoch = scratch, epoch
        # the MTP inputs' addresses; a draft step is one launch, launch 0
        self.hin_addr = self.ids_addr = None
        if key.mtp_args:
            self.hin_addr, self.ids_addr, launch_id = h_in, launch_id, fx.Int32(0)
        self.launch_id = launch_id = fx.Int32(launch_id)
        self.timeline = None  # set by a stamping build (harness)
        self.poll_mode = POLL_MODE  # how ``poll`` re-polls (a test may change it)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        self.xs = lds.work.ptr
        # one store through an opaque address keeps the whole arena in the code
        # object even when a launch uses little of it: more than 160 KB of LDS is
        # what makes a WGP hold exactly one CTA (bid % 8 = XCD, all 256 co-resident)
        top = fx.Int32(llvm.ptrtoint(T.i32, self.xs.llvm_ptr)) + (LY.LDS_WORDS - 1) * 4
        llvm.StoreOp(
            as_ir_value(fx.Int32(0)),
            llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(top)).result,
            alignment=4,
        )
        self.xi = fx.recast_iter(fx.Int32, self.xs)
        self.xb = fx.recast_iter(fx.BFloat16, self.xs)
        self.red = self.xs + self.M.RED
        self.v4f = fx.Vector.make_type(4, fx.Float32)
        self.v4i = fx.Vector.make_type(4, fx.Int32)
        self.v8f = fx.Vector.make_type(ACC, fx.Float32)
        self.tid0 = fx.thread_idx.x
        self.bid = _cta_index(fx.block_idx.x)
        self._ids(self.tid0)
        # die-ordered slot of this CTA (layout.die_slot): bid % 8 is the XCD, XCDs
        # {0, 5, 6, 7} / {1, 2, 3, 4} are the two dies
        x = self.bid & 7
        die = (fx.Int32(0x1E) >> x) & 1
        rank = (die == 1).select(x - 1, (x == 0).select(fx.Int32(0), x - 4))
        self.die = die
        self.dslot = die * LY.DIE_CTAS + (self.bid >> 3) * 4 + rank
        # this launch's tag. The step is word 0 of the guard block, which the host moves
        # on, or the workgroup's own word, which no other workgroup reads or writes: it
        # can move on (``end_step``) while others of the launch have not started
        if key.steps == "host":
            self.step = uniform(
                bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32)
            )
        else:
            self.own_step = LY.EPOCH_OWN + 2 * fx.Int32(fx.block_idx.x)
            self.step = uniform(
                bo.buffer_load(
                    rsrc(epoch),
                    self.own_step,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
        self.tag = self.step * LY.LAUNCH_SLOTS + launch_id + 1

    # ------------------------------------------------------------ ids
    def _ids(self, tid):
        self.tid = tid
        self.lane = tid % WAVE
        self.wave = uniform(tid // WAVE)
        self.m = self.lane % 16
        self.h = self.lane // 16
        # the two lane halves as masks LLVM cannot relate to each other (two opaque
        # copies): ``put`` stores a wave's pairs as two half-wave instructions, which
        # LLVM would otherwise merge back into one 256-byte store
        self.half0 = fresh(self.h) == 0
        self.half1 = fresh(self.h) == 1

    def fresh(self):
        """Re-materialize tid / lane / wave / m / h (an opaque ``v_mov``), so LLVM
        does not keep one stage's lane math live in the next. Top level only."""
        self._ids(fresh(self.tid0))

    def tcol(self, ct):
        """The row of this lane's WMMA B / C column in column tile ``ct`` (clamped:
        columns >= S duplicate the last row; mask their results)."""
        return fx.min(self.m + 16 * ct, self.S - 1)

    # ------------------------------------------------------------ pointers
    def ptr(self, layer, slot):
        """Pointer ``slot`` (``layout.P_*``) of pointer-table row ``layer`` (Python
        ints): a wave-uniform Int64 from a scalar load, so it never waits on the
        vector loads in flight."""
        return sload64(self.ptab + fx.Int64((layer * LY.N_PTR + slot) * 8))

    def gptr(self, slot):
        """Pointer ``slot`` (``layout.G_*``) of the global row."""
        return self.ptr(self.GI, slot)

    def mb(self, layer, name):
        """Address of mailbox region ``name`` of ``layer`` (``layout.scratch_layout``)."""
        return self.scratch + fx.Int64(self.regions[f"L{layer}.{name}"])

    def rsrc_if(self, addr, live, nbytes):
        """Buffer descriptor of ``nbytes`` at ``addr`` that is empty when the
        wave-uniform ``live`` is false: loads then return 0 with no traffic and
        stores are dropped (a CTA without the task runs the same code)."""
        return rsrc(
            addr, fx.Int64(fx.Int32(live.select(fx.Int32(nbytes), fx.Int32(0))))
        )

    # ------------------------------------------------------------ LDS
    def lds_ld(self, p, i):
        return fx.ptr_load(p + i)

    def lds_st(self, p, i, v):
        fx.ptr_store(v, p + i)

    def barrier(self):
        """The LDS-only workgroup barrier: waits for this wave's LDS
        accesses, never for its global loads (``gpu.barrier()`` would drain the
        weight loads in flight). Every wave of the CTA must reach it."""
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)

    @flyc.jit
    def end_step(self):
        """Move this workgroup's step on, as ``put`` stores a pair. Only behind a
        ``barrier`` after the last use of ``tag``: its other waves have read the word by
        then. Workgroup 0 keeps word 0 of the guard block in step, which only the fault
        injection reads (``guard.armed``; a launch early at worst)."""
        if self.tid0 == 0:
            nxt = self.step + 1
            pair = fx.Vector.from_elements([nxt, nxt], fx.Int32)
            r = rsrc(self.epoch)
            bo.buffer_store(pair, r, self.own_step, cache_modifier=CM_DEV)
            if self.own_step == LY.EPOCH_OWN:
                bo.buffer_store(nxt, r, 0, cache_modifier=CM_DEV)

    # ------------------------------------------------------------ placement
    def placed(self, base=0, mode="bid"):
        """This CTA's task index in a stage placed at ``base`` (``layout.task_cta`` is
        the host-side inverse): the stage's tasks are the indices below its task
        count. ``"bid"``: task k on CTA (base + k) % 256; ``"die"``: on die-ordered
        slot (base + k) % 256 (one die, then the other); ``"spread"``: on die k % 2,
        die slot (base + k // 2) % 128."""
        G, D = self.G, LY.DIE_CTAS
        assert isinstance(base, int) and mode in LY.PLACE_MODES, (base, mode)
        if mode == "bid":
            base %= G
            return self.bid if base == 0 else (self.bid + (G - base)) % G
        if mode == "die":
            base %= G
            return self.dslot if base == 0 else (self.dslot + (G - base)) % G
        base %= D
        return 2 * (((self.dslot & (D - 1)) + (D - base)) % D) + self.die

    def slot_cta(self, slot):
        """The CTA of die-ordered ``slot`` (traced; ``layout.slot_cta``)."""
        i = slot & (LY.DIE_CTAS - 1)
        q = i & 3
        on1 = (slot & (self.G - 1)) >= LY.DIE_CTAS
        x = on1.select(q + 1, (q == 0).select(fx.Int32(0), q + 4))
        return (i >> 2) * LY.XCDS + x

    # ------------------------------------------------------------ mailboxes
    @flyc.jit
    def put(self, addr, i, v, split=True):
        """Tagged pair ``i`` of the mailbox at ``addr`` := (v, tag): one 8-byte
        device-scope store a lane, nothing waited for. ``split`` (default): the
        wave's stores go out as two half-wave instructions (16 lanes x 8 B = 128 B);
        an instruction that stores 256 B or more takes more than twice as long to
        arrive. Pass ``split=False`` only where fewer than 32 lanes of a wave store."""
        data = fx.Vector.from_elements([_i32(v), self.tag], fx.Int32)
        r = rsrc(addr)
        if const_expr(split):
            if self.half0:
                bo.buffer_store(data, r, fx.Int32(i) * 2, cache_modifier=CM_DEV)
            if self.half1:
                bo.buffer_store(data, r, fx.Int32(i) * 2, cache_modifier=CM_DEV)
        else:
            bo.buffer_store(data, r, fx.Int32(i) * 2, cache_modifier=CM_DEV)

    def put_bf(self, addr, i, a, b, split=True):
        """Pair ``i`` := the bf16 pair (a, b) (a in the low half), rounded to nearest even."""
        self.put(addr, i, bf16_pair(a, b), split)

    def put_words(self, addr, i, words, split=True):
        """Pairs ``i`` .. := ``words`` (f32 / i32), a store a pair."""
        for j in range_constexpr(len(words)):
            self.put(addr, i + j, words[j], split)

    def put4(self, addr, i, vals, split=True):
        """Pairs ``i`` .. ``i + 3`` := the four ``vals`` (gfx950's two 16-byte stores
        are four 8-byte ones here: 8 B a lane keeps an instruction under 256 B)."""
        self.put_words(addr, i, list(vals[:4]), split)

    @flyc.jit
    def poll(self, specs, batch=POLL_MAX):
        """Wait for tagged pairs and return their value words.

        ``specs`` = [(addr, pair index, npairs in {1, 2}[, ok])] -> [[Int32 bits] * npairs].
        Every lane loads its own pairs (device scope) and re-polls, with ``s_sleep 1``
        between, until all its tags are current; the wait runs under the guard. While
        none of a lane's specs is current its re-polls load only the last spec
        (``POLL_MODE``: a wide wait otherwise floods the memory system). A spec with a false (per-lane)
        ``ok`` is not loaded nor waited for and returns 0. More than ``batch`` specs
        are polled in batches (their words stay live across a batch's wait: 2 VGPRs a
        pair). Keep a lane's specs few: one lane over many pairs is much slower than a
        pair a lane."""
        if const_expr(len(specs) == 0):
            return []
        if const_expr(len(specs) > batch):
            return self.poll(specs[:batch], batch) + self.poll(specs[batch:], batch)
        tag = self.tag
        oks = [sp[3] if len(sp) > 3 else None for sp in specs]

        mode = self.poll_mode
        assert mode in ("full", "probe"), mode
        oob = fx.Int32(MASK_OOB // 4)  # past the descriptor: zeros, no traffic

        def load(prev):
            """The specs' words. A re-poll (``prev``: the words of the poll before) of a
            lane that has nothing current yet loads only its last spec."""
            offs = []
            for sp, ok in zip(specs, oks):
                off = fx.Int32(sp[1]) * 2
                if const_expr(ok is not None):
                    off = ok.select(off, oob)
                offs.append(off)
            if const_expr(prev is not None and mode == "probe" and len(specs) > 1):
                wait1, e = None, 0  # nothing of this lane is current yet
                for sp, ok in zip(specs, oks):
                    st = prev[e + 1] != tag
                    for q in range_constexpr(1, sp[2]):
                        st = st | (prev[e + 2 * q + 1] != tag)
                    if const_expr(ok is not None):
                        st = st & ok
                    wait1 = st if wait1 is None else (wait1 & st)
                    e += 2 * sp[2]
                for k in range_constexpr(len(specs) - 1):
                    offs[k] = wait1.select(oob, offs[k])
            words = []
            for k, sp in enumerate(specs):
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(sp[0], MASK_OOB),
                        offs[k],
                        vec_width=2 * sp[2],
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                words += [w[q] for q in range(2 * sp[2])]
            return fx.Vector.from_elements(words, fx.Int32)

        nw = sum(2 * sp[2] for sp in specs)
        okw = []
        for sp, ok in zip(specs, oks):
            okw += [ok] * sp[2]

        def pending(v):
            bad = None
            for q in range_constexpr(nw // 2):
                bq = v[2 * q + 1] != tag
                if const_expr(okw[q] is not None):
                    bq = bq & okw[q]
                bad = bq if bad is None else (bad | bq)
            return bad

        if const_expr(mode == "full"):
            v = _spin(lambda: load(None), pending)
        else:
            v = _spin_masked(load, pending, 1)
        res, e = [], 0
        for sp, ok in zip(specs, oks):
            vals = [v[e + 2 * q] for q in range(sp[2])]
            if const_expr(ok is not None):
                vals = [ok.select(x, fx.Int32(0)) for x in vals]
            res.append(vals)
            e += 2 * sp[2]
        return res

    # ------------------------------------------------------------ wave32 reductions
    def wave_sum(self, v):
        """Sum of ``v`` over the wave's 32 lanes (butterfly 16, 8, 4, 2, 1), in every lane."""
        return wave_sum(v)

    def wave_max(self, v):
        """Maximum of ``v`` over the wave, in every lane."""
        return wave_max(v)

    def wave_incl_scan(self, v):
        """Inclusive prefix sum of an Int32 over the wave, in lane order."""
        return wave_incl_scan(v, self.lane)

    def half_red(self, v, op=None):
        """Reduce ``v`` over this lane's 16-lane half (butterfly 8, 4, 2, 1; ``op``
        defaults to +): the row sum of a WMMA accumulator VGPR over its 16 columns."""
        if op is None:
            return butterfly(v, (8, 4, 2, 1))
        return butterfly(v, (8, 4, 2, 1), op)

    @flyc.jit
    def block_sums(self, vs):
        """CTA totals of each per-thread f32 in ``vs``, in every thread: a wave sum,
        then the 16 wave sums in wave order through the LDS (BSUM area; two LDS
        barriers). Every thread of the CTA must call it."""
        if const_expr(len(vs) > BSUM_CHUNK):
            return self.block_sums(vs[:BSUM_CHUNK]) + self.block_sums(vs[BSUM_CHUNK:])
        return self._block_red(vs, False)

    @flyc.jit
    def block_maxs(self, vs):
        """``block_sums`` with max (f32)."""
        if const_expr(len(vs) > BSUM_CHUNK):
            return self.block_maxs(vs[:BSUM_CHUNK]) + self.block_maxs(vs[BSUM_CHUNK:])
        return self._block_red(vs, True)

    @flyc.jit
    def _block_red(self, vs, is_max):
        bs = self.xs + self.M.BSUM
        ws = [wave_max(v) if is_max else wave_sum(v) for v in vs]
        if self.lane == 0:
            for i in range_constexpr(len(vs)):
                fx.ptr_store(ws[i], bs + (i * WAVES + self.wave))
        self.barrier()
        tots = []
        for i in range_constexpr(len(vs)):
            parts = []
            for q in range_constexpr(WAVES // 4):
                w4 = fx.Vector(
                    fx.ptr_load(bs + (i * WAVES + 4 * q), result_type=self.v4f)
                )
                parts += [w4[e] for e in range(4)]
            t = parts[0]
            for w in range_constexpr(1, WAVES):
                t = fx.max(t, parts[w]) if is_max else t + parts[w]
            tots.append(t)
        self.barrier()
        return tots

    @flyc.jit
    def block_excl_scan(self, v):
        """(exclusive prefix sum of the Int32 ``v`` over the CTA in thread order, CTA
        total), through the LDS BSUM area (two LDS barriers)."""
        bs = fx.recast_iter(fx.Int32, self.xs + self.M.BSUM)
        incl = wave_incl_scan(v, self.lane)
        if self.lane == WAVE - 1:
            fx.ptr_store(incl, bs + self.wave)
        self.barrier()
        off = fx.Int32(0)
        tot = fx.Int32(0)
        for w in range_constexpr(WAVES):
            cnt = fx.ptr_load(bs + w)
            off = off + (self.wave > w).select(cnt, fx.Int32(0))
            tot = tot + cnt
        self.barrier()
        return incl - v + off, tot

    # ------------------------------------------------------------ accumulator exchange
    def zero_acc(self, n=None):
        """``n`` (default NCT) zero WMMA accumulators (8 f32 a lane each)."""
        return [fx.Vector.filled(ACC, 0.0, fx.Float32)] * (self.NCT if n is None else n)

    def store_acc(self, acc, tile=0, nct=None):
        """This lane's accumulators ``acc`` (a list of ``nct`` column tiles) -> the
        exchange area: slot (tile * nct + ct) holds [wave][lane][8] f32 (one 32 B LDS
        store a lane and column tile). Follow with ``c.barrier()``."""
        nct = self.NCT if nct is None else nct
        assert len(acc) == nct and (tile + 1) * nct * LY.RED_SLOT <= self.M.PERS, (
            tile,
            nct,
        )
        for ct in range_constexpr(nct):
            fx.ptr_store(
                acc[ct],
                self.red
                + (((tile * nct + ct) * WAVES + self.wave) * WAVE + self.lane) * ACC,
            )

    def load_acc(self, wave, tile=0, nct=None):
        """The accumulators wave ``wave`` (traced or int) stored with ``store_acc`` for
        this lane (a list of ``nct`` column tiles), after a ``c.barrier()``. As the
        first C operand of a chain it continues that wave's chain: a K range split
        over several waves this way has the bits of one wave chaining all of it."""
        nct = self.NCT if nct is None else nct
        return [
            fx.Vector(
                fx.ptr_load(
                    self.red
                    + (((tile * nct + ct) * WAVES + wave) * WAVE + self.lane) * ACC,
                    result_type=self.v8f,
                )
            )
            for ct in range(nct)
        ]

    def red_rows(self, w0, nw, r, t, tile=0, nct=None, step=1):
        """D[M = r][N = batch row t] of accumulator ``tile`` summed over the ``nw``
        waves w0, w0 + step, .. in that order (``w0`` traced or int, ``nw`` / ``step``
        ints): weight row r (0..15) of the tile times activation row t. The WMMA C
        layout: VGPR r % 8 of lane 16 (r // 8) + t % 16."""
        nct = self.NCT if nct is None else nct
        base = (
            tile * nct * LY.RED_SLOT
            + (t // 16) * LY.RED_SLOT
            + (16 * (r // 8) + t % 16) * ACC
            + r % 8
        )
        tot = fx.ptr_load(self.red + (base + w0 * (WAVE * ACC)))
        for j in range_constexpr(1, nw):
            tot = tot + fx.ptr_load(self.red + (base + (w0 + j * step) * (WAVE * ACC)))
        return tot

    # ------------------------------------------------------------ launch tables
    @flyc.jit
    def load_tables(self):
        """The launch prologue: per-request tables into the LDS tail (every CTA).
        POS3 [3][S] rope positions; RQ_REQ / RQ_MS / RQ_P0 [R] request pool index,
        mamba slot, first sequence position; SC_PFX [R + 1] / SL_PFX [S + 1] prefix
        sums of the index-score tiles / select tasks; EMB_TOK [S] token ids (prelude
        and MTP launches). Reads G_POS, G_REQ, G_MAMBA_MAP, G_SEQ (``seq_p0``) and
        G_INPUT_IDS (not with ``mtp_args``) of the global row."""
        key, M, xi, tid = self.key, self.M, self.xi, self.tid
        NT, R, L = self.S, self.R, self.L
        r_pos = rsrc(self.gptr(LY.G_POS))
        if tid < 3 * NT:
            a_ = tid // NT
            t_ = tid % NT
            v = bo.buffer_load(
                r_pos, (a_ * key.pos_stride + t_) * 2, vec_width=1, dtype=T.i32
            )
            fx.ptr_store(fx.Int32(v), xi + (M.POS3 + tid))
        if tid < R:
            rq_ = fx.Int32(
                bo.buffer_load(
                    rsrc(self.gptr(LY.G_REQ)), tid * 2, vec_width=1, dtype=T.i32
                )
            )
            fx.ptr_store(rq_, xi + (M.RQ_REQ + tid))
            ms = bo.buffer_load(
                rsrc(self.gptr(LY.G_MAMBA_MAP)),
                rq_ * (2 if key.map_i64 else 1),
                vec_width=1,
                dtype=T.i32,
            )
            fx.ptr_store(fx.Int32(ms), xi + (M.RQ_MS + tid))
            # the request's first sequence position: with seq_p0 its seq_lens entry
            # (the rows' positions are then RoPE coordinates only), else its first
            # row's position
            if const_expr(key.seq_p0):
                p0 = bo.buffer_load(
                    rsrc(self.gptr(LY.G_SEQ)), tid * 2, vec_width=1, dtype=T.i32
                )
            else:
                p0 = bo.buffer_load(r_pos, tid * L * 2, vec_width=1, dtype=T.i32)
            fx.ptr_store(fx.Int32(p0), xi + (M.RQ_P0 + tid))
        if const_expr(key.prelude or key.first_src == "mtp"):
            if tid < NT:
                ids = self.ids_addr if key.mtp_args else self.gptr(LY.G_INPUT_IDS)
                tok = bo.buffer_load(rsrc(ids), tid * 2, vec_width=1, dtype=T.i32)
                fx.ptr_store(fx.Int32(tok), xi + (M.EMB_TOK + tid))
        self.barrier()
        if tid == 0:
            acc_ = fx.Int32(0)
            for r_ in range_constexpr(R):
                fx.ptr_store(acc_, xi + (M.SC_PFX + r_))
                acc_ = acc_ + ((fx.ptr_load(xi + (M.RQ_P0 + r_)) + L) // 4 + 15) // 16
            fx.ptr_store(acc_, xi + (M.SC_PFX + R))
            acc_ = fx.Int32(0)
            for t_ in range_constexpr(NT):
                fx.ptr_store(acc_, xi + (M.SL_PFX + t_))
                nb_ = (fx.ptr_load(xi + (M.RQ_P0 + t_ // L)) + t_ % L + 1) // 4
                acc_ = acc_ + fx.max(
                    (nb_ + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, fx.Int32(1)
                )
            fx.ptr_store(acc_, xi + (M.SL_PFX + NT))
        self.barrier()

    # ------------------------------------------------------------ stamps
    @flyc.jit
    def stamp(self, point: int):
        """Timeline mark ``point`` (< ``layout.TL_POINTS``): thread 0 of the CTA stores
        the 100 MHz clock into row ``bid`` of the G_TIMELINE buffer. Compiled only in
        a stamping build (the harness's ``stamps=True``); otherwise nothing."""
        if const_expr(self.timeline is not None):
            assert 0 <= point < LY.TL_POINTS
            if self.tid == 0:
                at = self.timeline + fx.Int64(self.bid * (LY.TL_POINTS * 8) + point * 8)
                ptr = fx.inttoptr(
                    fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at
                )
                fx.generic_store(ptr, clock())


def make_ctx(key: MonoBuild, h_in, h_out, ptab, scratch, epoch, launch_id) -> Ctx:
    """The context of a launch; call it inside the kernel, under ``guard.scope``."""
    assert guard.current() is not None, (
        "build the context under guard.scope(Guard(epoch))"
    )
    return Ctx(key, h_in, h_out, ptab, scratch, epoch, launch_id)


# ====================================================================== matrix units
# A unit is one WMMA's weight operand in registers plus where its activation operand
# is: the weight tile is the A operand (16 weight rows = M), the S activation rows
# are the N columns (B operand, from LDS), so D[M][N] = out[row 16 ct + N][channel
# 16 tile + M] and one weight fetch feeds every row.


class Unit(Opaque):
    """One WMMA's weight operand, in flight or in registers (``unit_bf16`` /
    ``unit_f8`` / ``unit_a8w4`` build it, ``mma_units`` multiplies it).

    ``fmt``: "bf16" (16 rows x 32 K), "f8" (16 x 128 K), "a8w4" (tiles x 16 rows x
    128 K); ``w``: the weight operand(s) of this lane (VGPRs); ``coef``: None, or a
    per-lane f32 / ``ct -> f32`` the unit's own product is scaled by; ``b``: ``ct -> LDS
    word`` of this lane's activation operand (``bcol`` / ``bcol8``); ``slot``: the
    accumulator the unit adds to; ``sb`` (a8w4): LDS word of this lane's activation
    scale dword of the K chunk; ``tiles`` (a8w4): the 16-row tiles it holds."""

    __slots__ = ("fmt", "w", "coef", "b", "slot", "sb", "tiles")

    def __init__(self, fmt, w, coef, b, slot, sb=None, tiles=()):
        self.fmt, self.w, self.coef, self.b = fmt, w, coef, b
        self.slot, self.sb, self.tiles = slot, sb, tiles


def _ldw(r, word, n, cm):
    v = bo.buffer_load(r, word, vec_width=n, dtype=T.i32, cache_modifier=cm)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _cat(parts):
    """Concatenate vectors (in order) into one i32 vector."""
    return fx.Vector.from_elements(
        [p[e] for p in parts for e in range(len(p))], fx.Int32
    )


def bcol(c, act_off, stride, k=0):
    """``ct -> LDS word`` of this lane's bf16 B operand (16 bf16 = 32 contiguous bytes:
    K ``k + 16 h`` .. of row ``c.tcol(ct)``) in bf16 rows [S][..] at word ``act_off``,
    row stride ``stride`` words (``layout.act_stride``). ``k``: the first K of the
    32-K step (a multiple of 32; traced or int)."""
    return lambda ct: act_off + c.tcol(ct) * stride + k // 2 + c.h * 8


def bcol8(c, act_off, stride, k=0):
    """``ct -> LDS word`` of this lane's FP8 B operand (VGPR quad q = 16 bytes at K
    ``k + 32 q + 16 h``) in FP8 rows [S][..] at word ``act_off``, row stride
    ``stride`` words (``layout.act_stride8``). ``k``: the first K of the 128-K chunk."""
    return lambda ct: act_off + c.tcol(ct) * stride + k // 4 + c.h * 4


def tile_base(c, fmt, rg, K, k0=0, t=0):
    """This lane's word offset of row tile ``rg`` (a8w4: tile ``t`` of super-row
    ``rg``) in a weight of row length ``K``, at K chunk / step ``k0``, as one opaque
    VGPR: the units of the tile add constants to it, which LLVM then folds into the
    load instructions' offset fields (one address register a tile instead of one a
    load). ``rg`` / ``k0``: ints or wave-uniform traced values. A unit builder takes
    it as ``base=``."""
    if fmt == "bf16":
        w = (rg * 16 + c.m) * (K // 2) + c.h * 8 + k0 * 16
    elif fmt == "f8":
        w = rg * (4 * K) + c.h * 64 + c.m * 4 + k0 * 512
    elif fmt == "a8w4":
        w = (2 * rg + t) * (2 * K) + c.m * 4 + c.h * 64 + k0 * 256
    else:
        assert fmt == "a8w4s", fmt  # the n32k4 scale dword of super-row rg
        w = rg * (K // 4) + c.lane + k0 * 32
    # opaque, and known to be below 2^29 words: LLVM folds "base + constant" into a
    # gfx1250 buffer instruction's offset field only for an add it can prove does not
    # wrap (a weight is below 2 GiB)
    return fresh(w) & 0x1FFFFFFF


def unit_bf16(c, r_w, rg, ks, K, b, coef=None, slot=0, cm=0, base=None):
    """16 rows x 32 K of a row-major bf16 weight [N, K], read in place: row tile
    ``rg`` (rows 16 rg ..), K step ``ks`` (K 32 ks ..). Lane (m, h) loads the 32
    contiguous bytes of row 16 rg + m at K 32 ks + 16 h (two ``b128`` loads, 8 VGPRs).
    ``r_w``: buffer descriptor of the weight; ``rg``: int or wave-uniform traced;
    ``ks``: a Python int (best) or traced; ``b``: ``bcol(...)`` of the same K; ``cm``:
    cache policy (``CM_NT`` for a weight read once a step); ``base``:
    ``tile_base(c, "bf16", rg, K, k0)`` shared by the tile's units (``ks`` then counts
    from ``k0``; ``rg`` is ignored)."""
    if base is None:
        base = tile_base(c, "bf16", rg, K, 0 if isinstance(ks, int) else ks)
        ks = ks if isinstance(ks, int) else 0
    word = base + ks * 16
    return Unit(
        "bf16", (_ldw(r_w, word, 4, cm), _ldw(r_w, word + 4, 4, cm)), coef, b, slot
    )


def unit_f8(c, r_w, rg, kc, K, b, coef=None, slot=0, cm=CM_NT, base=None):
    """16 rows x 128 K of an FP8 weight [N, K] in SGLang's aiter (16, 16) shuffle
    (``shuffle_weight(w, (16, 16))``: byte b of row 16 T + m, K 16 J + b at
    T * 16 K + J * 256 + m * 16 + b), read in place: row tile ``rg``, K chunk ``kc``.
    Lane (m, h) loads VGPR quad q = 16 B at rg * 16 K + kc * 2048 + (2 q + h) * 256 +
    m * 16 (four ``b128`` loads 512 B apart, 16 VGPRs): the F8F6F4 operand layout
    (ISA p.105), whose 16-K truncation groups are aiter's. ``b``: ``bcol8(...)`` of
    the same chunk; ``kc`` / ``base`` (``tile_base(c, "f8", rg, K, k0)``) as
    ``unit_bf16``."""
    if base is None:
        base = tile_base(c, "f8", rg, K, 0 if isinstance(kc, int) else kc)
        kc = kc if isinstance(kc, int) else 0
    word = base + kc * 512
    return Unit(
        "f8", tuple(_ldw(r_w, word + q * 128, 4, cm) for q in range(4)), coef, b, slot
    )


def unit_a8w4(
    c, r_w, r_s, sr, kc, K, b, sb, coef=None, slot=0, tiles=(0, 1), cm=CM_NT, base=None
):
    """A super-row (32 rows = two 16-row tiles) x 128 K of an MXFP4 expert matrix in
    SGLang's gfx1250 A8W4 layout, read in place: ``r_w`` the expert's packed FP4
    matrix ([N, K / 2] bytes, 16 x 16 byte-tile shuffle; w13 rows GUGU), ``r_s`` its
    n32k4 E8M0 scales ([N / 32, K] bytes), super-row ``sr``, K chunk ``kc``.

    Lane (m, h), tile t: V0-3 <- 16 B at (2 sr + t) * 8 K + (4 kc + h) * 256 + m * 16,
    V4-7 <- the same at block 4 kc + 2 + h (two ``b128`` a tile, 8 VGPRs); one scale
    dword at sr * K + kc * 128 + lane * 4 serves both tiles (SCL_OPSEL = t).
    ``tiles``: which of the two tiles to load; tile t adds to accumulator
    ``slot + t``. ``b``: ``bcol8(...)`` of the MXFP8 activation codes; ``sb``: LDS
    word of this lane's activation scale dword of the chunk (lane l = row l's E8M0
    bytes of blocks 4 kc .. 4 kc + 3; SCL_OPSEL = column tile; ``stage_mx8``).
    ``base``: ``{t: tile_base(c, "a8w4", sr, K, k0, t), "s": tile_base(c, "a8w4s",
    sr, K, k0)}`` shared by the super-row's units.
    Outputs: tile t row r = matrix row 32 sr + 16 t + r (w13: even rows gate, odd
    rows up of channel 16 sr + 8 t + r // 2)."""
    if base is None:
        k0 = 0 if isinstance(kc, int) else kc
        base = {t: tile_base(c, "a8w4", sr, K, k0, t) for t in tiles}
        base["s"] = tile_base(c, "a8w4s", sr, K, k0)
        kc = kc if isinstance(kc, int) else 0
    ws = []
    for t in tiles:
        word = base[t] + kc * 256
        ws.append(_cat([_ldw(r_w, word, 4, cm), _ldw(r_w, word + 128, 4, cm)]))
    sa = _ldw(r_s, base["s"] + kc * 32, 1, cm)
    return Unit("a8w4", (tuple(ws), sa), coef, b, slot, sb, tuple(tiles))


def _wmma_bf16(a, b, acc):
    return fx.Vector(
        rocdl.wmma_f32_16x16x32_bf16_(
            T.vec(ACC, T.f32), as_ir_value(a), as_ir_value(b), as_ir_value(acc)
        )
    )


def _wmma_f8(a, b, acc):
    return fx.Vector(
        rocdl.wmma_f32_16x16x128_fp8_fp8(
            T.vec(ACC, T.f32), a, b, acc, reuseA=False, reuseB=False
        )
    )


def _wmma_a8w4(a, b, acc, sa, sb, sel_a, sel_b):
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(ACC, T.f32), a, b, acc, sa, sb,
            fmtA=4, fmtB=0, scaleAType=sel_a, scaleBType=sel_b, fmtScaleA=0, fmtScaleB=0,
        )
    )  # fmt: skip


def load_b(c, u, ct):
    """This lane's activation (B) operand of unit ``u`` for column tile ``ct``, from
    LDS: 16 bf16 (two ``ds_load_b128``) or 64 FP8 (four). An LDS load takes a
    while to return: issue the B operands a few units ahead of their WMMA."""
    w0 = u.b(ct)
    if u.fmt == "bf16":
        return _cat(
            [
                fx.Vector(fx.ptr_load(c.xi + (w0 + 4 * j), result_type=c.v4i))
                for j in range(2)
            ]
        ).bitcast(fx.BFloat16)
    return _cat(
        [
            fx.Vector(fx.ptr_load(c.xi + (w0 + 8 * q), result_type=c.v4i))
            for q in range(4)
        ]
    )


def mul_b(c, u, b, acc, ct=0):
    """One WMMA of a "bf16" / "f8" unit with a B operand from ``load_b``:
    ``acc + weight x b`` (chained through C)."""
    if u.fmt == "bf16":
        return _wmma_bf16(_cat(u.w).bitcast(fx.BFloat16), b, acc)
    assert u.fmt == "f8", u.fmt
    return _wmma_f8(_cat(u.w), b, acc)


def acc_axpy(c, acc, part, coef, nct=None):
    """``acc + part * coef`` for lists of accumulators indexed [slot * nct + ct] (8 f32
    a lane each), in fp32. ``coef``: a per-lane f32 (a lane is a column N = a batch
    row, so this is a per-row weight) or ``ct -> f32``. Chain a group of units into a
    fresh accumulator with ``mma_units`` and fold it into a total with this (e.g. one
    expert's K chunks, then its route weight)."""
    nct = c.NCT if nct is None else nct
    out = []
    for ix in range(len(acc)):
        cf = coef(ix % nct) if callable(coef) else coef
        out.append(
            fx.Vector.from_elements(
                [acc[ix][e] + part[ix][e] * cf for e in range(ACC)], fx.Float32
            )
        )
    return out


def mma_units(c, acc, units, nct=None):
    """Multiply every unit by the activation rows: ``acc`` is a list of accumulators
    (8 f32 a lane each) indexed [slot * nct + ct]; returns the new list.

    For each unit and column tile ct the B operand is read from LDS (``unit.b(ct)``)
    and one WMMA adds to accumulator ``unit.slot`` (a8w4: ``slot + t`` for tile t),
    chained through the instruction's C operand, in the order of ``units``. A unit
    with a ``coef`` (a per-lane f32, i.e. per column N = per batch row, or ``ct ->
    f32``) is multiplied from zero and added as ``acc + product * coef`` instead
    (gfx950's form; to scale a chain of units once, chain them into a fresh
    accumulator and use ``acc_axpy``). Control flow around this must be wave-uniform
    (WMMA needs every lane); columns >= S hold row S - 1: mask results."""
    nct = c.NCT if nct is None else nct
    acc = list(acc)

    def add(ix, coef, ct, mul):
        if coef is None:
            acc[ix] = mul(acc[ix])
            return
        part = mul(fx.Vector.filled(ACC, 0.0, fx.Float32))
        cf = coef(ct) if callable(coef) else coef
        acc[ix] = fx.Vector.from_elements(
            [acc[ix][e] + part[e] * cf for e in range(ACC)], fx.Float32
        )

    for u in units:
        for ct in range_constexpr(nct):
            w0 = u.b(ct)
            if const_expr(u.fmt == "bf16"):
                a = _cat(u.w).bitcast(fx.BFloat16)
                b = _cat(
                    [
                        fx.Vector(fx.ptr_load(c.xi + (w0 + 4 * j), result_type=c.v4i))
                        for j in range(2)
                    ]
                ).bitcast(fx.BFloat16)
                add(
                    u.slot * nct + ct,
                    u.coef,
                    ct,
                    lambda x, a=a, b=b: _wmma_bf16(a, b, x),
                )
                continue
            b = _cat(
                [
                    fx.Vector(fx.ptr_load(c.xi + (w0 + 8 * q), result_type=c.v4i))
                    for q in range(4)
                ]
            )
            if const_expr(u.fmt == "f8"):
                a = _cat(u.w)
                add(
                    u.slot * nct + ct, u.coef, ct, lambda x, a=a, b=b: _wmma_f8(a, b, x)
                )
                continue
            ws, sa = u.w
            sb = fx.ptr_load(c.xi + u.sb)
            for j in range_constexpr(len(u.tiles)):
                t = u.tiles[j]
                add(
                    (u.slot + t) * nct + ct,
                    u.coef,
                    ct,
                    lambda x, a=ws[j], b=b, t=t, ct=ct: _wmma_a8w4(
                        a, b, x, sa, sb, t, ct
                    ),
                )
    return acc


def gemm_tile(c, units, tile=0, nct=None):
    """``mma_units`` from zero of one accumulator, stored to exchange slot ``tile``."""
    nct = c.NCT if nct is None else nct
    c.store_acc(mma_units(c, c.zero_acc(nct), units, nct), tile, nct)


# ====================================================================== quantization
INV_448_BITS = 0x3B124925  # fp32(1 / 448) as aiter rounds it (MXFP8 activation scales)


def clamp448(v):
    """Clamp an f32 to +-448, E4M3's largest value: FlyDSL leaves MODE.FP16_OVFL at 0,
    so ``v_cvt_pk_fp8_f32`` turns anything above 464 into NaN instead of saturating."""
    v = (v > 448.0).select(fx.Float32(448.0), v)
    return (v < -448.0).select(fx.Float32(-448.0), v)


def fp8_pack4(a, b, cc, d):
    """Four f32 in [-448, 448] -> one dword of four E4M3 bytes (a in bits 7:0), RNE."""
    lo = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False))
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, cc, d, lo, True))


def fp8_bf16x8(lo, hi):
    """The eight E4M3 codes of two dwords (bytes in element order) as bf16 [8], exact: one
    ``v_cvt_scale_pk8_bf16_fp8`` with the scale 2^0 (E8M0 127 in every byte it may select)."""
    codes = fx.Vector.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32)
    one = as_ir_value(fx.Int32(0x7F7F7F7F))
    return fx.Vector(
        rocdl.cvt_scale_pk8_bf16_fp8(T.vec(8, T.bf16), as_ir_value(codes), one, 0)
    )


def bf16_mag(w):
    """max |bf16| of a pair word as its 15-bit magnitude (integer order = |x| order)."""
    return fx.max(w & 0x7FFF, (w >> 16) & 0x7FFF)


def mag_f32(mag):
    """The f32 of a 15-bit bf16 magnitude (``bf16_mag``)."""
    return (mag << 16).bitcast(fx.Float32)


def fp8_scale(amax):
    """(scale, inv) of SGLang's per-token dynamic FP8 quantization
    (``per_token_group_quant_fp8``, aiter's rule): scale = max(amax, 1e-10) / 448,
    inv = 1 / scale (IEEE fp32 divisions); codes = RNE(clamp(x * inv, +-448))."""
    amax = (amax > 1e-10).select(amax, fx.Float32(1e-10))
    scale = amax / 448.0
    return scale, fx.Float32(1.0) / scale


def fp8_quant4(vals, inv, clamp=True):
    """Four f32 -> one FP8 dword with the row's ``inv`` (``fp8_scale``): RNE of
    clamp(v * inv, +-448). ``clamp=False`` where every |v| is at most the amax the
    scale was made from: then |v * inv| <= 448 (1 + 2^-22), which converts to the same
    code as 448 (the convert turns NaN only above 464), and the clamp's 16
    instructions a dword are saved."""
    return fp8_pack4(*[(clamp448(v * inv) if clamp else v * inv) for v in vals])


def mx8_scale(amax):
    """(E8M0 code, 2^(127 - code) as fp32) of an MXFP8 block whose max |x| is
    ``amax``: aiter's MoE rule (``emit_mx_e8m0_scale(RoundUp, FP8_E4M3)``): the
    biased exponent of fp32(amax * fp32(1 / 448)), plus one when a mantissa bit is
    set, clamped to [0, 254]. Codes = RNE(x * 2^(127 - code)) never exceed 448."""
    wb = (fx.Float32(amax) * fx.Int32(INV_448_BITS).bitcast(fx.Float32)).bitcast(
        fx.Int32
    )
    e = ((wb >> 23) & 0xFF) + ((wb & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
    e = fx.min(fx.max(e, fx.Int32(0)), fx.Int32(254))
    return e, ((fx.Int32(254) - e) << 23).bitcast(fx.Float32)


def mx8_quant_block(words):
    """MXFP8 quantization of one 32-element block given as its 16 bf16 pair words
    (element order): (E8M0 code, [8 FP8 dwords])."""
    assert len(words) == 16
    mx = bf16_mag(words[0])
    for w in words[1:]:
        mx = fx.max(mx, bf16_mag(w))
    e, f = mx8_scale(mag_f32(mx))
    codes = []
    for d in range(8):
        a, b = bf2_f32(words[2 * d])
        cc, dd = bf2_f32(words[2 * d + 1])
        codes.append(fp8_pack4(a * f, b * f, cc * f, dd * f))
    return e, codes


# ====================================================================== activation staging
def _fetch2(c, src, idxs, oks=None, batch=POLL_MAX):
    """Two consecutive bf16 pair words at each pair index in ``idxs`` of ``src`` =
    ("mb", addr) (a mailbox: polled) or ("global", addr) (a plain bf16 buffer: word i
    is pair i). -> [[w0, w1]]."""
    kind, addr = src[0], src[1]
    if kind == "mb":
        specs = [
            (addr, i, 2) if oks is None else (addr, i, 2, oks[k])
            for k, i in enumerate(idxs)
        ]
        return c.poll(specs, batch)
    assert kind == "global", kind
    r = rsrc(addr)
    out = []
    for i in idxs:
        w = fx.Vector(bo.buffer_load(r, i, vec_width=2, dtype=T.i32))
        out.append([w[0], w[1]])
    return out


def _mb_src(src):
    """``src`` of a staging function: an address means the mailbox at it."""
    return src if isinstance(src, tuple) else ("mb", src)


@flyc.jit
def stage_bf16(
    c, src, n_elems, act_off, stride, batch=POLL_MAX, row_elems=None, elem0=0
):
    """LDS bf16 rows [S][n_elems] at word ``act_off`` (row stride ``stride`` words) :=
    elements [elem0, elem0 + n_elems) of the bf16 rows [S][row_elems] of ``src`` (a
    mailbox address, or ("mb", addr) / ("global", addr)). Every thread takes 4
    elements (two pairs, 16 B) a round; poll rounds of ``batch`` (4 VGPRs each stay
    live next to any weights in flight), each stored before the next is issued. Ends
    with the LDS barrier."""
    src = _mb_src(src)
    row_elems = n_elems if row_elems is None else row_elems
    nq = n_elems // 4  # 16-byte items per row
    tot = c.S * nq
    ni = (tot + THREADS - 1) // THREADS
    for i0 in range_constexpr(0, ni, batch):
        ii = list(range(i0, min(i0 + batch, ni)))
        qs = [fx.min(c.tid + i * THREADS, tot - 1) for i in ii]
        oks = [c.tid + i * THREADS < tot for i in ii]
        vals = _fetch2(
            c,
            src,
            [(q // nq) * (row_elems // 2) + elem0 // 2 + (q % nq) * 2 for q in qs],
            oks,
            batch,
        )
        if const_expr(i0 == 0):
            c.stamp(TL_STAGE_POLLED)
        for k in range_constexpr(len(ii)):
            if oks[k]:
                w = act_off + (qs[k] // nq) * stride + (qs[k] % nq) * 2
                fx.ptr_store(vals[k][0], c.xi + w)
                fx.ptr_store(vals[k][1], c.xi + (w + 1))
    c.barrier()


def stage_bf16_mb(
    c, addr, n_elems, act_off, stride, batch=POLL_MAX, row_elems=None, elem0=0
):
    """``stage_bf16`` from the mailbox at ``addr``."""
    stage_bf16(c, ("mb", addr), n_elems, act_off, stride, batch, row_elems, elem0)


def stage_bf16_global(c, addr, n_elems, act_off, stride, row_elems=None, elem0=0):
    """``stage_bf16`` from the plain global bf16 buffer [S][row_elems] at ``addr``."""
    stage_bf16(
        c, ("global", addr), n_elems, act_off, stride, POLL_MAX, row_elems, elem0
    )


def stage_f8(
    c,
    src,
    n_elems,
    act_off,
    stride,
    row_elems=None,
    elem0=0,
    amax_known=False,
    xform=None,
    batch=POLL_MAX,
):
    """LDS FP8 rows [S][n_elems] at word ``act_off`` (row stride ``stride`` words, 4
    codes a word) := SGLang's per-token dynamic FP8 quantization of elements [elem0,
    elem0 + n_elems) of the bf16 rows [S][row_elems] of ``src`` (as ``stage_bf16``),
    bit-identical to ``per_token_group_quant_fp8(x, group_size=n_elems)``; the rows'
    scales go to the LDS tail: ASC[t] = max(amax, 1e-10) / 448, AINV[t] = 1 / ASC[t].

    ``xform(row, element, f32) -> f32``: applied before the quantization (then the
    amax is the transformed values'). ``amax_known``: ASC / AINV already hold the
    rows' scales (e.g. from the producers' amax partials): one pass, no reduction.
    Otherwise: pass 1 reduces the row amax (per thread over its items, a wave or
    half-wave max, the row's partials through the LDS), pass 2 quantizes: from the
    registers when all of a thread's items fit one poll round (``batch``), else from
    a re-poll (the data has landed). For S = 4, 8, 16, 32 a row has its own 512 / S
    threads (one amax reduction a wave and one scale load a thread); other S take
    the general thread mapping. Ends with the LDS barrier."""
    nq = n_elems // 4
    tpr = THREADS // c.S
    if THREADS % c.S == 0 and tpr % 16 == 0 and nq % tpr == 0:
        _stage_f8_rows(
            c, src, n_elems, act_off, stride, row_elems, elem0, amax_known, xform, batch
        )
    else:
        _stage_f8_any(
            c, src, n_elems, act_off, stride, row_elems, elem0, amax_known, xform, batch
        )


@flyc.jit
def _stage_f8_rows(
    c, src, n_elems, act_off, stride, row_elems, elem0, amax_known, xform, batch
):
    """``stage_f8`` where a row owns 512 / S consecutive threads (a multiple of 16):
    thread t takes quads i * tpr + t % tpr (i < ipt) of row t // tpr."""
    src = _mb_src(src)
    M = c.M
    row_elems = n_elems if row_elems is None else row_elems
    nq = n_elems // 4
    tpr = THREADS // c.S
    ipt = nq // tpr  # items (quads) a thread
    half = tpr == 16  # two rows a wave: reduce over 16-lane halves
    bsi = fx.recast_iter(fx.Int32, c.xs + M.BSUM)

    def fetch(ps, i0):
        # ps: an opaque copy of the thread id (a pass's addresses die with the pass)
        row, slot = ps // tpr, ps % tpr
        ii = range(i0, min(i0 + batch, ipt))
        return _fetch2(
            c,
            src,
            [row * (row_elems // 2) + elem0 // 2 + (i * tpr + slot) * 2 for i in ii],
            None,
            batch,
        )

    def vals(ps, i, w):
        lo0, hi0 = bf2_f32(w[0])
        lo1, hi1 = bf2_f32(w[1])
        v = [lo0, hi0, lo1, hi1]
        if const_expr(xform is not None):
            row, slot = ps // tpr, ps % tpr
            v = [xform(row, elem0 + (i * tpr + slot) * 4 + e, v[e]) for e in range(4)]
        return v

    def amax_of(ps, i, w, m):
        """max(m, this item's max |x|) as unsigned-ordered bits."""
        if const_expr(xform is None):
            return fx.max(m, fx.max(bf16_mag(w[0]), bf16_mag(w[1])) << 16)
        v = vals(ps, i, w)
        f = fx.max(fx.max(fx.max(v[0], -v[0]), fx.max(v[1], -v[1])),
                   fx.max(fx.max(v[2], -v[2]), fx.max(v[3], -v[3])))  # fmt: skip
        return fx.max(m, f.bitcast(fx.Int32))

    def quant(ps, i, w, inv):
        row, slot = ps // tpr, ps % tpr
        code = fp8_quant4(vals(ps, i, w), inv, clamp=amax_known)
        fx.ptr_store(code, c.xi + (act_off + row * stride + i * tpr + slot))
        # one item at a time: without the barrier LLVM interleaves a whole batch's
        # conversions and spills the weights in flight to make room
        rocdl.sched_barrier(0)

    two_pass = (not amax_known) and ipt > batch
    held = []
    if const_expr(not amax_known):
        ps = fresh(c.tid0)
        m = fx.Int32(0)
        for i0 in range_constexpr(0, ipt, batch):
            got = fetch(ps, i0)
            if const_expr(i0 == 0):
                c.stamp(TL_STAGE_POLLED)
            for k in range_constexpr(len(got)):
                m = amax_of(ps, i0 + k, got[k], m)
            if const_expr(not two_pass):
                held = got
            elif const_expr(i0 + batch < ipt):
                # keep this round's maximum in this round: LLVM otherwise sinks the
                # whole chain below the last poll and every round's words stay live
                m = fresh(m)
        # the row's partials: one a wave (or a half-wave when a wave holds two rows)
        # (the bits are non-negative: signed and unsigned order agree)
        if const_expr(half):
            m = butterfly(m, (8, 4, 2, 1), fx.max)
            if c.m == 0:
                fx.ptr_store(m, bsi + (c.wave * 2 + c.h))
        else:
            m = wave_umax(m)
            if c.lane == 0:
                fx.ptr_store(m, bsi + c.wave)
        c.barrier()
        if c.tid < c.S:
            npr = 1 if half else tpr // WAVE  # partials per row
            am = fx.ptr_load(bsi + c.tid * npr)
            for k in range_constexpr(1, npr):
                am = fx.max(am, fx.ptr_load(bsi + (c.tid * npr + k)))
            scale, inv = fp8_scale(am.bitcast(fx.Float32))
            fx.ptr_store(scale, c.xs + (M.ASC + c.tid))
            fx.ptr_store(inv, c.xs + (M.AINV + c.tid))
        c.barrier()
        c.stamp(TL_STAGE_SCALED)
    if const_expr(amax_known or two_pass):
        ps = fresh(c.tid0)
        inv = fx.ptr_load(c.xs + (M.AINV + ps // tpr))
        for i0 in range_constexpr(0, ipt, batch):
            got = fetch(ps, i0)
            for k in range_constexpr(len(got)):
                quant(ps, i0 + k, got[k], inv)
    else:
        inv = fx.ptr_load(c.xs + (M.AINV + ps // tpr))
        for k in range_constexpr(ipt):
            quant(ps, k, held[k], inv)
    c.barrier()


@flyc.jit
def _stage_f8_any(
    c, src, n_elems, act_off, stride, row_elems, elem0, amax_known, xform, batch
):
    """``stage_f8`` for any S: thread t takes items t, t + 512, ..: a wave's 32 items of a
    round lie in one row, so every round has its own wave reduction of the amax."""
    src = _mb_src(src)
    M = c.M
    row_elems = n_elems if row_elems is None else row_elems
    nq = n_elems // 4
    assert nq % WAVE == 0, n_elems
    tot = c.S * nq
    ni = (tot + THREADS - 1) // THREADS
    assert ni * WAVES <= LY.BSUM_WORDS
    bsi = fx.recast_iter(fx.Int32, c.xs + M.BSUM)

    # every pass over the items takes its own opaque copy of the thread id (``ps``):
    # the item indices and addresses of one pass are not kept in registers for the next
    def item(ps, i):
        return fx.min(ps + i * THREADS, tot - 1)

    def ok(ps, i):
        return ps + i * THREADS < tot

    def fetch(ps, i0):
        ii = range(i0, min(i0 + batch, ni))
        return _fetch2(
            c,
            src,
            [
                (item(ps, i) // nq) * (row_elems // 2)
                + elem0 // 2
                + (item(ps, i) % nq) * 2
                for i in ii
            ],
            [ok(ps, i) for i in ii],
            batch,
        )

    def vals(ps, i, w):
        lo0, hi0 = bf2_f32(w[0])
        lo1, hi1 = bf2_f32(w[1])
        v = [lo0, hi0, lo1, hi1]
        if const_expr(xform is not None):
            q = item(ps, i)
            v = [xform(q // nq, elem0 + (q % nq) * 4 + e, v[e]) for e in range(4)]
        return v

    def amax_part(ps, i, w):
        """This wave's amax partial of round i -> BSUM[i][wave] (as bf16 magnitude bits
        or, with a transform, f32 bits: both order as unsigned integers)."""
        if const_expr(xform is None):
            m = fx.max(bf16_mag(w[0]), bf16_mag(w[1])) << 16
        else:
            v = vals(ps, i, w)
            f = fx.max(fx.max(fx.max(v[0], -v[0]), fx.max(v[1], -v[1])),
                       fx.max(fx.max(v[2], -v[2]), fx.max(v[3], -v[3])))  # fmt: skip
            m = f.bitcast(fx.Int32)
        m = ok(ps, i).select(m, fx.Int32(0))
        m = wave_umax(m)
        if c.lane == 0:
            fx.ptr_store(m, bsi + (i * WAVES + c.wave))

    def quant_store(ps, i, w):
        q = item(ps, i)
        inv = fx.ptr_load(c.xs + (M.AINV + q // nq))
        # the row's amax bounds every value of the row: no clamp needed (fp8_quant4)
        code = fp8_quant4(vals(ps, i, w), inv, clamp=amax_known)
        if ok(ps, i):
            fx.ptr_store(code, c.xi + (act_off + (q // nq) * stride + q % nq))

    if const_expr(amax_known):
        ps = fresh(c.tid0)
        for i0 in range_constexpr(0, ni, batch):
            got = fetch(ps, i0)
            for k in range_constexpr(len(got)):
                quant_store(ps, i0 + k, got[k])
        c.barrier()
    else:
        two_pass = ni > batch
        held = []
        ps = fresh(c.tid0)
        for i0 in range_constexpr(0, ni, batch):
            got = fetch(ps, i0)
            for k in range_constexpr(len(got)):
                amax_part(ps, i0 + k, got[k])
            if const_expr(not two_pass):
                held = got
        c.barrier()
        if c.tid < c.S:
            npr = nq // WAVE  # wave partials per row
            am = fx.ptr_load(bsi + c.tid * npr)
            for k in range_constexpr(1, npr):
                am = fx.max(am, fx.ptr_load(bsi + (c.tid * npr + k)))
            scale, inv = fp8_scale(am.bitcast(fx.Float32))
            fx.ptr_store(scale, c.xs + (M.ASC + c.tid))
            fx.ptr_store(inv, c.xs + (M.AINV + c.tid))
        c.barrier()
        if const_expr(two_pass):
            ps = fresh(c.tid0)
            for i0 in range_constexpr(0, ni, batch):
                got = fetch(ps, i0)
                for k in range_constexpr(len(got)):
                    quant_store(ps, i0 + k, got[k])
        else:
            for k in range_constexpr(ni):
                quant_store(ps, k, held[k])
        c.barrier()


def stage_f8_mb(c, addr, n_elems, act_off, stride, row_elems=None, elem0=0, amax_known=False, xform=None, batch=POLL_MAX):  # fmt: skip
    """``stage_f8`` from the mailbox at ``addr`` (gfx950's name)."""
    stage_f8(
        c,
        ("mb", addr),
        n_elems,
        act_off,
        stride,
        row_elems,
        elem0,
        amax_known,
        xform,
        batch,
    )


@flyc.jit
def stage_mx8(
    c, src, n_elems, act_off, stride, sc_off, row_elems=None, elem0=0, batch=8
):
    """MXFP8 activation quantization for the A8W4 MoE, aiter's rule (``mx8_scale``):
    LDS FP8 rows [S][n_elems] at word ``act_off`` (row stride ``stride`` words) and the
    E8M0 scales at word ``sc_off`` as [n_elems / 128 chunks][32 rows] dwords (byte j
    of dword [kc][t] = block 4 kc + j of row t: the WMMA scale operand of ``unit_a8w4``,
    lane l = row l) := elements [elem0, elem0 + n_elems) of the bf16 rows of ``src``.
    A thread quantizes one (row, 32-element block): 8 two-pair loads, one scale byte.
    ``n_elems`` is a multiple of 128 (a zero-padded K tail quantizes to zero codes and
    scale 0). Ends with the LDS barrier."""
    src = _mb_src(src)
    row_elems = n_elems if row_elems is None else row_elems
    assert n_elems % 128 == 0
    nb = n_elems // 32  # blocks per row
    tot = c.S * nb
    sc8 = fx.recast_iter(fx.Uint8, c.xs + sc_off)
    for i in range_constexpr((tot + THREADS - 1) // THREADS):
        it = fx.min(c.tid + i * THREADS, tot - 1)
        ok = c.tid + i * THREADS < tot
        t = it // nb
        blk = it % nb
        base = t * (row_elems // 2) + elem0 // 2 + blk * 16
        got = _fetch2(c, src, [base + 2 * j for j in range(8)], [ok] * 8, batch)
        e, codes = mx8_quant_block([w for g in got for w in g])
        if ok:
            for d in range_constexpr(8):
                fx.ptr_store(codes[d], c.xi + (act_off + t * stride + blk * 8 + d))
            fx.ptr_store(fx.Uint8(e), sc8 + (((blk // 4) * 32 + t) * 4 + blk % 4))
    c.barrier()


# ====================================================================== GEMM drivers
class Emit(Opaque):
    """What a GEMM driver hands its ``emit`` callback, once per round of tiles, on
    every thread: the round's tiles share the CTA's 512 threads (``tpt`` threads a
    tile, a multiple of 8) and each thread owns one pair of weight rows of its tile.

    ``i`` the thread's tile slot, ``rg`` its row tile (``rg_of(i)``), ``live``
    whether the thread has a tile (all per thread), ``q`` the thread's index among
    its tile's threads (0 .. tpt - 1), ``p`` = q % 8 its row pair, ``tpt`` (int).
    ``val(t)`` -> (v0, v1): the outputs of weight rows 16 rg + 2 p and + 2 p + 1 for
    batch row t (f32). W8A8: the sum over the ``ks`` K parts, in K order, of
    ``(partial * w_scale) * x_scale``: what aiter's GEMM with split_k = ks computes
    before its one bf16 rounding. bf16: the sum of the K parts' accumulators.
    ``raw(r, t)``: that plain accumulator sum for weight row r (0..15) of the tile."""

    def __init__(self, i, rg, live, q, tpt, val, raw):
        self.i, self.rg, self.live, self.q, self.tpt = i, rg, live, q, tpt
        self.p = q % 8
        self.val, self.raw = val, raw


def emit_bf_rows(c, mbx, row_words, valid=None):
    """``emit`` of a GEMM driver: rows [16 rg, 16 rg + 16) of every batch row -> bf16
    pairs of the mailbox [S][row_words] at ``mbx`` (pair t * row_words + 8 rg + p).
    ``valid(e)``: an extra per-thread condition."""

    @flyc.jit
    def emit(e):
        for p0 in range_constexpr(0, 8 * c.S, e.tpt):
            q = e.q + p0
            ok = (q < 8 * c.S) & e.live
            if const_expr(valid is not None):
                ok = ok & valid(e)
            if ok:
                t = q // 8
                v0, v1 = e.val(t)
                c.put_bf(mbx, t * row_words + e.rg * 8 + e.p, v0, v1)

    return emit


def emit_f32_rows(c, mbx, row_words, valid=None):
    """``emit`` of a GEMM driver: rows [16 rg, 16 rg + 16) of every batch row -> f32
    pairs of the mailbox [S][row_words] at ``mbx`` (pair t * row_words + 16 rg + r)."""

    @flyc.jit
    def emit(e):
        for p0 in range_constexpr(0, 8 * c.S, e.tpt):
            q = e.q + p0
            ok = (q < 8 * c.S) & e.live
            if const_expr(valid is not None):
                ok = ok & valid(e)
            if ok:
                t = q // 8
                v0, v1 = e.val(t)
                i = t * row_words + e.rg * 16 + e.p * 2
                c.put(mbx, i, v0)
                c.put(mbx, i + 1, v1)

    return emit


def pin(accs):
    """Pin accumulators (8 f32 vectors) or f32 values in the instruction order: the
    WMMAs that produce them stay before the memory operations traced after this
    call, and those stay after it (an empty side-effecting asm that uses the values
    and clobbers memory). A rolling weight window uses it: without it LLVM hoists
    the later loads above the earlier WMMAs and the wave runs out of registers."""
    flat = []
    for a in accs:
        if isinstance(a, fx.Float32):
            flat.append(a)
        else:
            flat += [a[e] for e in range(ACC)]
    for i in range(0, len(flat), 8):
        part = flat[i : i + 8]
        llvm.inline_asm(
            None,
            [as_ir_value(fx.Float32(v)) for v in part],
            "",
            ",".join(["v"] * len(part)) + ",~{memory}",
            has_side_effects=True,
        )


def _segments(segs):
    """[(addr, scale_addr | None, n_tiles)] of a driver's weight argument."""
    segs = list(segs)
    assert 1 <= len(segs) <= 2, "one weight, or two stacked by row tile"
    return segs


@flyc.jit
def _gemm_phase(c, active, dead, prev, head, make, cpw, depth, nct, bdepth):
    """One relay phase of a round. A wave that is ``active`` (wave-uniform) chains its
    ``cpw`` units in K order, from zero or (``prev``: a wave) from the accumulators
    that wave left in the exchange slot, and stores its own there. The weights run
    through a rolling window of ``depth`` units in flight (``head``: the first ones,
    issued already; ``make(j)`` issues unit j); the B operands of the next ``bdepth``
    units are read from LDS ahead of their WMMA. A wave of an empty tile slot
    (``dead``; None in the later phases) stores zeros."""
    if active:
        acc = c.zero_acc(nct) if prev is None else c.load_acc(prev, 0, nct)
        window = dict(enumerate(head))
        bw = {
            j: [load_b(c, window[j], ct) for ct in range(nct)]
            for j in range(min(bdepth, cpw))
        }
        for j in range_constexpr(cpw):
            u = window.pop(j)
            b = bw.pop(j)
            acc = [mul_b(c, u, b[ct], acc[ct], ct) for ct in range(nct)]
            if const_expr(j + 1 < cpw):
                # this WMMA stays before the loads issued next (weights and B operands):
                # a rolling window instead of every load hoisted to the top
                pin(acc)
            if const_expr(j + depth < cpw):
                window[j + depth] = make(j + depth)
            if const_expr(j + bdepth < cpw):
                bw[j + bdepth] = [
                    load_b(c, window[j + bdepth], ct) for ct in range(nct)
                ]
        c.store_acc(acc, 0, nct)
    if const_expr(dead is not None):
        if dead:
            c.store_acc(c.zero_acc(nct), 0, nct)


@flyc.jit
def _gemm_round(c, run, phases, head, make, cpw, depth, nct, bdepth, emit, e, last):
    """One round of tiles of a CTA: the waves' chains (``phases``: [(active, dead,
    prev)], a barrier after each), the emit. ``run`` (CTA-uniform): the CTA has a
    tile in this round."""
    if run:
        for ph in range_constexpr(len(phases)):
            active, dead, prev = phases[ph]
            _gemm_phase(c, active, dead, prev, head, make, cpw, depth, nct, bdepth)
            c.barrier()
        c.stamp(TL_GEMM_MMA)
        emit(e)
        if const_expr(not last):
            c.barrier()  # the exchange slot is free for the next round
    if const_expr(last and c.timeline is not None):
        c.barrier()
        c.stamp(TL_GEMM_EMIT)


def _gemm(c, fmt, stage, segs, nti, rg_of, emit, K, ks, act, cm, depth, wk, sk=None):
    segs = _segments(segs)
    sk = ks if sk is None else sk
    assert ks % sk == 0, (ks, sk)
    m = ks // sk  # relay length: the waves that chain one of the sk K parts in turn
    row_k, k0 = (K, 0) if wk is None else wk
    nct = c.NCT
    kstep, ebytes, lpu = (32, 2, 2) if fmt == "bf16" else (128, 1, 4)
    nu = K // kstep
    assert WAVES % ks == 0 and nu % ks == 0, (K, ks)
    ng, cpw = WAVES // ks, nu // ks
    rounds = (nti + ng - 1) // ng
    tile_bytes = 16 * row_k * ebytes
    n_rg = sum(sg[2] for sg in segs)
    assert n_rg * tile_bytes < 1 << 31
    act_off, stride = act
    depth = min(32 // lpu if depth is None else depth, cpw)
    assert 1 <= depth and depth * lpu <= 48, "more than 48 b128 loads a wave in flight"
    # B operands read ahead of their WMMA (an LDS load takes a while to return):
    # 8 / 16 VGPRs a unit and column tile
    bdepth = min(depth, 3 if nct == 1 else 1)

    def seg_of(rg):
        """(weight address, scale address, tile index in it) of row tile ``rg``."""
        if len(segs) == 1:
            return segs[0][0], segs[0][1], rg
        (w0, s0, n0), (w1, s1, _) = segs
        lo = rg < n0
        sc = None if s0 is None else lo.select(s0, s1)
        return lo.select(w0, w1), sc, lo.select(rg, rg - n0)

    # ---- the epilogue's threads: a round's tiles share all 512 threads. Its row
    # scales are loaded first: a load issued after the weights would return after
    # them (loads return in issue order)
    ectx = []
    for r in range(rounds):
        ns = min(ng, nti - r * ng)
        tpt = THREADS // ns // 8 * 8
        es = c.tid // tpt
        eq = c.tid % tpt
        ei = es + r * ng
        erg = rg_of(ei)
        elive = (es < ns) & (erg < n_rg)
        wsc = None
        if fmt == "f8":
            _, sc, rl = seg_of(erg)
            idx = elive.select(rl * 16 + (eq % 8) * 2, fx.Int32(0))
            wsc = fx.Vector(global_load(sc + fx.Int64(idx) * 4, 2)).bitcast(fx.Float32)

        def raw(row, t, es=es):
            # the tile's waves are es + part * ng; of a relay the last wave of each
            # of the sk K parts holds the part's chain
            return c.red_rows(es + (m - 1) * ng, sk, row, t, 0, nct, step=m * ng)

        def val(t, es=es, eq=eq, wsc=wsc, raw=raw):
            p = eq % 8
            if fmt != "f8":
                return raw(2 * p, t), raw(2 * p + 1, t)
            xs = fx.ptr_load(c.xs + (c.M.ASC + t))
            v = [None, None]
            # aiter: scaled partials of the sk K parts, summed in K order
            for part_ in range(sk):
                for e in range(2):
                    w = es + (part_ * m + m - 1) * ng
                    a = c.red_rows(w, 1, 2 * p + e, t, 0, nct)
                    a = (a * wsc[e]) * xs
                    v[e] = a if v[e] is None else v[e] + a
            return v[0], v[1]

        ectx.append(Emit(ei, erg, elive, eq, tpt, val, raw))

    # ---- the WMMAs: wave w chains K part ``w // ng`` of the tile in group ``w % ng``
    # (a round's tiles on neighbouring waves: the waves of one relay phase are then
    # spread over the four SIMDs, which waves w, w + 4, w + 8, w + 12 share)
    part = c.wave // ng
    grp = c.wave % ng

    def tile(r):
        """(live, dead, unit maker) of this wave's tile in round r."""
        rg = rg_of(grp + r * ng)
        live = (rg < n_rg) & (grp + r * ng < nti)
        dead = (rg >= n_rg) | (grp + r * ng >= nti)
        wa, _, rl = seg_of(rg)
        # an empty descriptor where this wave has no tile: zeros, no traffic
        rw = c.rsrc_if(wa, live, n_rg * tile_bytes)
        base = tile_base(
            c, fmt, live.select(rl, fx.Int32(0)), row_k, k0 // kstep + part * cpw
        )

        def make(j):
            u = part * cpw + j
            if fmt == "bf16":
                bb = bcol(c, act_off, stride, u * 32)
                return unit_bf16(c, rw, None, j, row_k, bb, cm=cm, base=base)
            bb = bcol8(c, act_off, stride, u * 128)
            return unit_f8(c, rw, None, j, row_k, bb, cm=cm, base=base)

        # relay phase p: the waves of relay position p chain, from zero (p = 0) or
        # from the accumulators of the wave before them in the K order
        phases = [
            (
                live & (part % m == ph) if m > 1 else live,
                dead if ph == 0 else None,
                None if ph == 0 else c.wave - ng,
            )
            for ph in range(m)
        ]
        return phases, make

    phases, make = tile(0)
    head = [make(j) for j in range(depth)]
    c.stamp(TL_GEMM_ISSUED)
    stage()
    c.stamp(TL_GEMM_STAGED)
    for r in range(rounds):
        # the CTA has a tile in this round iff the round's first slot holds one
        run = True if r == 0 else (rg_of(r * ng) < n_rg)
        _gemm_round(
            c,
            run,
            phases,
            head,
            make,
            cpw,
            depth,
            nct,
            bdepth,
            emit,
            ectx[r],
            r + 1 == rounds,
        )
        if r + 1 < rounds:
            # the next round's first units: in flight while this round's outputs go out
            phases, make = tile(r + 1)
            head = [make(j) for j in range(depth)]


def act_gemm8(
    c,
    stage,
    segs,
    nti,
    rg_of,
    emit,
    K=HIDDEN,
    ks=1,
    sk=None,
    act=None,
    cm=CM_NT,
    depth=None,
    wk=None,
):
    """W8A8 GEMM of an FP8 weight [*, K] (SGLang's (16, 16)-shuffled layout, F32 row
    scales) with the S per-token-quantized activation rows.

    ``segs``: [(weight address, row-scale address, row tiles)], one entry, or two for
    two params whose row tiles are numbered one after the other. A CTA computes
    ``nti`` tile slots; slot i is row tile ``rg_of(i)`` (i and the result traced,
    increasing in i); a slot whose tile is past the last one is empty (no traffic,
    nothing emitted).

    ``ks`` (1, 2, 4, 8 or 16, dividing K / 128): the waves a tile's K is split over,
    every wave chaining its K / 128 / ks chunks in K order through the WMMA's C
    operand; 16 / ks tiles run at once (one per wave group), ``ceil(nti / (16 / ks))``
    rounds. ``sk`` (default ``ks``; divides it): aiter's split_k for the shape
    (``harness.aiter_split_k(M, N, K)``). The output is
    ``sum over the sk K parts, in K order, of ((part's accumulator) * w_scale) *
    x_scale`` in fp32, which is what ``aiter.gemm_a8w8_bpreshuffle`` computes before
    its one bf16 rounding: with ``ks == sk`` the bf16 outputs are bit-identical to
    aiter's. ``ks`` a multiple of ``sk`` splits each of aiter's K parts over
    ks / sk waves (shorter chains, more waves at work); their accumulators are added
    before the scaling, which equals aiter's chain wherever those sums are exact in
    fp32 (almost always: ``test_base_gemm.py`` counts the bf16 outputs that differ).

    Flow: the first ``depth`` chunks of the wave's tile are issued (default 8 chunks
    = 32 nontemporal ``b128`` loads; at most 12), then ``stage()`` stages the
    activation into the LDS FP8 rows ``act`` = (word offset, row stride; default
    ``(M.ACT, act_stride8(K))``) with ASC set (``stage_f8``), then the WMMAs, each
    followed by the issue of the chunk ``depth`` further on (a rolling window; a wave
    without a tile skips its chain), then the accumulators go through the exchange
    slot and ``emit(e)`` runs (``Emit``; ``emit_bf_rows``); a further round's first
    chunks are issued before the round before it emits, and a CTA without a tile in
    a round skips the round. ``wk`` = (weight row length,
    first K): the GEMM runs over K [first K, first K + K) of wider weight rows (both
    multiples of 128, the first K traced or int)."""
    act = (c.M.ACT, LY.act_stride8(K)) if act is None else act
    _gemm(c, "f8", stage, segs, nti, rg_of, emit, K, ks, act, cm, depth, wk, sk)


def act_gemm(
    c,
    stage,
    segs,
    nti,
    rg_of,
    emit,
    K=HIDDEN,
    ks=4,
    act=None,
    cm=0,
    depth=None,
    wk=None,
):
    """bf16 GEMM of a row-major bf16 weight [*, K], read in place, with the S bf16
    activation rows staged by ``stage()`` into the LDS rows ``act`` = (word offset,
    row stride; default ``(M.ACT, act_stride(K))``); fp32 accumulation (relative
    error to float64 below 1e-6; the K split changes the last bits). ``segs``:
    [(weight address, row tiles)] (one or two); the rest as ``act_gemm8`` (K / 32
    steps of 2 ``b128``; default ``depth`` 16 steps; ``cm=CM_NT`` for a weight read
    once a step; ``wk`` in multiples of 32)."""
    act = (c.M.ACT, LY.act_stride(K)) if act is None else act
    segs = [(sg[0], None, sg[-1]) for sg in segs]
    _gemm(c, "bf16", stage, segs, nti, rg_of, emit, K, ks, act, cm, depth, wk)


# ====================================================================== residual-stream sources
# src = (kind, addr, ssq_kind, ssq_addr, nparts): kind "global" (bf16 [S][HC_DIM] at
# addr), "mb" (a mailbox of bf16 pairs [S][HC_DIM]), "embed" (token embedding rows
# [vocab][HIDDEN] at addr, the 4 branches identical; the tokens in LDS EMB_TOK).
# ssq_kind / ssq_addr: the producers' sum-of-squares partials f32 [S][4][nparts]
# ("global" buffer or "mb" mailbox), from which the RMS-norm rstd of a (row, branch)
# comes without a pass over H.


def h_words(c, src, t, word_idx):
    """[Int32 bf16 pair word w of row t's H for w in word_idx] (one batched poll for
    a mailbox source)."""
    kind, addr = src[0], src[1]
    if kind == "embed":
        tok = fx.ptr_load(c.xi + (c.M.EMB_TOK + t))
        row = rsrc(addr + fx.Int64(tok) * (HIDDEN * 2))
        return [
            fx.Int32(bo.buffer_load(row, w % (HIDDEN // 2), vec_width=1, dtype=T.i32))
            for w in word_idx
        ]
    if kind == "global":
        r = rsrc(addr)
        return [
            fx.Int32(bo.buffer_load(r, t * (HC_DIM // 2) + w, vec_width=1, dtype=T.i32))
            for w in word_idx
        ]
    return [v[0] for v in c.poll([(addr, t * (HC_DIM // 2) + w, 1) for w in word_idx])]


def h_quads(c, src, tq):
    """[(t, q)] -> [4 f32: H elements 4 q .. 4 q + 3 of row t] (one batched poll for
    a mailbox source)."""
    kind, addr = src[0], src[1]
    if kind == "embed":
        ws = []
        for t, q in tq:
            tok = fx.ptr_load(c.xi + (c.M.EMB_TOK + t))
            row = rsrc(addr + fx.Int64(tok) * (HIDDEN * 2))
            ws.append(
                fx.Vector(
                    bo.buffer_load(
                        row, (q % (HIDDEN // 4)) * 2, vec_width=2, dtype=T.i32
                    )
                )
            )
    elif kind == "global":
        r = rsrc(addr)
        ws = [
            fx.Vector(
                bo.buffer_load(r, t * (HC_DIM // 2) + q * 2, vec_width=2, dtype=T.i32)
            )
            for t, q in tq
        ]
    else:
        ws = [
            fx.Vector.from_elements(v, fx.Int32)
            for v in c.poll([(addr, t * (HC_DIM // 2) + q * 2, 2) for t, q in tq])
        ]
    return [w.bitcast(fx.BFloat16).to(fx.Float32) for w in ws]


EMB_ROWS = 8  # rows ``src_rstd`` sums at once: a register a row and wave


@flyc.jit
def src_rstd(c, src, rstd_off):
    """LDS [S][4] f32 at word ``rstd_off`` := rsqrt(mean(H[t, branch b]^2) + eps) of
    the residual source (every CTA; ends with the LDS barrier).

    "global" / "mb" sources: from the producers' sum-of-squares partials [S][4]
    [nparts]: wave w takes the (row, branch) combos w, w + 16, ..; its lanes load the
    combo's partials (one a lane a round), a wave sum, one rsqrt. "embed": the sum of
    squares of the token's embedding row (the 4 branches are identical), by
    ``block_sums``."""
    S = c.S
    kind = src[0]
    if const_expr(kind == "embed"):
        nq = HIDDEN // 4
        vals = []
        for t in range_constexpr(S):
            acc = fx.Float32(0.0)
            for i in range_constexpr((nq + THREADS - 1) // THREADS):
                q = c.tid + i * THREADS
                hv = h_quads(c, src, [(t, fx.min(q, nq - 1))])[0]
                ss = hv[0] * hv[0] + hv[1] * hv[1] + hv[2] * hv[2] + hv[3] * hv[3]
                acc = acc + (q < nq).select(ss, fx.Float32(0.0))
            vals.append(acc)
        tots = []
        for t in range_constexpr(0, S, EMB_ROWS):
            tots += c.block_sums(vals[t : t + EMB_ROWS])
            if const_expr(S > EMB_ROWS):
                # summed here: LLVM sinks the sums into the branch below, and every wave
                # sum of every row stays in a register until then
                pin(tots[t:])
        if c.tid < 4 * S:
            tsel = tots[0]
            for t in range_constexpr(1, S):
                tsel = (c.tid // 4 == t).select(tots[t], tsel)
            fx.ptr_store(hw_rsq(tsel * (1.0 / HIDDEN) + EPS), c.xs + (rstd_off + c.tid))
        c.barrier()
    else:
        _, _, skind, saddr, npart = src
        nc = 4 * S
        npl = (npart + WAVE - 1) // WAVE
        combos = [c0 + c.wave for c0 in range(0, nc, WAVES)]
        idx, oks = [], []
        for ci in range_constexpr(len(combos)):
            for i in range_constexpr(npl):
                ok = (combos[ci] < nc) & (c.lane + WAVE * i < npart)
                oks.append(ok)
                idx.append(
                    fx.min(combos[ci], nc - 1) * npart
                    + fx.min(c.lane + WAVE * i, npart - 1)
                )
        if const_expr(skind == "global"):
            r_ss = rsrc(saddr)
            svals = [
                fx.Float32(bo.buffer_load(r_ss, j, vec_width=1, dtype=T.f32))
                for j in idx
            ]
        else:
            got = c.poll([(saddr, idx[k], 1, oks[k]) for k in range(len(idx))])
            svals = [g[0].bitcast(fx.Float32) for g in got]
        for ci in range_constexpr(len(combos)):
            acc = fx.Float32(0.0)
            for i in range_constexpr(npl):
                k = ci * npl + i
                acc = acc + oks[k].select(svals[k], fx.Float32(0.0))
            tot = wave_sum(acc)
            if (c.lane == 0) & (combos[ci] < nc):
                fx.ptr_store(
                    hw_rsq(tot * (1.0 / HIDDEN) + EPS), c.xs + (rstd_off + combos[ci])
                )
        c.barrier()


def hn_value(c, rstd_off, t, k, hv, wn):
    """bf16(Hn[t, k]) as f32: the Gemma RMS norm of H value ``hv`` (element k of row
    t's streams) with norm weight ``wn``: hv * rstd[t][k // 2560] * (1 + wn)."""
    r = fx.ptr_load(c.xs + (rstd_off + t * 4 + k // HIDDEN))
    return bf16_round(hv * r * (fx.Float32(1.0) + wn))


def combine_rows(c, *args, **kwargs):
    """The hyper-connection combine (dst = H + block_out * 2 sigmoid(sum injp / 4),
    published with its sum-of-squares partials): package S1 owns it
    (``stages/mix.py``); gfx950's version is ``kernel.py`` ``combine_rows``. The base
    pieces it needs are here: ``h_words`` / ``c.poll`` for H and the ``injp``
    partials, ``c.put_bf`` / ``c.put`` for the stream and its partials, ``xred`` for
    the 8-lane row-group sum, and a GEMM driver's ``Emit.val`` as ``block_val``."""
    raise NotImplementedError("combine_rows lives in stages/mix.py (package S1)")


_ = (global_ptr, xred, xshfl)
