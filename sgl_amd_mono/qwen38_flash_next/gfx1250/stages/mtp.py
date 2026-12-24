# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""The MTP draft's input fusion of the Qwen3.8-Flash-Next gfx1250 monokernel (the
first stage of a draft extend / draft decode launch).

What SGLang computes (``srt/models/qwen4_exp_mtp.py`` ``_fuse_residual_linear_shared``),
row t of the S rows (draft extend: R x 4, draft decode: R x 1), bf(x) = x rounded to
bf16::

    e[t]    = embed_tokens[token_t]                                  bf16 [2560]
    en[t]   = bf(e * (1 / sqrt(mean_2560(e^2) + eps)) * (1 + pre_fc_norm_embedding))
    hn[t]   = bf(hidden[t] * (1 / sqrt(mean_10240(hidden[t]^2) + eps)) * (1 + pre_fc_norm_hidden))
              (one RMS over the 4 streams together)
    a[t]    = bf(fc_embedding @ en[t])                               bf16 [2560]
    c[t,b]  = bf(fc_hidden @ hn[t, b])                               bf16 [2560], branch b
    H[t,b]  = bf(a[t] + c[t,b])                                      the draft layer's streams

``hidden`` is the target's residual streams after its last layer (draft extend) or the
previous draft step's streams (draft decode). Nothing is masked for pad rows.

``stage_mtp_fusion(c)``: task rg < 160 (16 output channels of every branch) on CTA
``layout.task_cta(rg, base, mode)`` ("spread": 80 CTAs a die). A task's CTA computes row
tile rg of both GEMMs, so the sum needs no hand-off:

* waves 0..7 hold tile rg of ``fc_embedding``, waves 8..15 tile rg of ``fc_hidden``
  (SGLang's row-major bf16 [2560, 2560] params in place, or tile-packed copies:
  ``MtpTune.packed``): K over 8 waves, 10 steps = 20 ``b128`` a wave;
* the 5 S activation rows (S embedding rows, then the 4 S (t, b) hidden rows) are WMMA
  columns staged in LDS, normalized by the CTA itself. A wave runs its instructions
  at its own pace whatever the other 15 do, so the work is spread evenly: a wave-round
  (32 items of 8 elements) lies inside one row, wave w takes the wave-rounds
  w + 16 j of the embedding rows (straight from the table) and of the hidden rows
  (3.125 S items a lane). Loads return in issue order, so every load of the staging
  (the norm weights: 4 items a thread, kept raw in LDS; the row items, kept in
  registers) is issued before the weights, and the weights' descriptor and address
  registers are not redefined while they fly (that would wait until the loads are
  accepted): the staging runs under the stream. Pass 1: a wave sum of squares a
  wave-round -> LDS; the 2 S rstd (lanes of wave 0); pass 2: (x * rstd) * (1 + w)
  rounded to bf16, as SGLang's kernel -> the LDS rows;
* the WMMAs (embedding waves: the S rows; hidden waves: the 4 S rows; a column
  without a row reads the next LDS rows), the accumulators through the exchange
  area, then a thread an output element (row, branch, weight row): ``bf(bf(a) +
  bf(c))``, paired with its neighbour lane's -> ``mtp_h`` bf16 [S][10240], and the
  tile's sum of squares -> ``mtp_ssq`` f32 [S][4][160].

Pointers (global row): G_EMBED_W bf16 [vocab, 2560] (under 2 GiB), G_MTP_HIN bf16
[S, 10240] (with ``mtp_args`` a launch argument),
G_MTP_PE / G_MTP_PH the two norm weights (bf16 [2560] / [10240]), G_MTP_FCE /
G_MTP_FCH fc_embedding.weight / fc_hidden.weight bf16 [2560, 2560] row-major (or
their ``ple.pack_bf16_tiles`` copies). Needs the launch prologue (LDS ``EMB_TOK``:
the rows' token ids).

The LDS holds the activation rows of ``CHUNK_ROWS`` = 8 launch rows. A wider launch takes
its rows in chunks of 8, one after another on the weights that stay in registers: the
next chunk's rows are loaded while a chunk is multiplied and published.
"""

from types import SimpleNamespace
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import ballot, xshfl

from .. import layout as LY
from ..base import (
    CM_NT,
    THREADS,
    WAVE,
    WAVES,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    fresh,
    pin,
    rsrc,
    uniform,
)
from ..config import EPS, HC, HC_DIM, HIDDEN
from .ple import _bf16x16, _wmma
from .prelude import membar

__all__ = [
    "MTP_BASE",
    "MtpTune",
    "MTP_ENTER",
    "MTP_ISSUED_POINT",
    "MTP_MMA_POINT",
    "MTP_MODE",
    "MTP_P1_POINT",
    "MTP_P2_POINT",
    "MTP_POINT",
    "MTP_RSTD_POINT",
    "MTP_STAGED_POINT",
    "mtp_rows_ok",
    "stage_mtp_fusion",
]

MTP_BASE, MTP_MODE = 0, "spread"  # 160 tasks: 80 CTAs a die
KS = WAVES // 2  # waves that split a tile's K
STEPS = HIDDEN // 32 // KS  # 10 WMMA steps a wave
ROW_ITEMS = HIDDEN // 8  # 16-byte items (8 elements) of a row: 320
ROW_WR = ROW_ITEMS // WAVE  # wave-rounds (32 items) of a row: 10
TOK_WR = HC * ROW_WR  # ... of a token's 4 hidden rows: 40
NW_ITEMS = (HIDDEN + HC_DIM) // 8  # 16-byte items of the two norm weights: 320 + 1280
NW_ROUNDS = -(-NW_ITEMS // THREADS)  # 4 loads a thread
# timeline stamps of a stamping build: the stage is entered, the rows are staged, the
# outputs' pairs are issued; every load is issued, the WMMAs are done
MTP_ENTER, MTP_STAGED_POINT, MTP_POINT, MTP_ISSUED_POINT, MTP_MMA_POINT = 3, 4, 5, 6, 7
# a profiling build (``MtpTune.marks == 2``): thread 0's pass 1 done, the rstd
# published, its pass 2 done
MTP_P1_POINT, MTP_RSTD_POINT, MTP_P2_POINT = 8, 9, 10
CHUNK_ROWS = 8  # rows staged and multiplied at once: 5 x 8 activation rows in the LDS
SPIN_LIMIT = 1 << 20  # polls of an LDS wait before the launch is failed (tens of ms)
assert HIDDEN % (32 * KS) == 0 and ROW_ITEMS % WAVE == 0 and STEPS * 2 <= 48


def _rows_alloc(S: int) -> int:
    """LDS rows of the staged activations: the 5 S rows, and the rows after them that
    the WMMA columns without a row read (never written, never used)."""
    return max(5 * S, S + 16 * LY.nct(4 * S))


def mtp_rows_ok(S: int) -> bool:
    """Whether S rows can be staged at once: the staged rows and the norm
    weights fit the LDS work area, the rows' sums the small-outputs area, the 2 S
    rstd one wave."""
    M = LY.lds_map(S)
    return (
        2 * S <= WAVE
        and M.ACT + _rows_alloc(S) * LY.act_stride(HIDDEN) + NW_ITEMS * 4 <= M.PERS
        and 5 * ROW_WR * S + 4 * -(-2 * S // 4) + 2 * WAVE + WAVES <= LY.OUTS_WORDS
        and LY.nct(4 * S) * LY.RED_SLOT <= M.W0
    )


class MtpTune(NamedTuple):
    """Build-time choices of the fusion's GEMMs. ``packed``: G_MTP_FCE / G_MTP_FCH
    point at tile-packed copies (``ple.pack_bf16_tiles``: a load instruction reads
    512 contiguous bytes) instead of SGLang's row-major params (where the two loads
    of a K step each touch the 16 rows' cache lines: about half the stream rate).
    ``cm``: the weight loads' cache policy (default: regular for row-major, where the
    second touch of a line can join the first, nontemporal for packed). ``sync``:
    how the waves meet between the passes of the staging: "barrier" (the
    GPU-verified default: ``_mtp_fusion``), or "spin" = on LDS words
    (``_mtp_fusion_spin``: a workgroup barrier does not return before the wave's
    loads in flight are accepted, under the stream most of their flight; NOT YET
    RUN ON A GPU). Measured variants: ``clamp`` (WMMA columns past the GEMM's rows
    read the last row again instead of the next LDS rows: two lanes on one LDS
    bank), ``dry`` (no weight traffic), ``marks`` (the timeline marks inside the
    stage of a stamping build: 0 none, 1 the stage's, 2 also the staging's (spin
    only): every mark waits under the stream)."""

    packed: bool = False
    cm: int = -1  # -1: by the layout
    sync: str = "barrier"
    clamp: bool = False
    dry: bool = False
    marks: int = 1


def stage_mtp_fusion(c, base=MTP_BASE, mode=MTP_MODE, rstd_out=None, tune=None):
    """H = fc_embedding(norm(embed(token))) + fc_hidden(norm(hidden)) per branch ->
    mailboxes ``mtp_h`` / ``mtp_ssq`` of layer 0 (module docstring). ``rstd_out``
    (tests): address of an f32 [256][2 S] buffer that receives every task CTA's row
    rstd (S embedding rows, then S hidden rows). ``tune``: ``MtpTune``."""
    tune = MtpTune() if tune is None else tune
    if tune.sync == "spin":
        if not mtp_rows_ok(c.S):
            raise NotImplementedError(
                f"stage_mtp_fusion: {c.S} rows at once do not fit the LDS (sync='barrier' takes chunks)"
            )
        _mtp_fusion_spin(c, base, mode, rstd_out, tune)
    else:
        _mtp_fusion(c, base, mode, rstd_out, tune)


def _f8(words):
    """Four bf16 pair words -> [8 f32] (element order)."""
    out = []
    for e in range(4):
        out += list(bf2_f32(words[e]))
    return out


def _pass1(c, w, at, dump):
    """One item a lane of a row: the wave's sum of squares -> LDS word ``at``
    (wave-uniform). Every lane stores (lane 0 to ``at``, the others to their word of
    ``dump``): a lane condition would change the EXEC mask, which waits until the
    loads in flight are accepted (``s_wait_xcnt``)."""
    x = _f8(w)
    sq = x[0] * x[0]
    for e in range_constexpr(1, 8):
        sq = fmath.fma(x[e], x[e], sq)
    tot = c.wave_sum(sq)
    fx.ptr_store(tot, c.xs + _lane0(c, at, dump))


def _pass2(c, w, rs, nw_at, dst_at):
    """One item a lane of a row, normalized as SGLang's kernel does: bf((x * rstd) *
    (1 + w)) with the norm weight item at LDS ``nw_at`` -> LDS ``dst_at``."""
    x = _f8(w)
    wn = _f8(fx.Vector(fx.ptr_load(c.xi + nw_at, result_type=c.v4i)))
    one = fx.Float32(1.0)
    y = [(x[e] * rs) * (one + wn[e]) for e in range(8)]
    fx.ptr_store(
        fx.Vector.from_elements(
            [bf16_pair(y[2 * e], y[2 * e + 1]).bitcast(fx.Int32) for e in range(4)],
            fx.Int32,
        ),
        c.xi + dst_at,
    )


def _failer():
    """What a wait that ran out calls (the launch's guard: the error word, and the
    stop of a serving build), or None outside a guard."""
    g = guard.current()
    if g is None:
        return None
    site, fail = g.next_site(), g.fail
    return lambda: fail(site)


@flyc.jit
def _lds_wait(c, at, n, tag):
    """Until the ``n`` (a power of two <= 32) LDS words at ``at`` hold ``tag`` (this
    launch's, in a register): the meeting point of waves that have loads in flight.
    Only a scalar branch (nothing that changes the EXEC mask), LDS loads, no scalar
    load (the launch's tag re-read from the kernel arguments would wait, with
    ``s_wait_xcnt``, for the loads in flight) and no global store. Bounded like a
    mailbox wait: returns whether it ran out (the caller fails the launch once its
    loads are back)."""
    idx = c.lane & (n - 1)
    polls = fx.Int32(0)
    pend = ballot(fx.ptr_load(c.xi + (at + idx)) != tag)
    while (pend != 0) & (polls < SPIN_LIMIT):
        rocdl.s_sleep(1)
        membar()  # the words are other waves': reload them
        pend = ballot(fx.ptr_load(c.xi + (at + idx)) != tag)
        polls = uniform(polls + 1)
    return uniform(fx.Int32(pend != 0))


def _lane0(c, at, dump):
    """The LDS word ``at`` for lane 0, a word of ``dump`` for the other lanes (a store
    by one lane without a lane condition)."""
    return (c.lane == 0).select(fx.Int32(at), dump + c.lane)


def _pick_u(i, vals):
    """``vals[i]`` for the wave-uniform index ``i``."""
    v = vals[0]
    for k in range(1, len(vals)):
        v = (i == k).select(vals[k], v)
    return v


def _wbase(c, rg, k0, packed):
    """This lane's dword of its first load of row tile ``rg`` at K step ``k0`` of a
    [2560, 2560] bf16 weight (row-major, or tile-packed), as one opaque register."""
    if packed:
        w = (rg * (HIDDEN // 32) + k0) * 256 + c.lane * 4
    else:
        w = (rg * 16 + c.m) * (HIDDEN // 2) + c.h * 8 + k0 * 16
    return fresh(w) & 0x1FFFFFFF


def _chunk_geom(c, t0, n):
    """The LDS map and the wave-rounds of the rows [t0, t0 + n) of the launch (free of
    traced values but the LDS map's)."""
    g = SimpleNamespace(t0=t0, n=n)
    M = c.M
    g.stride = LY.act_stride(HIDDEN)
    g.nct = LY.nct(4 * n)  # column tiles of the hidden rows (>= the embedding rows')
    g.ACT = M.ACT  # the 5 n staged rows: n embedding rows, then the 4 n (t, b) rows
    # pre_fc_norm_embedding | pre_fc_norm_hidden, raw: behind the widest chunk's rows
    g.NW = g.ACT + _rows_alloc(min(c.S, CHUNK_ROWS)) * g.stride
    g.n_ewr, g.n_hwr = ROW_WR * n, TOK_WR * n  # wave-rounds of the two kinds of rows
    g.PART, g.RSTD = (
        M.OUTS,
        M.OUTS + g.n_ewr + g.n_hwr,
    )  # the wave-rounds' sums; [2 n] rstd
    g.DUMP = g.RSTD + 4 * -(-2 * n // 4)  # [32] words for the lanes that store nothing
    g.NRE, g.NRH = -(-g.n_ewr // WAVES), -(-g.n_hwr // WAVES)  # rounds a wave
    return g


@flyc.jit
def _issue_rows(c, g, emb_addr, hin_addr, tb):
    """The loads of a chunk's rows, in flight -> (embedding items, hidden items): wave w
    takes the wave-rounds w + 16 j of either kind (``tb``: the thread's first dword)."""
    n = g.n
    ews = []
    r_emb = rsrc(emb_addr)
    for j in range_constexpr(g.NRE):
        ge = c.wave + j * WAVES
        t = fx.min(ge // ROW_WR, n - 1)
        k = ge - (ge // ROW_WR) * ROW_WR
        tok = uniform(fx.ptr_load(c.xi + (c.M.EMB_TOK + g.t0 + t)))
        # a wave-round past the rows reads the table's first bytes
        at = (ge < g.n_ewr).select(tok * (HIDDEN // 2) + k * (WAVE * 4), fx.Int32(0))
        ews.append(
            fx.Vector(bo.buffer_load(r_emb, at + c.lane * 4, vec_width=4, dtype=T.i32))
        )
    hws = []
    r_hin = rsrc(hin_addr)
    for j in range_constexpr(g.NRH):
        # one descriptor for the rounds every wave has
        r_h = (
            r_hin
            if (j + 1) * WAVES <= g.n_hwr
            else c.rsrc_if(
                hin_addr, c.wave + j * WAVES < g.n_hwr, (g.t0 + n) * HC_DIM * 2
            )
        )
        at = tb + (j * (THREADS * 4) + g.t0 * (HC_DIM // 2))
        hws.append(fx.Vector(bo.buffer_load(r_h, at, vec_width=4, dtype=T.i32)))
    return ews, hws


@flyc.jit
def _stage_rows(c, g, ews, hws, nws, rstd_out):
    """A chunk's rows normalized into the LDS rows (ends with the barrier). ``nws``: the
    norm weights' words, stored to LDS on the way ([]: they are there)."""
    S, n = c.S, g.n
    # the norm weights -> LDS (raw); pass 1: the wave-rounds' sums of squares
    ps = fresh(c.tid0)
    for i in range_constexpr(len(nws)):
        if c.wave + i * WAVES < NW_ITEMS // WAVE:
            fx.ptr_store(nws[i], c.xi + (g.NW + (ps + i * THREADS) * 4))
    for j in range_constexpr(g.NRE):
        ge = c.wave + j * WAVES
        if ge < g.n_ewr:
            _pass1(c, ews[j], g.PART + ge, g.DUMP)
    for j in range_constexpr(g.NRH):
        gh = c.wave + j * WAVES
        if gh < g.n_hwr:
            _pass1(c, hws[j], g.PART + g.n_ewr + gh, g.DUMP)
    c.barrier()
    # ---- the 2 n rstd (lanes of wave 0): an embedding row's over its 2560, a
    # token's over the 10240 of its 4 hidden rows (one RMS over the 4 streams)
    if c.wave == 0:
        e = c.lane
        hid = e >= n
        p0 = hid.select(
            g.n_ewr + fx.min(e - n, n - 1) * TOK_WR, fx.min(e, n - 1) * ROW_WR
        )
        pw = []
        for i in range_constexpr(TOK_WR // 4):
            v = fx.Vector(fx.ptr_load(c.xs + (g.PART + p0 + 4 * i), result_type=c.v4f))
            pw += [v[x] for x in range(4)]
        s_row = pw[0]
        for i in range_constexpr(1, ROW_WR):
            s_row = s_row + pw[i]
        s_more = pw[ROW_WR]
        for i in range_constexpr(ROW_WR + 1, TOK_WR):
            s_more = s_more + pw[i]
        mean = hid.select((s_row + s_more) / float(HC_DIM), s_row / float(HIDDEN))
        rs = fx.Float32(1.0) / fmath.sqrt(mean + EPS)
        fx.ptr_store(rs, c.xs + (e < 2 * n).select(g.RSTD + e, g.DUMP + e))
        if const_expr(rstd_out is not None):
            if e < 2 * n:  # a debug build: this lane condition waits
                row = hid.select(S - n + g.t0 + e, g.t0 + e)
                bo.buffer_store(rs, rsrc(rstd_out), c.bid * (2 * S) + row)
    c.barrier()
    # ---- pass 2 (while the weights fly): the items normalized -> the LDS rows
    rsv = []
    for i in range_constexpr(-(-2 * n // 4)):
        v = fx.Vector(fx.ptr_load(c.xs + (g.RSTD + 4 * i), result_type=c.v4f))
        rsv += [v[x] for x in range(4)]
    for j in range_constexpr(g.NRE):
        ge = c.wave + j * WAVES
        if ge < g.n_ewr:
            t = ge // ROW_WR
            at = (ge - t * ROW_WR) * (WAVE * 4) + c.lane * 4
            _pass2(
                c, ews[j], _pick_u(t, rsv[0:n]), g.NW + at, g.ACT + t * g.stride + at
            )
    for j in range_constexpr(g.NRH):
        gh = c.wave + j * WAVES
        if gh < g.n_hwr:
            rho = gh // ROW_WR  # the hidden row 4 t + b of the wave-round
            t = gh // TOK_WR
            q4 = (c.tid + j * THREADS) * 4  # its items, as dwords of the 4 n rows
            _pass2(
                c,
                hws[j],
                _pick_u(t, rsv[n : 2 * n]),
                g.NW + ROW_ITEMS * 4 + q4 - t * (HC * ROW_ITEMS * 4),
                g.ACT + n * g.stride + q4 + rho * (g.stride - ROW_ITEMS * 4),
            )
    c.barrier()


@flyc.jit
def _fuse_rows(c, g, ws, rg, part, rows, clamp, marks):
    """The WMMAs of a chunk's rows (K part ``part`` of this wave's GEMM, whose staged rows
    are ``rows``: the first and how many), the cross-wave sums and the rows' outputs of
    row tile ``rg``."""
    n, nct = g.n, g.nct
    row0, nrow = rows
    acc = c.zero_acc(nct)
    for s in range_constexpr(STEPS):
        for ct in range_constexpr(nct):
            # a column past the GEMM's rows reads the next LDS row (its result is
            # never read): no two lanes of a half on one LDS bank
            col = fx.min(c.m + 16 * ct, nrow - 1) if clamp else c.m + 16 * ct
            w0 = g.ACT + (row0 + col) * g.stride + (part * STEPS + s) * 16 + c.h * 8
            bv = _bf16x16(
                fx.Vector(fx.ptr_load(c.xi + w0, result_type=c.v4i)),
                fx.Vector(fx.ptr_load(c.xi + (w0 + 4), result_type=c.v4i)),
            )
            acc[ct] = _wmma(_bf16x16(ws[s][0], ws[s][1]), bv, acc[ct])
    c.store_acc(acc, 0, nct)
    c.barrier()
    if const_expr(marks):
        c.stamp(MTP_MMA_POINT)
    # ---- a thread an output element (column 4 t + b, weight row): half the path
    # of a thread a pair. The odd row of a pair comes from the neighbour lane
    nel = 16 * HC * n
    for q0 in range_constexpr(0, nel, THREADS):
        if c.wave * WAVE + q0 < nel:
            col = (c.tid + q0) // 16  # = 4 t + b
            t = col // HC
            br = col % HC
            r = c.m
            ye = bf16_round(c.red_rows(0, KS, r, t, 0, nct))
            yh = bf16_round(c.red_rows(KS, KS, r, col, 0, nct))
            o = bf16_round(ye + yh)
            o_odd = xshfl(o, 1)
            if (c.lane & 1) == 0:
                c.put_bf(
                    c.mb(0, "mtp_h"),
                    (g.t0 + t) * (HC_DIM // 2) + br * (HIDDEN // 2) + rg * 8 + (r >> 1),
                    o,
                    o_odd,
                    split=False,  # 16 lanes x 8 B
                )
            # the tile's 16 rows of a column are the 16 lanes of a wave half
            ss = butterfly(o * o, (8, 4, 2, 1))
            if r == 0:
                at = (g.t0 * HC + col) * LY.NPART + rg
                c.put(c.mb(0, "mtp_ssq"), at, ss, split=False)


def _hin_addr(c):
    return c.hin_addr if c.key.mtp_args else c.gptr(LY.G_MTP_HIN)


@flyc.jit
def _mtp_fusion(c, base, mode, rstd_out, tune):
    S = c.S
    c.stamp(MTP_ENTER)
    rg = c.placed(base, mode)
    if rg < LY.OUT_RG:
        chunks = [
            _chunk_geom(c, t0, min(CHUNK_ROWS, S - t0))
            for t0 in range(0, S, CHUNK_ROWS)
        ]
        emb_addr, hin_addr = c.gptr(LY.G_EMBED_W), _hin_addr(c)
        pe_addr, ph_addr = c.gptr(LY.G_MTP_PE), c.gptr(LY.G_MTP_PH)
        fce_addr, fch_addr = c.gptr(LY.G_MTP_FCE), c.gptr(LY.G_MTP_FCH)

        # ---- the loads of the stage (of its first chunk of rows) are issued here, the
        # weights last: loads return
        # in issue order, so nothing the staging reads waits behind the weights, and
        # the staging runs while they fly. The work is spread evenly: a wave-round
        # (32 items of 8 elements) lies inside one row; wave w takes wave-rounds
        # w + 16 j of the embedding rows and of the hidden rows, so a wave's longest
        # path is 3.125 S items a lane (a wave runs its instructions at its own pace
        # whatever the other 15 do).
        tb = fresh(c.tid * 4) & 0x1FFFFFFF
        # (few descriptors: every new one waits until the loads before it are accepted)
        nws = []
        r_ph = rsrc(ph_addr)
        for i in range_constexpr(NW_ROUNDS):
            q = fx.min(c.tid + i * THREADS, NW_ITEMS - 1)
            if const_expr(i * WAVES < ROW_WR):
                # the first 320 items are pre_fc_norm_embedding's: waves 0..9 of round 0
                is_pe = c.wave + i * WAVES < ROW_WR
                w = bo.buffer_load(
                    rsrc(is_pe.select(pe_addr, ph_addr)),
                    is_pe.select(q * 4, (q - ROW_ITEMS) * 4),
                    vec_width=4,
                    dtype=T.i32,
                )
            else:
                w = bo.buffer_load(r_ph, (q - ROW_ITEMS) * 4, vec_width=4, dtype=T.i32)
            nws.append(fx.Vector(w))
        ews, hws = _issue_rows(c, chunks[0], emb_addr, hin_addr, tb)
        membar()
        # the two weight tiles: waves 0..7 hold tile rg of fc_embedding, waves 8..15
        # of fc_hidden, 10 K steps each
        is_h = c.wave >= KS
        part = c.wave % KS
        wbytes = fx.Int32(0 if tune.dry else HIDDEN * HIDDEN * 2)
        r_w = rsrc(is_h.select(fch_addr, fce_addr), fx.Int64(wbytes))
        # the staged rows of this wave's GEMM, a chunk: (first, how many)
        rows = [
            (
                is_h.select(fx.Int32(g.n), fx.Int32(0)),
                is_h.select(fx.Int32(4 * g.n), fx.Int32(g.n)),
            )
            for g in chunks
        ]
        wbase = _wbase(c, rg, part * STEPS, tune.packed)
        wstep, woff = (256, 128) if tune.packed else (16, 4)
        cm = tune.cm if tune.cm >= 0 else (CM_NT if tune.packed else 0)
        ws = []
        for s in range_constexpr(STEPS):
            ws.append(
                (
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            wbase + s * wstep,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    ),
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            wbase + s * wstep + woff,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    ),
                )
            )
        membar()
        if const_expr(tune.marks):
            c.stamp(MTP_ISSUED_POINT)

        # ---- from here to the first WMMAs nothing may wait for the weights: no lane
        # condition (a change of the EXEC mask waits, with ``s_wait_xcnt``, until
        # the loads in flight are accepted: under the stream most of their flight),
        # only wave-uniform branches and selects.
        _stage_rows(c, chunks[0], ews, hws, nws, rstd_out)
        if const_expr(tune.marks):
            c.stamp(MTP_STAGED_POINT)
        # the weights' descriptor and address stay in their registers until here (a
        # use that never runs): redefining a register of a load in flight waits too
        if uniform(fresh(c.tid0)) < 0:
            pin(
                [
                    fx.Vector(bo.buffer_load(r_w, wbase, vec_width=4, dtype=T.i32))[
                        0
                    ].bitcast(fx.Float32)
                ]
            )
        for i in range_constexpr(len(chunks)):
            # the next chunk's rows are in flight while this one is computed and
            # published; its rows take this one's place in the LDS after the barrier of
            # its first pass
            more = i + 1 < len(chunks)
            if const_expr(more):
                ews, hws = _issue_rows(c, chunks[i + 1], emb_addr, hin_addr, tb)
            _fuse_rows(c, chunks[i], ws, rg, part, rows[i], tune.clamp, tune.marks)
            if const_expr(more):
                _stage_rows(c, chunks[i + 1], ews, hws, [], rstd_out)
        c.stamp(MTP_POINT)


@flyc.jit
def _mtp_fusion_spin(c, base, mode, rstd_out, tune):
    S = c.S
    c.stamp(MTP_ENTER)
    rg = c.placed(base, mode)
    if rg < LY.OUT_RG:
        M = c.M
        stride = LY.act_stride(HIDDEN)
        nct = LY.nct(4 * S)  # column tiles of the hidden rows (>= the embedding rows')
        ACT = M.ACT  # the 5 S staged rows: S embedding rows, then the 4 S (t, b) rows
        NW = (
            ACT + _rows_alloc(S) * stride
        )  # pre_fc_norm_embedding | pre_fc_norm_hidden, raw
        n_ewr, n_hwr = ROW_WR * S, TOK_WR * S  # wave-rounds of the two kinds of rows
        PART, RSTD = M.OUTS, M.OUTS + n_ewr + n_hwr  # the wave-rounds' sums; [2 S] rstd
        DUMP = RSTD + 4 * -(-2 * S // 4)  # [32] words for the lanes that store nothing
        DONE, READY = DUMP + WAVE, DUMP + WAVE + WAVES  # [16] pass 1 done; rstd there
        spin = tune.sync == "spin"
        tag = fresh(c.tag)  # in a register before the loads go out
        late = fx.Int32(0)  # an LDS wait ran out
        fail = _failer()
        if const_expr(spin):
            # the meeting words hold no old tag: cleared behind a barrier, before any
            # load is in flight
            fx.ptr_store(fx.Int32(0), c.xi + (DONE + c.wave))
            fx.ptr_store(fx.Int32(0), c.xi + READY)
            c.barrier()
        NRE, NRH = -(-n_ewr // WAVES), -(-n_hwr // WAVES)  # rounds a wave
        emb_addr, hin_addr = c.gptr(LY.G_EMBED_W), _hin_addr(c)
        pe_addr, ph_addr = c.gptr(LY.G_MTP_PE), c.gptr(LY.G_MTP_PH)
        fce_addr, fch_addr = c.gptr(LY.G_MTP_FCE), c.gptr(LY.G_MTP_FCH)

        # ---- every load of the stage is issued here, the weights last: loads return
        # in issue order, so nothing the staging reads waits behind the weights, and
        # the staging runs while they fly. The work is spread evenly: a wave-round
        # (32 items of 8 elements) lies inside one row; wave w takes wave-rounds
        # w + 16 j of the embedding rows and of the hidden rows, so a wave's longest
        # path is 3.125 S items a lane (a wave runs its instructions at its own pace
        # whatever the other 15 do).
        tb = fresh(c.tid * 4) & 0x1FFFFFFF
        # Every load's descriptor and address stay in their registers until the WMMAs
        # (``kept``: a use that never runs; the addresses opaque): redefining one while
        # its load is not yet accepted waits with ``s_wait_xcnt``.
        kept = []
        # (1) the norm weights, (2) the hidden rows: in the L2
        nws = []
        r_ph = rsrc(ph_addr)
        for i in range_constexpr(NW_ROUNDS):
            q = fx.min(c.tid + i * THREADS, NW_ITEMS - 1)
            if const_expr(i * WAVES < ROW_WR):
                # the first 320 items are pre_fc_norm_embedding's: waves 0..9 of round 0
                is_pe = c.wave + i * WAVES < ROW_WR
                r_nw = rsrc(is_pe.select(pe_addr, ph_addr))
                a_nw = fresh(is_pe.select(q * 4, (q - ROW_ITEMS) * 4))
            else:
                r_nw, a_nw = r_ph, fresh((q - ROW_ITEMS) * 4)
            kept.append((r_nw, a_nw))
            nws.append(fx.Vector(bo.buffer_load(r_nw, a_nw, vec_width=4, dtype=T.i32)))
        hws = []
        r_hin = rsrc(hin_addr)
        for j in range_constexpr(NRH):
            # one descriptor for the rounds every wave has
            r_h = (
                r_hin
                if (j + 1) * WAVES <= n_hwr
                else c.rsrc_if(hin_addr, c.wave + j * WAVES < n_hwr, S * HC_DIM * 2)
            )
            kept.append((r_h, tb))
            hws.append(
                fx.Vector(
                    bo.buffer_load(
                        r_h, tb + j * (THREADS * 4), vec_width=4, dtype=T.i32
                    )
                )
            )
        # (3) what the embedding rows' and the weights' loads need, all of it before
        # either goes out: the embedding rows are cold (a page walk each), and a
        # register defined behind them may wait for their acceptance.
        # The two weight tiles: waves 0..7 hold tile rg of fc_embedding, waves 8..15
        # of fc_hidden, 10 K steps each
        is_h = c.wave >= KS
        part = c.wave % KS
        wbytes = fx.Int32(0 if tune.dry else HIDDEN * HIDDEN * 2)
        r_w = rsrc(is_h.select(fch_addr, fce_addr), fx.Int64(wbytes))
        row0 = is_h.select(
            fx.Int32(S), fx.Int32(0)
        )  # first staged row of this wave's GEMM
        nrow = is_h.select(fx.Int32(4 * S), fx.Int32(S))
        wbase = _wbase(c, rg, part * STEPS, tune.packed)
        wstep, woff = (256, 128) if tune.packed else (16, 4)
        cm = tune.cm if tune.cm >= 0 else (CM_NT if tune.packed else 0)
        r_emb = rsrc(emb_addr)
        a_es = []
        for j in range_constexpr(NRE):
            ge = c.wave + j * WAVES
            t = fx.min(ge // ROW_WR, S - 1)
            k = ge - (ge // ROW_WR) * ROW_WR
            tok = uniform(fx.ptr_load(c.xi + (M.EMB_TOK + t)))
            # a wave-round past the rows reads the table's first bytes
            at = (ge < n_ewr).select(tok * (HIDDEN // 2) + k * (WAVE * 4), fx.Int32(0))
            a_es.append(fresh(at + c.lane * 4))
            kept.append((r_emb, a_es[j]))
        kept.append((r_w, wbase))
        membar()
        # (4) the embedding rows and the weights, back to back
        ews = []
        for j in range_constexpr(NRE):
            ews.append(
                fx.Vector(bo.buffer_load(r_emb, a_es[j], vec_width=4, dtype=T.i32))
            )
        ws = []
        for s in range_constexpr(STEPS):
            ws.append(
                (
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            wbase + s * wstep,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    ),
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            wbase + s * wstep + woff,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    ),
                )
            )
        membar()
        if const_expr(tune.marks):
            c.stamp(MTP_ISSUED_POINT)

        # ---- from here to the WMMAs nothing may wait for the weights: no lane
        # condition (a change of the EXEC mask waits, with ``s_wait_xcnt``, until
        # the loads in flight are accepted: under the stream most of their flight),
        # only wave-uniform branches and selects.
        # the norm weights -> LDS (raw); pass 1: the wave-rounds' sums of squares
        ps = fresh(c.tid0)
        for i in range_constexpr(NW_ROUNDS):
            if c.wave + i * WAVES < NW_ITEMS // WAVE:
                fx.ptr_store(nws[i], c.xi + (NW + (ps + i * THREADS) * 4))
        for j in range_constexpr(NRE):
            ge = c.wave + j * WAVES
            if ge < n_ewr:
                _pass1(c, ews[j], PART + ge, DUMP)
        for j in range_constexpr(NRH):
            g = c.wave + j * WAVES
            if g < n_hwr:
                _pass1(c, hws[j], PART + n_ewr + g, DUMP)
        if const_expr(tune.marks == 2):
            c.stamp(MTP_P1_POINT)
        if const_expr(spin):
            fx.ptr_store(tag, c.xi + _lane0(c, DONE + c.wave, DUMP))
        else:
            c.barrier()
        # ---- the 2 S rstd (lanes of wave 0): an embedding row's over its 2560, a
        # token's over the 10240 of its 4 hidden rows (one RMS over the 4 streams)
        if c.wave == 0:
            if const_expr(spin):
                late = _lds_wait(c, DONE, WAVES, tag)
            e = c.lane
            hid = e >= S
            p0 = hid.select(
                n_ewr + fx.min(e - S, S - 1) * TOK_WR, fx.min(e, S - 1) * ROW_WR
            )
            pw = []
            for i in range_constexpr(TOK_WR // 4):
                v = fx.Vector(
                    fx.ptr_load(c.xs + (PART + p0 + 4 * i), result_type=c.v4f)
                )
                pw += [v[x] for x in range(4)]
            s_row = pw[0]
            for i in range_constexpr(1, ROW_WR):
                s_row = s_row + pw[i]
            s_more = pw[ROW_WR]
            for i in range_constexpr(ROW_WR + 1, TOK_WR):
                s_more = s_more + pw[i]
            mean = hid.select((s_row + s_more) / float(HC_DIM), s_row / float(HIDDEN))
            rs = fx.Float32(1.0) / fmath.sqrt(mean + EPS)
            fx.ptr_store(rs, c.xs + (e < 2 * S).select(RSTD + e, DUMP + e))
            if const_expr(rstd_out is not None):
                if e < 2 * S:  # a debug build: this lane condition waits
                    bo.buffer_store(rs, rsrc(rstd_out), c.bid * (2 * S) + e)
            if const_expr(spin):
                fx.ptr_store(tag, c.xi + _lane0(c, READY, DUMP))
            if const_expr(tune.marks == 2):
                c.stamp(MTP_RSTD_POINT)
        if const_expr(spin):
            late = late | _lds_wait(c, READY, 1, tag)
        else:
            c.barrier()
        # ---- pass 2 (while the weights fly): the items normalized -> the LDS rows
        rsv = []
        for i in range_constexpr(-(-2 * S // 4)):
            v = fx.Vector(fx.ptr_load(c.xs + (RSTD + 4 * i), result_type=c.v4f))
            rsv += [v[x] for x in range(4)]
        for j in range_constexpr(NRE):
            ge = c.wave + j * WAVES
            if ge < n_ewr:
                t = ge // ROW_WR
                at = (ge - t * ROW_WR) * (WAVE * 4) + c.lane * 4
                _pass2(c, ews[j], _pick_u(t, rsv[0:S]), NW + at, ACT + t * stride + at)
        for j in range_constexpr(NRH):
            g = c.wave + j * WAVES
            if g < n_hwr:
                rho = g // ROW_WR  # the hidden row 4 t + b of the wave-round
                t = g // TOK_WR
                q4 = (c.tid + j * THREADS) * 4  # its items, as dwords of the 4 S rows
                _pass2(
                    c,
                    hws[j],
                    _pick_u(t, rsv[S : 2 * S]),
                    NW + ROW_ITEMS * 4 + q4 - t * (HC * ROW_ITEMS * 4),
                    ACT + S * stride + q4 + rho * (stride - ROW_ITEMS * 4),
                )
        if const_expr(tune.marks == 2):
            c.stamp(MTP_P2_POINT)
        # the loads' descriptors and addresses stay in their registers until here (a
        # use that never runs, behind a scalar branch)
        if uniform(fresh(c.tid0)) < 0:
            dead = []
            for i in range_constexpr(len(kept)):
                dead.append(
                    fx.Vector(
                        bo.buffer_load(kept[i][0], kept[i][1], vec_width=4, dtype=T.i32)
                    )[0].bitcast(fx.Float32)
                )
            pin(dead)
        # the WMMAs need the weights anyway: a barrier (it waits for them)
        c.barrier()
        if const_expr(spin and fail is not None):
            if late != 0:
                fail()
        if const_expr(tune.marks):
            c.stamp(MTP_STAGED_POINT)
        # ---- the WMMAs of this wave's K part, then the cross-wave sums
        acc = c.zero_acc(nct)
        for s in range_constexpr(STEPS):
            for ct in range_constexpr(nct):
                # a column past the GEMM's rows reads the next LDS row (its result is
                # never read): no two lanes of a half on one LDS bank
                col = fx.min(c.m + 16 * ct, nrow - 1) if tune.clamp else c.m + 16 * ct
                w0 = ACT + (row0 + col) * stride + (part * STEPS + s) * 16 + c.h * 8
                bv = _bf16x16(
                    fx.Vector(fx.ptr_load(c.xi + w0, result_type=c.v4i)),
                    fx.Vector(fx.ptr_load(c.xi + (w0 + 4), result_type=c.v4i)),
                )
                acc[ct] = _wmma(_bf16x16(ws[s][0], ws[s][1]), bv, acc[ct])
        c.store_acc(acc, 0, nct)
        c.barrier()
        if const_expr(tune.marks):
            c.stamp(MTP_MMA_POINT)
        # ---- a thread an output element (column 4 t + b, weight row): half the path
        # of a thread a pair. The odd row of a pair comes from the neighbour lane
        nel = 16 * HC * S
        for q0 in range_constexpr(0, nel, THREADS):
            if c.wave * WAVE + q0 < nel:
                col = (c.tid + q0) // 16  # = 4 t + b
                t = col // HC
                br = col % HC
                r = c.m
                ye = bf16_round(c.red_rows(0, KS, r, t, 0, nct))
                yh = bf16_round(c.red_rows(KS, KS, r, col, 0, nct))
                o = bf16_round(ye + yh)
                o_odd = xshfl(o, 1)
                if (c.lane & 1) == 0:
                    c.put_bf(
                        c.mb(0, "mtp_h"),
                        t * (HC_DIM // 2) + br * (HIDDEN // 2) + rg * 8 + (r >> 1),
                        o,
                        o_odd,
                        split=False,  # 16 lanes x 8 B
                    )
                # the tile's 16 rows of a column are the 16 lanes of a wave half
                ss = butterfly(o * o, (8, 4, 2, 1))
                if r == 0:
                    c.put(c.mb(0, "mtp_ssq"), col * LY.NPART + rg, ss, split=False)
        c.stamp(MTP_POINT)
