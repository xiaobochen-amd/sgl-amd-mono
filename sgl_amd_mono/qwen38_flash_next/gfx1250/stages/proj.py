# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The FP8 projection stages of the Qwen3.8-Flash-Next gfx1250 (MI455) monokernel.

* ``stage_in_proj`` (GDN layers): SGLang's packed input projection, one W8A8 GEMM of
  the FP8 ``[16512, 2560]`` weight (``_finalize_fused_fp8_in_proj``: q | k | v | z |
  b | a | zero pad) with the mixer output ``a.mixx`` (bf16, or FP8 codes:
  ``layout.mixx_codes``) -> ``ip`` bf16 pairs
  ``[S][16480]`` (q 0:2048, k 2048:4096, v 4096:10240, z 10240:16384, b 16384:16432,
  a 16432:16480). The GDN core reads b / a from ``ip``.
* ``stage_qsa_proj`` (QSA layers and the MTP draft layer): SGLang's ``qkv_proj``
  ``[13312, 2560]`` and ``indexer.index_qk_proj`` ``[640, 2560]`` (two params, row
  tiles numbered one after the other) -> ``qp`` bf16 pairs ``[S][13952]``.
* ``stage_out_proj`` (every layer): GDN ``out_proj`` / QSA ``o_proj`` ``[2560, 6144]``
  on the block output ``og`` (FP8 scale of a row from the producers' ``og_amax``
  partials; or ``og`` already as FP8 codes: ``layout.og_codes``), then the
  hyper-connection combine into ``h1`` + ``h1ssq``.

Numerics. Every GEMM is **bit-identical (bf16) to ``aiter.gemm_a8w8_bpreshuffle``**
on SGLang's per-token quantization of the same bf16 input
(``per_token_group_quant_fp8(x, group_size=K)``, what ``apply_fp8_linear`` runs on
gfx1250). That needs aiter's association. aiter's kernel splits K in split_k parts,
chains each part through the WMMA's C operand over its K / 128 chunks in K order,
and returns ``bf16(sum over the parts, in K order, of (acc * w_scale) * x_scale)``.
Its split_k is the tuned row's of the shape (``aiter_sk``): 1 for the K = 2560 GEMMs
(no tuned row: the fallback kernel), 4 for [2560, 6144] up to 16 rows (8 at 32).
WMMA FP8 dot products are truncated and the epilogue rounds in fp32, so another
association is *not* the same number: out_proj as one chain, or in_proj's two K
halves scaled apart, differ from aiter in about 1 bf16 output in 10^4 (one step).
The stages keep aiter's parts and still spread a part over several waves:

**the relay.** Where a part's chain is longer than a wave can hold in registers
(in_proj: 20 chunks = 80 ``b128``), ``ks / sk`` consecutive waves hold its pieces
(all issued before the activation is polled) and each continues the accumulator the
wave before left in the LDS, behind an LDS-only barrier: fp32 accumulators pass
through the LDS unchanged, so the result is the single chain's, bit for bit, while
every wave's weights are in flight at once. Parts (``sk`` > 1) run side by side and
meet in the LDS once.

Geometry (256 CTAs x 16 wave32; a 128-K chunk of a tile is 4 ``b128`` loads = 2 KB
and 16 VGPRs a lane):

=============  ===========  ====  ====  ==============  ==============================
stage          K (chunks)   sk    ks    chunks a wave   tiles a CTA
=============  ===========  ====  ====  ==============  ==============================
in_proj        2560 (20)    1     2     10 (20 KB)      4 (5 on six CTAs) of up to 8
qsa_proj       2560 (20)    1     2     10              slots (wave ``w``: slot ``w % 8``,
                                                        K half ``w // 8``): 160 KB a CTA
out_proj       6144 (48)    4     4     12 (24 KB)      1 (waves 0 .. 3: a part each)
=============  ===========  ====  ====  ==============  ==============================

**Role split.** The waves that hold weights do nothing else until the activation
is staged; the CTA's other waves (8 of in_proj's 16, 12 of out_proj's) stage it
(``_stage_cols``: poll, per-token amax, scale, FP8 codes into the LDS rows the WMMAs
read), and in out_proj also fetch the combine's inputs and run the combine. Their
polls are not queued behind weight loads (a wave's loads return in issue order), and
the weight waves keep their registers for weights (up to 48 ``b128`` in flight).

The last wave of a tile emits from its registers: lane (m, h) holds ``D[rows 8 h ..
8 h + 7][token m]``, i.e. 4 bf16 pairs of token m (8 B a lane and instruction, two
half-wave store instructions: less than 256 B each).

**LDS instructions.** An LDS load takes longer to return than a WMMA runs, so a chained
GEMM that loads the activation operand of a step while it multiplies the one before waits
for the LDS at every step. The chain keeps the operands of the next ``LOOK`` steps in
flight, and a relay's second wave loads its first ones before the accumulator it waits
for arrives (``_chain_ahead``). A wave-uniform LDS word is read at lane-dependent
addresses (``_wave_words``).

**The gate.** 256 CTAs polling the whole activation (12.6 MB of device-scope loads a
round at S = 4) keep the L2 busy, and repeated while the activation has not arrived
they hold up its producers' stores and the round that finally sees them. A staging
wave therefore first waits with ``GATE_LANES`` of its lanes for one pair each
(samples spread over the rows and the producers' slices), and only then polls its
columns.

Placement (``in_proj_tiles`` / ``qsa_proj_tiles`` / ``out_proj_cta`` are the host
mirrors). in_proj streams 42 MB, so every CTA of both dies takes tiles; which tiles
a die takes follows the consumer, the GDN core's unit (request, value head hv):

* ``place="hv"`` (default; the core placed ``"spread"``, unit k on die k % 2): the v
  and z tiles of value head hv on die ``hv % 2``, the q and k tiles of key head h on
  die ``h % 2`` (two of its three value heads): 5 / 6 of a core unit's inputs arrive
  on its own die.
* ``place="kh"`` (the core placed by key head: unit of value head hv on die
  ``(hv // 3) % 2``): every tile of key-head group ``hv // 3`` on that die.
* ``place="bid"``: tile rg on CTA ``rg % 256`` (gfx950's map; die-agnostic).

Each die has 512 such tiles and three of the six b / a tiles: CTA die slot s takes
list entries ``4 s + min(s, 3) ..`` (5 tiles on die slots 0..2, 4 elsewhere).
CTAs the stage before keeps busy hold no weights when the activation arrives: the
mixer's site fills one die (84 down and 40 up CTAs at R = 1). ``late`` names them and
the tiles each still takes (``stage_in_proj``); their die then computes less and the
other die more (up to 5 tiles a CTA: 640).
qsa_proj: qkv tile rg on CTA ``rg % 256``; the 40 index tiles (the layer's critical
chain starts with them) one a CTA on the die of the prep stage's index tasks.
out_proj: ``"spread"`` over both dies, past the GDN core's CTAs; a die computes
one half of the tiles, neighbours (``_out_tile``).
"""

from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

# the guarded poll loop and the masked loads' range, as ``base.Ctx.poll`` uses them
from sgl_amd_mono.common.sync import MASK_OOB, _spin

from .. import layout as LY
from ..base import (
    ACC,
    CM_DEV,
    CM_NT,
    WAVE,
    WAVES,
    bf2_f32,
    bf16_pair,
    bf16_round,
    clamp448,
    clock,
    fp8_pack4,
    fp8_scale,
    fresh,
    h_words,
    rsrc,
    tile_base,
    uniform,
    unit_f8,
    wave_umax,
    xred,
)
from ..config import GDN_HV, GDN_VAL_DIM, HC, HC_DIM, HIDDEN
from .mix import _poll_wave

__all__ = [
    "IP_PLACES",
    "aiter_sk",
    "OG_PARTS",
    "in_proj_tiles",
    "out_proj_base",
    "out_proj_cta",
    "qsa_proj_tiles",
    "stage_in_proj",
    "stage_out_proj",
    "stage_qsa_proj",
]

CHUNK = 128  # K of one WMMA
IP_KS = 2  # waves that relay a K = 2560 tile (10 chunks = 40 b128 loads a wave)
IP_SLOTS = WAVES // IP_KS  # tile slots a CTA
IP_PLACES = ("hv", "kh", "bid")
# producers of a row's max |og| partials: the GDN core's (value head, 32-row split),
# the QSA merge's (KV head, 16-dim tile)
OG_PARTS = {"gdn": GDN_HV * 4, "qsa": 32}
# Timeline marks inside the stages, for a timing test's breakdown only. A mark is a
# clock read and a global store whose acknowledgement the wave then waits for (long
# while weights stream), so a build with marks runs slower than the stage
# does: a test sets ``TL_DETAIL`` while it traces such a build; stage times come from
# builds without them (the harness's marks around the stage).
#   thread 0 (a weight wave): weights issued, activation staged, its chain done, done
TL_ISSUED, TL_STAGED, TL_RELAYED, TL_EMITTED = 3, 4, 5, 6
#   lane 0 of the first staging wave: first poll back, amax partials stored, scales
#   set, rows stored; lane 0 of a tile's last wave: its chain done, its puts out
TL_POLLED, TL_AMAX, TL_SCALED, TL_QUANT, TL_CHAINED, TL_PUT = 7, 8, 9, 10, 11, 12
TL_LANDED = 14  # with PROBE_LANDED: a weight wave's weights are in its registers
TL_GATE = 15  # lane 0 of the first staging wave: its gate sample is there
TL_DETAIL = False
# Build-time switches a timing test flips to measure what they buy.
# Lanes of a staging wave that wait for a sample pair before the wave polls its
# columns (module docstring, "The gate"); 0: no gate.
GATE_LANES = 4
# WMMA steps whose activation operand (16 VGPRs) a chain has in flight, for a launch of one
# column tile (S <= 16); one step for more rows: their accumulators take the registers
LOOK = 3
# with TL_DETAIL: the weight waves wait for their weights and mark TL_LANDED before
# they go on (it changes the flow: the stream's rate with nothing else in the way)
PROBE_LANDED = False


# ====================================================================== tile maps
def _pick(cond, a, b):
    """``a if cond else b`` for host ints and for traced (wave-uniform) values."""
    if isinstance(cond, bool):
        return a if cond else b
    return cond.select(fx.Int32(a), fx.Int32(b))


def _mn(a, b):
    return (
        min(a, b)
        if isinstance(a, int) and isinstance(b, int)
        else fx.min(fx.Int32(a), fx.Int32(b))
    )


def _mx(a, b):
    return (
        max(a, b)
        if isinstance(a, int) and isinstance(b, int)
        else fx.max(fx.Int32(a), fx.Int32(b))
    )


def _and(a, b):
    return (a and b) if isinstance(a, bool) and isinstance(b, bool) else a & b


def _or(a, b):
    return (a or b) if isinstance(a, bool) and isinstance(b, bool) else a | b


IP_DIE_MAIN = LY.IP_RG_MAIN // LY.DIES  # 512 qkvz tiles a die
IP_DIE_TILES = IP_DIE_MAIN + 3  # + 3 of the 6 b / a tiles
IP_HV_DIE = GDN_HV // LY.DIES  # 24 value heads a die
IP_V0, IP_Z0, IP_BA0 = 256, 640, LY.IP_RG_MAIN  # first v / z / b tile


def _ip_heads(place):
    """(n-th value head of die d, n-th key head of die d) of a die-aware placement."""
    if place == "hv":
        return (lambda n, d: 2 * n + d), (lambda n, d: 2 * n + d)
    assert place == "kh", place
    return (lambda n, d: 3 * (2 * (n // 3) + d) + n % 3), (lambda n, d: 2 * n + d)


def _ip_list_tile(j, d, place):
    """Row tile at entry ``j`` (0 .. 514) of die ``d``'s list: the v tiles of its 24
    value heads, their z tiles, the q then the k tiles of its 8 key heads, 3 b / a
    tiles (die 0: b, die 1: a). ``j`` / ``d``: ints, or wave-uniform traced values."""
    hv_of, kh_of = _ip_heads(place)
    nv = 8 * IP_HV_DIE  # 192 v (and z) tiles a die
    v = IP_V0 + 8 * hv_of(j // 8, d) + j % 8
    jz = j - nv
    z = IP_Z0 + 8 * hv_of(jz // 8, d) + jz % 8
    jq = j - 2 * nv
    qk = 128 * (jq // 64) + 8 * kh_of((jq % 64) // 8, d) + jq % 8
    ba = IP_BA0 + 3 * d + (j - IP_DIE_MAIN)
    return _pick(j < nv, v, _pick(j < 2 * nv, z, _pick(j < IP_DIE_MAIN, qk, ba)))


IP_CTA_TILES = 5  # tile slots a CTA can take (10 weight waves, 6 staging waves)


def _ip_late(late):
    """``late`` of ``stage_in_proj`` as (die, ((first die-local slot, CTAs, tiles),
    ..)): the CTAs of ``die`` that the stage before keeps busy (the mixer's site runs
    on one die), in slot order, and the tiles each of them takes (0 .. 4). The one
    range form (die, first slot, CTAs, tiles) is accepted too."""
    if late is None:
        return None
    die, rest = late[0], late[1:]
    ranges = (tuple(rest),) if isinstance(rest[0], int) else tuple(map(tuple, rest[0]))
    end = 0
    for s0, n, k in ranges:
        assert s0 >= end and n > 0 and 0 <= k < IP_CTA_TILES, late
        end = s0 + n
    assert die in (0, 1) and end <= LY.DIE_CTAS, late
    return die, ranges


def _ip_split(late):
    """Row tiles (of the 1030) each die computes. No late CTAs: 515 a die. The die
    with late CTAs computes what they leave it room for (its other CTAs take 5
    tiles), at most its own 515; the other die the rest."""
    if late is None:
        return IP_DIE_TILES, IP_DIE_TILES
    die, ranges = late
    room = IP_CTA_TILES * LY.DIE_CTAS - sum(
        (IP_CTA_TILES - k) * n for _, n, k in ranges
    )
    mine = min(room, IP_DIE_TILES)
    assert LY.IP_RG - mine <= IP_CTA_TILES * LY.DIE_CTAS, f"in_proj: no room for {late}"
    return (mine, LY.IP_RG - mine) if die == 0 else (LY.IP_RG - mine, mine)


def _ip_die_share(s, d, late):
    """(first entry, tiles) of the CTA at die-local slot ``s`` of die ``d`` among the
    entries its die computes (``_ip_split``). A die without late CTAs: 4 tiles a
    CTA, 5 on its first slots. The die with late CTAs: their tiles, 5 for its
    others (the last ones fewer, where its entries end)."""
    split = _ip_split(late)
    share = []
    for dd in (0, 1):
        if late is not None and dd == late[0]:
            j0, n = IP_CTA_TILES * s, IP_CTA_TILES
            for s0, nl, k in late[1]:
                j0 = j0 - (IP_CTA_TILES - k) * _mn(_mx(s - s0, 0), nl)
                n = _pick(_and(s >= s0, s < s0 + nl), k, n)
        else:
            extra = split[dd] - 4 * LY.DIE_CTAS  # slots that take a 5th tile
            j0, n = 4 * s + _mn(s, extra), _pick(s < extra, 5, 4)
        share.append((j0, n))
    return (
        _pick(d == 0, share[0][0], share[1][0]),
        _pick(d == 0, share[0][1], share[1][1]),
        _pick(d == 0, split[0], split[1]),
    )


def _ip_slot_tile(bid, dslot, slot, place, late=None):
    """(row tile, live) of tile slot ``slot`` (0 .. 7) of a CTA (``bid``, die-ordered
    slot ``dslot``): host ints or wave-uniform traced values. ``late``: ``_ip_late``'s
    form."""
    assert place in IP_PLACES, place
    if place == "bid":
        assert late is None, "late CTAs need a die-aware placement"
        rg = _pick(slot < 4, bid + slot * LY.GRID, IP_BA0 + bid)
        live = _or(slot < 4, _and(slot == 4, bid < LY.IP_RG - IP_BA0))
        return rg, live
    d = dslot // LY.DIE_CTAS
    j0, n, total = _ip_die_share(dslot % LY.DIE_CTAS, d, late)
    j = j0 + slot
    live = _and(slot < n, j < total)
    if late is None:
        return _ip_list_tile(_mn(j, IP_DIE_TILES - 1), d, place), live
    # a die's entries: its own list, then (the die without late CTAs) the tail of
    # the other's, which that one has no room for
    die, mine = late[0], _ip_split(late)[late[0]]
    own = j < IP_DIE_TILES
    jj = _mn(_pick(own, j, mine + (j - IP_DIE_TILES)), IP_DIE_TILES - 1)
    return _ip_list_tile(jj, _pick(own, d, die), place), live


def in_proj_tiles(bid: int, place: str = "hv", late=None) -> list:
    """The row tiles (of the packed in_proj's 1030 real ones) CTA ``bid`` computes,
    by tile slot (host-side mirror of ``stage_in_proj``'s map)."""
    out = []
    late = _ip_late(late)
    for slot in range(IP_SLOTS):
        rg, live = _ip_slot_tile(bid, LY.die_slot(bid), slot, place, late)
        if live:
            out.append(int(rg))
    return out


QP_MAIN_SLOTS = LY.QP_RG_QKV // LY.GRID  # 3 qkv tiles on every CTA
QP_LEFT = (
    LY.QP_RG_QKV - QP_MAIN_SLOTS * LY.GRID
)  # 64 more qkv tiles: slot 3 of CTAs 0 .. 63
QP_IDX_TILES = LY.QP_RG - LY.QP_RG_QKV  # 40 index tiles, one a CTA (its slot 3)
QP_IDX_S0 = QP_LEFT // LY.XCDS * 4  # first die-local slot the index tiles may take (32)


def _qp_slot_tile(bid, dslot, slot, index, idx_die, idx_s0):
    """(row tile, live) of tile slot ``slot`` (0 .. 3) of a CTA: qkv tile rg on CTA
    ``rg % 256`` (slots 0 .. 2 everywhere, slot 3 on CTAs 0 .. 63); index tile k on
    the CTA at die-local slot ``idx_s0 + k`` of die ``idx_die`` (its slot 3)."""
    assert QP_IDX_S0 <= idx_s0 <= LY.DIE_CTAS - QP_IDX_TILES, idx_s0
    left = bid < QP_LEFT
    rg3 = QP_MAIN_SLOTS * LY.GRID + bid
    live3 = left
    if index:
        k = dslot % LY.DIE_CTAS - idx_s0
        isidx = _and(_and(dslot // LY.DIE_CTAS == idx_die, k >= 0), k < QP_IDX_TILES)
        rg3 = _pick(left, rg3, LY.QP_RG_QKV + _mn(_mx(k, 0), QP_IDX_TILES - 1))
        live3 = _or(left, isidx)
    rg = _pick(slot < QP_MAIN_SLOTS, bid + slot * LY.GRID, rg3)
    live = _or(slot < QP_MAIN_SLOTS, _and(slot == QP_MAIN_SLOTS, live3))
    return rg, live


def qsa_proj_tiles(
    bid: int, index: bool = True, idx_die: int = 1, idx_s0: int = QP_IDX_S0
) -> list:
    """The row tiles of [qkv_proj (832) ; index_qk_proj (40)] CTA ``bid`` computes."""
    out = []
    for slot in range(4):
        rg, live = _qp_slot_tile(bid, LY.die_slot(bid), slot, index, idx_die, idx_s0)
        if live:
            out.append(int(rg))
    return out


def out_proj_base(kind: str) -> int:
    """Default ``"spread"`` base of out_proj / o_proj. GDN: the top slots of the dies, past
    those the core's 48 R units take when it is placed at base 0 on both dies, where a die
    has room for both."""
    return LY.DIE_CTAS - LY.OUT_RG // LY.DIES if kind == "gdn" else 0


def _out_tile(task, mode):
    """The row tile of out_proj task ``task`` (int or traced). ``"spread"``: die d's
    tasks 2 i + d are tiles d OUT_RG / DIES + i. Two neighbouring tiles share every 128-byte line of
    ``h1``, and 16 of them a line of ``h1ssq``; a line that CTAs of both dies write while
    the mixer polls it arrives much later than one written from a single die."""
    if mode != "spread":
        return task
    return (task >> 1) + (task & 1) * (LY.OUT_RG // LY.DIES)


def out_proj_cta(rg: int, base: int = 0, mode: str = "spread") -> int:
    """The CTA that computes out_proj row tile ``rg`` (0 .. 159)."""
    if mode == "spread":  # the task of tile ``rg`` (inverse of ``_out_tile``)
        die, i = divmod(rg, LY.OUT_RG // LY.DIES)
        rg = 2 * i + die
    return LY.task_cta(rg, base, mode)


# ====================================================================== the relay GEMM
@flyc.jit
def _mark(c, point, who=None):
    """Timeline mark ``point`` of a ``TL_DETAIL`` stamping build, by the lane(s)
    ``who`` of the CTA (default: thread 0, as the harness's ``c.stamp``)."""
    if const_expr(TL_DETAIL and c.timeline is not None):
        assert 0 <= point < LY.TL_POINTS
        if const_expr(who is None):
            c.stamp(point)
        else:
            if who:
                at = c.timeline + fx.Int64(c.bid * (LY.TL_POINTS * 8) + point * 8)
                ptr = fx.inttoptr(
                    fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at
                )
                fx.generic_store(ptr, clock())


def _fence():
    """LLVM must assume memory changed here: an LDS word another wave wrote is
    re-read after the barrier, never taken from this wave's own earlier store."""
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def _pk_max_u16(a, b):
    """The unsigned maximum of each 16-bit half of two words (``v_pk_max_u16``)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(a).ir_value(), fx.Int32(b).ir_value()],
            "v_pk_max_u16 $0, $1, $2",
            "=v,v,v",
        )
    )


BF16_MAGS = 0x7FFF7FFF  # the magnitude bits of a bf16 pair word


def _pin(v):
    """A side-effecting use of a vector: what computes it stays before this point,
    and the loads after it are not issued earlier."""
    llvm.InlineAsmOp(None, [as_ir_value(fx.Vector(v))], "", "v", has_side_effects=True)


def _act_operand(c, act, k, ct):
    """This lane's FP8 activation operand of the 128-K chunk at K ``k`` (int or
    wave-uniform traced) for column tile ``ct``: 16 dwords, VGPR quad q = the 16
    bytes at K ``k + 32 q + 16 h`` of row ``m + 16 ct`` of the LDS FP8 rows ``act`` =
    (word offset, row stride) (the layout of ``base.bcol8``). Columns >= S (lanes past
    the rows) hold whatever the LDS held there: their products are never published."""
    act_off, stride = act
    base = act_off + k // 4 + c.h * 4
    row = c.m + 16 * ct
    ld = [
        fx.Vector(fx.ptr_load(c.xi + (base + row * stride + 8 * q), result_type=c.v4i))
        for q in range(4)
    ]
    return fx.Vector.from_elements(
        [ld[q][e] for q in range(4) for e in range(4)], fx.Int32
    )


def _chain_steps(units, nct):
    """The WMMAs of a chain in order: (weight operand, K of the chunk, ``act``, column tile)."""
    return [(w, k, act, ct) for w, k, act in units for ct in range(nct)]


def _chain_ahead(c, units, nct):
    """The activation operands of a chain's first steps, issued now (``_chain(ahead=)``)."""
    steps = _chain_steps(units, nct)[: LOOK if nct == 1 else 1]
    return [_act_operand(c, act, k, ct) for _, k, act, ct in steps]


def _chain(c, acc, units, nct, ahead=None):
    """Chain the units (``_issue``: (weight operand, K of the chunk, ``act``)) onto
    the accumulators ``acc`` [column tile] through the WMMA's C operand, in order:
    ``base.mma_units`` for FP8 units. The operands of the next steps (``ahead``: those of the
    first ones, ``_chain_ahead``) are loaded while a WMMA runs, and none further ahead: a load
    follows a pinned use of the accumulator the WMMA before left (left alone, LLVM issues the
    LDS loads of the whole chain early and spills weights for the registers). Control flow
    around it must be wave-uniform (a WMMA needs every lane)."""
    acc = list(acc)
    steps = _chain_steps(units, nct)
    ops = list(_chain_ahead(c, units, nct) if ahead is None else ahead)
    for i in range_constexpr(len(steps)):
        w, _, _, ct = steps[i]
        _pin(acc[ct])
        n = len(ops)
        if const_expr(n < len(steps)):
            ops.append(_act_operand(c, steps[n][2], steps[n][1], steps[n][3]))
        b = ops[i]
        a = fx.Vector.from_elements(
            [fx.Vector(w[q])[e] for q in range(4) for e in range(4)], fx.Int32
        )
        acc[ct] = fx.Vector(
            rocdl.wmma_f32_16x16x128_fp8_fp8(
                T.vec(ACC, T.f32), a, b, acc[ct], reuseA=False, reuseB=False
            )
        )
    return acc


def _wave_words(c, word, n):
    """The ``n`` wave-uniform LDS words from ``word`` (Int32 bits) without 32 lanes
    on one LDS bank: lane l loads the n words below ``word - l * step`` (whatever
    they hold; a lane-masked load would be turned back into a load by every lane),
    and the wave takes lane 0's."""
    step = -(-n // 4) * 4
    return [uniform(fx.ptr_load(c.xi + (word + i - c.lane * step))) for i in range(n)]


def _gate(c, x, pair, who):
    """The lanes ``who`` wait for pair ``pair`` of the mailbox ``x`` (guarded, as a
    poll). The other lanes' loads are out of the descriptor's range: zeros, no
    traffic. (No lane-masked branch around the wait: the loads that follow one
    would run in waterfall loops.)"""
    r = rsrc(x, MASK_OOB)
    off = who.select(fx.Int32(pair) * 2, fx.Int32(MASK_OOB // 4))
    tag = c.tag

    def load():
        return fx.Vector(
            bo.buffer_load(r, off, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV)
        )

    _spin(load, lambda v: who & (v[1] != tag))


def _row_scales(c, sa, rl, on, n_rg):
    """The 8 F32 row scales of this lane's weight rows ``16 rl + 8 h ..`` (a tile's
    last relay wave: the rows its accumulator VGPRs hold). ``on`` false: no traffic."""
    r = c.rsrc_if(sa, on, n_rg * 16 * 4)
    w = on.select(rl * 16 + c.h * 8, fx.Int32(0))
    lo = fx.Vector(bo.buffer_load(r, w, vec_width=4, dtype=T.f32))
    hi = fx.Vector(bo.buffer_load(r, w + 4, vec_width=4, dtype=T.f32))
    return [lo[e] for e in range(4)] + [hi[e] for e in range(4)]


def _issue(c, wa, rl, live, n_rg, K, ks, part, act, cm):
    """This wave's K part of row tile ``rl`` of the FP8 weight at ``wa``: K / 128 / ks
    chunks, 4 nontemporal ``b128`` loads each off one address register, all in
    flight at once. ``live`` false: an empty descriptor (zeros, no traffic)."""
    cpw = K // CHUNK // ks
    assert K % (CHUNK * ks) == 0 and cpw * 4 <= 48, (K, ks)
    rw = c.rsrc_if(wa, live, n_rg * 16 * K)
    k0 = fx.min(part, fx.Int32(ks - 1)) * cpw
    base = tile_base(c, "f8", live.select(rl, fx.Int32(0)), K, k0)
    return [
        (unit_f8(c, rw, None, j, K, None, cm=cm, base=base).w, (k0 + j) * CHUNK, act)
        for j in range(cpw)
    ]


def _exchange(c, slot, nct, ks=1, part=0):
    """LDS words of this lane's accumulators (8 f32 a column tile) of tile slot
    ``slot`` (K part ``part`` of ``ks`` when the parts are kept apart): a relay's
    waves use the same words one after the other."""
    return [
        c.M.RED + (((slot * ks + part) * nct + ct) * WAVE + c.lane) * ACC
        for ct in range(nct)
    ]


@flyc.jit
def _relay(c, ks, part, units, ex):
    """Chain this wave's units onto the accumulator of the tile's wave ``part - 1``
    and hand the result to wave ``part + 1``; returns the accumulators (the tile's
    result in its wave ``ks - 1``). Every wave of the CTA passes ``ks - 1`` LDS
    barriers: ``part`` of them before its WMMAs (barrier k + 1 opens once every wave
    of part k has stored), the rest after. A wave with ``part >= ks`` has no role: it
    multiplies the zeros of its empty descriptor and waits."""
    nct = len(ex)
    ahead = _chain_ahead(c, units, nct)  # the activation rows are staged already
    for k in range_constexpr(ks - 1):
        if part > k:
            c.barrier()
    _fence()
    acc = []
    for ct in range_constexpr(nct):
        cin = fx.Vector(fx.ptr_load(c.xs + ex[ct], result_type=c.v8f))
        acc.append(
            fx.Vector.from_elements(
                [(part > 0).select(cin[e], fx.Float32(0.0)) for e in range(ACC)],
                fx.Float32,
            )
        )
    acc = _chain(c, acc, units, nct, ahead)
    if part < ks - 1:
        for ct in range_constexpr(nct):
            fx.ptr_store(acc[ct], c.xs + ex[ct])
    for k in range_constexpr(ks - 1):
        if part < ks - 1 - k:
            c.barrier()
    return acc


@flyc.jit
def _gather(c, sk, mine, acc, own, exs):
    """aiter's K parts of a tile, each chained apart: the wave that ends a part's
    chain (``mine``) stores its accumulators (``own``); one LDS barrier; back all
    ``sk`` parts' accumulators (``exs[p]``), in K order."""
    nct = len(own)
    if mine:
        for ct in range_constexpr(nct):
            fx.ptr_store(acc[ct], c.xs + own[ct])
    c.barrier()
    _fence()
    return [
        [
            fx.Vector(fx.ptr_load(c.xs + exs[p][ct], result_type=c.v8f))
            for ct in range(nct)
        ]
        for p in range(sk)
    ]


def _kparts(c, sk, ks, slot, part, units, relay=True):
    """The tile's accumulators as the list of its ``sk`` K parts (``sk``: aiter's
    split_k of the shape). Wave ``part`` of the tile's ``ks`` holds K piece ``part``;
    ``ks / sk`` consecutive waves hold one of aiter's parts. With ``relay`` they
    relay its chain (aiter's bits by construction). Without, every wave chains its
    piece from zero and the pieces of a part are added in K order: the same bits
    whenever those partial sums are exact in fp32 (``test_stage_proj.py`` counts the
    outputs that differ), and no wave waits for another's chain.
    ``_kbarriers(sk, ks, relay)`` LDS barriers, for every wave of the CTA."""
    assert ks % sk == 0, (ks, sk)
    kr = ks // sk
    nct = c.NCT
    if kr > 1 and not relay:
        exs = [_exchange(c, slot, nct, ks, p) for p in range(ks)]
        acc = _chain(c, c.zero_acc(nct), units, nct)
        pieces = _gather(c, ks, part >= 0, acc, _exchange(c, slot, nct, ks, part), exs)
        out = []
        for ap in range(sk):
            tot = pieces[ap * kr]
            for j in range(1, kr):
                nxt = pieces[ap * kr + j]
                tot = [
                    fx.Vector.from_elements(
                        [tot[ct][e] + nxt[ct][e] for e in range(ACC)], fx.Float32
                    )
                    for ct in range(nct)
                ]
            out.append(tot)
        return out
    own = _exchange(c, slot, nct, sk, part // kr)
    if kr == 1:
        acc = _chain(c, c.zero_acc(nct), units, nct)
    else:
        acc = _relay(c, kr, part % kr, units, own)
    if sk == 1:
        return [acc]
    exs = [_exchange(c, slot, nct, sk, p) for p in range(sk)]
    return _gather(c, sk, part % kr == kr - 1, acc, own, exs)


def _kbarriers(sk, ks, relay=True):
    if ks > sk and not relay:
        return 1
    return ks // sk - 1 + (1 if sk > 1 else 0)


def aiter_sk(stage: str, S: int) -> int:
    """The split_k of the kernel ``aiter.gemm_a8w8_bpreshuffle`` runs on MI455 (256
    CUs) for a stage's GEMM with M = S rows (``harness.aiter_split_k(M, N, K)`` on
    the device; the stage tests check this table against it): the untuned fallback
    (split_k 1) for N = 16512, 13312 and 640 with K = 2560; aiter's tuned rows of
    [2560, 6144] split K in 4 up to M = 16 and in 8 at M = 32."""
    assert stage in ("in_proj", "qsa_proj", "out_proj"), stage
    if stage == "out_proj":
        return 4 if S <= 16 else 8
    return 1


def _scaled(c, parts, wsc, ct):
    """The 8 dequantized outputs of this lane for column tile ``ct`` (row 8 h + v of
    token m + 16 ct): the sum over the K parts, in K order, of ``(acc * w_scale) *
    x_scale`` in fp32: aiter's epilogue (one part: the sk)."""
    # the lane's own row slot; slots >= S are not published
    xs = fx.ptr_load(c.xs + (c.M.ASC + c.m + 16 * ct))
    out = []
    for v in range(ACC):
        tot = (parts[0][ct][v] * wsc[v]) * xs
        for p in parts[1:]:
            tot = tot + (p[ct][v] * wsc[v]) * xs
        out.append(tot)
    return out


@flyc.jit
def _put_pairs2(c, mbx, i, w0, w1, on):
    """Pairs ``i`` and ``i + 1`` of the mailbox at ``mbx`` := (w0, tag), (w1, tag):
    one 16-byte device-scope store a lane. ``on``: the lanes that store; at most
    2 S lanes of a wave do, so whole-wave instructions stay under 256 B up to 7 rows
    and above they go out a lane half at a time."""
    data = fx.Vector.from_elements(
        [w0.bitcast(fx.Int32), c.tag, w1.bitcast(fx.Int32), c.tag], fx.Int32
    )
    r = rsrc(mbx)
    if const_expr(2 * min(c.S, 16) * 16 < 256):
        if on:
            bo.buffer_store(data, r, i * 2, cache_modifier=CM_DEV)
    else:
        if on & c.half0:
            bo.buffer_store(data, r, i * 2, cache_modifier=CM_DEV)
        if on & c.half1:
            bo.buffer_store(data, r, i * 2, cache_modifier=CM_DEV)


@flyc.jit
def _emit_pairs(c, parts, wsc, on, mbx, row_pairs, rg):
    """A tile's last wave publishes the tile: lane (m, h) the 4 bf16 pairs of rows
    ``16 rg + 8 h ..`` of token ``m + 16 ct`` -> pairs ``t * row_pairs + 8 rg + 4 h +
    k`` of the mailbox at ``mbx``, two pairs a store. ``on`` (wave-uniform): this
    wave emits."""
    for ct in range_constexpr(c.NCT):
        t = c.m + 16 * ct
        val = _scaled(c, parts, wsc, ct)
        i = t * row_pairs + rg * 8 + c.h * 4
        ok = on & (t < c.S)
        for k in range_constexpr(ACC // 4):
            _put_pairs2(
                c,
                mbx,
                i + 2 * k,
                bf16_pair(val[4 * k], val[4 * k + 1]),
                bf16_pair(val[4 * k + 2], val[4 * k + 3]),
                ok,
            )


class _Lazy:
    """``x[t]`` := ``make(t)``, evaluated at every use."""

    def __init__(self, make):
        self.make = make

    def __getitem__(self, t):
        return self.make(t)


NB_STAGE = 3  # LDS barriers of ``_stage_cols``
STAGE_BATCH = 24  # poll specs a batch of a staging wave (it holds no weights)
STAGE_HOLD = 64  # specs whose words (2 VGPRs each) may wait in registers for the scales
# out_proj's: with more it takes the scales from the producers' partials, in one pass
OUT_HOLD = 40


@flyc.jit
def _stage_cols(c, x, K, sw, nsw, five, act, amx, parts):
    """The staging waves of a GEMM (the CTA's waves without weights: their polls
    return as the activation lands, not behind weight loads): LDS FP8 rows [S][K] at
    ``act`` = (word offset, row stride) := SGLang's per-token dynamic FP8
    quantization of the bf16 mailbox rows ``x`` [S][K], bit-identical to
    ``per_token_group_quant_fp8(x, group_size=K)``; ASC[t] = max(amax, 1e-10) / 448,
    AINV[t] = 1 / ASC[t] in the LDS tail.

    Staging wave ``sw`` of ``nsw``. A thread takes a few 4-element columns of
    **every** row (a row is a constant offset from the thread's column, and the
    thread holds a row's items together), the rows' K / 4 columns dealt exactly:

    * ``nsw`` an int that divides K / 128: thread i the columns ``i + 32 nsw j``;
    * K = 2560 with 8 staging waves, or 6 under the CTA-uniform ``five``: the
      first 4 (2) waves take 3 (4) columns a thread, the others 2 (3).

    ``amx`` None: pass 1 reduces the thread's max |x| of each row (a wave max a row
    -> LDS), one thread a row takes the row's maximum and sets the scales, pass 2
    quantizes (no clamp: |x| <= amax, and the convert rounds up to 464 down to 448)
    from the words in registers when they fit (``STAGE_HOLD``), else from a second
    poll (they have landed). ``amx``: the producers' max |x| partials (f32 pairs ``t
    * parts + j``, j < ``parts``): the scales from them, then one pass.

    Before its first poll a wave waits at the gate (``GATE_LANES``; module
    docstring). ``NB_STAGE`` LDS barriers, the last one after the rows are stored."""
    S = c.S
    nq = K // 4  # 4-element columns a row
    known = amx is not None
    assert WAVES * S <= LY.BSUM_WORDS, S
    act_off, stride = act
    bsi = fx.recast_iter(fx.Int32, c.xs + c.M.BSUM)
    sidx = sw * WAVE + c.lane
    # rounds: (column round j, the wave-uniform "this wave has it" or None = all)
    if const_expr(isinstance(nsw, int)):
        assert five is None and nq % (nsw * WAVE) == 0, (K, nsw)
        colbase, colstep = sidx, nsw * WAVE
        rounds, more = [(j, None) for j in range(nq // (nsw * WAVE))], []
    else:
        assert K == HIDDEN, K
        nhi = five.select(fx.Int32(2), fx.Int32(4))  # waves with one more column
        nlo = five.select(fx.Int32(3), fx.Int32(2))  # columns of the others
        hi = sw < nhi
        colstep = hi.select(nhi, nsw - nhi) * WAVE
        colbase = hi.select(sidx, sidx + nhi * nlo * WAVE)
        rounds, more = [(0, None), (1, None), (2, five | hi)], [(3, hi)]
    hold = not known and S * (len(rounds) + len(more)) <= STAGE_HOLD

    # every batch of a pass takes its own opaque copy of the thread's column
    # (``pc``): the addresses of one batch are not kept in registers for the next
    def items(rs):
        return [(j, ok, t) for j, ok in rs for t in range(S)]

    def poll(pc, its):
        specs = []
        for i in range_constexpr(len(its)):
            j, ok, t = its[i]
            spec = (x, t * (K // 2) + (pc + j * colstep) * 2, 2)
            specs.append(spec if ok is None else spec + (ok,))
        return c.poll(specs, batch=STAGE_BATCH)

    def pass1(rs, mt, first):
        """Poll the rounds ``rs`` of every row in batches; ``mt``: the thread's max
        |x| a row so far, of the words' low and of their high halves (bf16
        magnitudes; a masked-off spec's words are 0). -> (the words, the new
        ``mt``)."""
        its = items(rs)
        kept = []
        mt = list(mt)
        for b0 in range_constexpr(0, len(its), STAGE_BATCH):
            part = its[b0 : b0 + STAGE_BATCH]
            got = poll(fresh(colbase), part)
            if const_expr(first and b0 == 0):
                _mark(c, TL_POLLED, sidx == 0)
            for i in range_constexpr(len(part)):
                t = part[i][2]
                for w in got[i]:
                    mt[t] = _pk_max_u16(mt[t], w & BF16_MAGS)
            kept += got
        return kept, mt

    def quant(pc, j, t, w, inv):
        lo0, hi0 = bf2_f32(w[0])
        lo1, hi1 = bf2_f32(w[1])
        # two packed multiplies (v_pk_mul_f32)
        iv = fx.Vector.from_elements([inv[t], inv[t]], fx.Float32)
        p0 = fx.Vector.from_elements([lo0, hi0], fx.Float32) * iv
        p1 = fx.Vector.from_elements([lo1, hi1], fx.Float32) * iv
        v = [p0[0], p0[1], p1[0], p1[1]]
        if const_expr(known):  # a producer's partial is not trusted to bound |x|
            v = [clamp448(e) for e in v]
        fx.ptr_store(fp8_pack4(*v), c.xi + (act_off + t * stride + pc + j * colstep))

    def pass2(rs, kept, inv):
        its = items(rs)
        for b0 in range_constexpr(0, len(its), STAGE_BATCH):
            part = its[b0 : b0 + STAGE_BATCH]
            pc = fresh(colbase)
            got = kept[b0 : b0 + STAGE_BATCH] if hold else poll(pc, part)
            for i in range_constexpr(len(part)):
                j, ok, t = part[i]
                if const_expr(ok is None):
                    quant(pc, j, t, got[i], inv)
                else:
                    if ok:  # wave-uniform
                        quant(pc, j, t, got[i], inv)

    if const_expr(GATE_LANES > 0):
        # ---- the gate: a few lanes wait for a sample pair each. A CTA's samples
        # are spread over the rows and over a row's pairs (a producer's slice is a
        # run of pairs of a row) and shifted from CTA to CTA
        every = WAVE // GATE_LANES
        ns = (nsw if isinstance(nsw, int) else IP_SLOTS) * GATE_LANES
        step = (K // 2) // ns
        g = sw * GATE_LANES + c.lane // every
        pair = ((g + c.bid) % ns) * step + (c.bid * 7) % step
        _gate(c, x, (g % S) * (K // 2) + pair, c.lane % every == 0)
        _mark(c, TL_GATE, sidx == 0)
    got, gx = [], []
    pp = -(-parts // WAVE) * WAVE  # a row's partials in whole waves
    if const_expr(known):
        # ---- the scales from the producers' partials: thread q takes partial
        # q % pp of row q // pp (a wave's 32 lie in one row)
        assert isinstance(nsw, int), nsw
        tot = S * pp
        assert tot // WAVE <= LY.BSUM_WORDS, (S, parts)
        specs = []
        for i in range_constexpr(-(-tot // (nsw * WAVE))):
            q = sidx + i * (nsw * WAVE)
            t, j = fx.min(q // pp, S - 1), q % pp
            specs.append(
                (amx, t * parts + fx.min(j, parts - 1), 1, (q < tot) & (j < parts))
            )
        am_ = c.poll(specs, batch=STAGE_BATCH)
        _mark(c, TL_POLLED, sidx == 0)
        for i in range_constexpr(len(specs)):
            m = wave_umax(am_[i][0])  # non-negative fp32 order as integers
            if (c.lane == 0) & (sidx + i * (nsw * WAVE) < tot):
                fx.ptr_store(m, bsi + (sw + i * nsw))
    else:
        got, mt = pass1(rounds, [fx.Int32(0)] * S, True)
        if const_expr(len(more) > 0):
            gx = [[fx.Int32(0), fx.Int32(0)] for _ in range(S * len(more))]
            if five:
                gx, mt = pass1(more, mt, False)
        for t in range_constexpr(S):
            # the larger half, as fp32 bits of the bf16 magnitude
            m = fx.max(mt[t] & 0xFFFF, (mt[t] >> 16) & 0xFFFF)
            m = wave_umax(m) << 16
            if c.lane == 0:
                fx.ptr_store(m, bsi + (t * WAVES + sw))
    _mark(c, TL_AMAX, sidx == 0)
    c.barrier()
    if sw == 0:  # one wave sets the rows' scales, a thread a row
        if c.lane < S:
            am = fx.Int32(0)
            if const_expr(known):
                npr = pp // WAVE  # wave partials a row
                for k in range_constexpr(npr):
                    am = fx.max(am, fx.ptr_load(bsi + (c.lane * npr + k)))
            else:
                for h in range_constexpr(WAVES // 4):
                    w4 = fx.Vector(
                        fx.ptr_load(bsi + (c.lane * WAVES + 4 * h), result_type=c.v4i)
                    )
                    for e in range_constexpr(4):
                        am = fx.max(am, fx.Int32(_pick(nsw > 4 * h + e, w4[e], 0)))
            scale, inv1 = fp8_scale(am.bitcast(fx.Float32))
            fx.ptr_store(scale, c.xs + (c.M.ASC + c.lane))
            fx.ptr_store(inv1, c.xs + (c.M.AINV + c.lane))
    c.barrier()
    _mark(c, TL_SCALED, sidx == 0)
    if const_expr(S <= 16):
        inv = [e.bitcast(fx.Float32) for e in _wave_words(c, c.M.AINV, S)]
    else:  # loaded where used: 32 more registers would spill
        inv = _Lazy(lambda t: _wave_words(c, c.M.AINV + t, 1)[0].bitcast(fx.Float32))
    pass2(rounds, got, inv)
    if const_expr(len(more) > 0):
        if five:
            pass2(more, gx, inv)
    _mark(c, TL_QUANT, sidx == 0)
    c.barrier()


@flyc.jit
def _tile_wave(
    c, sk, relay, ks, slot, part, rg, live, wa, sa, rl, n_rg, act, mbx, row_pairs, nb
):
    """A tile wave of a K = 2560 GEMM: its K half of the tile in flight, then the
    staging waves' ``nb`` barriers, the K sk, and (the tile's last wave) the outputs."""
    last = live & (part == ks - 1)
    # the epilogue's row scales first: loads return in issue order
    wsc = _row_scales(c, sa, rl, last, n_rg)
    units = _issue(c, wa, rl, live, n_rg, HIDDEN, ks, part, act, CM_NT)
    _mark(c, TL_ISSUED)
    if const_expr(PROBE_LANDED and TL_DETAIL and c.timeline is not None):
        rocdl.s_wait_loadcnt(0)
        _mark(c, TL_LANDED, c.lane == 0)
    for _ in range_constexpr(nb):
        c.barrier()
    _mark(c, TL_STAGED)
    parts = _kparts(c, sk, ks, slot, part, units, relay)
    # the CTA's last read of the staged rows: the next stage's work area aliases them, and
    # a wave without a tile would write there while this one still multiplies
    c.barrier()
    _mark(c, TL_RELAYED)
    who = (slot == 0) & (part == ks - 1) & (c.lane == 0)
    _mark(c, TL_CHAINED, who)
    _emit_pairs(c, parts, wsc, last, mbx, row_pairs, rg)
    _mark(c, TL_PUT, who)
    _mark(c, TL_EMITTED)


@flyc.jit
def _gemm_rows(c, x, seg, slot_tile, five, mbx, row_pairs, sk, relay):
    """The K = 2560 row-tile GEMM of in_proj / qsa_proj. Wave ``w``: slot ``w % 8``,
    K half ``w // 8``. Slots 0 .. 3 (and 4 on a CTA with a fifth tile: the CTA-uniform
    ``five``) are tile slots: their two waves hold the tile's weights and relay it.
    The other waves stage the activation. ``seg(rg)`` -> (weight address, scale
    address, tile in that weight, tiles of the descriptor); ``slot_tile(slot)`` ->
    (row tile, live): a dead tile slot reads zeros without traffic. ``x`` is ``a.mixx``:
    bf16, or with ``layout.mixx_codes`` FP8 codes."""
    codes = LY.mixx_codes(c.key)
    ks = IP_KS
    slot = c.wave % IP_SLOTS
    part = c.wave // IP_SLOTS
    n0 = five.select(fx.Int32(5), fx.Int32(4))  # tile slots of this CTA
    act = (c.M.ACT, LY.act_stride8(HIDDEN))
    if slot < n0:
        rg, live = slot_tile(slot)
        wa, sa, rl, n_rg = seg(rg)
        _tile_wave(
            c,
            sk,
            relay,
            ks,
            slot,
            part,
            rg,
            live,
            wa,
            sa,
            rl,
            n_rg,
            act,
            mbx,
            row_pairs,
            1 if codes else NB_STAGE,
        )
    else:
        sw = (slot - n0) + (IP_SLOTS - n0) * part
        if const_expr(codes):
            _stage_codes(
                c, x, LY.MIXX_CODES, LY.mixx_code, partial(LY.mixx_scale, c.S), sw, None, act, five
            )  # fmt: skip
        else:
            _stage_cols(c, x, HIDDEN, sw, 2 * (IP_SLOTS - n0), five, act, None, 0)
        for _ in range_constexpr(
            _kbarriers(sk, ks, relay) + 1
        ):  # + 1: _tile_wave's last
            c.barrier()


def _code_rounds(S, row_codes, nsw, five):
    """How ``_stage_codes`` deals the two-pair loads of [S] rows x [row_codes] pairs to its
    threads -> (rounds, rounds that only a CTA with ``five`` has, at): ``at(pc, rounds)`` =
    [(ok, row, first pair of the row)] of thread ``pc``, ok None: every thread has it.

    * ``nsw`` staging waves that divide a row: thread i takes the loads i + 32 nsw j of
      every row;
    * else 8 staging waves, or 6 under the CTA-uniform ``five``, which do not: thread i
      takes loads i + 256 j (192 j) of the rows laid end to end, so every thread has as
      many, give or take one. After 5 rounds it is at the same pairs, 4 (3) rows further."""
    cols = row_codes // 2
    if five is None:
        nthr = nsw * WAVE
        assert row_codes == 2 * nthr * (cols // nthr), (row_codes, nsw)
        its = [(j, t) for j in range(cols // nthr) for t in range(S)]
        return its, [], lambda pc, js: [(None, t, (pc + j * nthr) * 2) for j, t in js]
    many, few = IP_SLOTS * WAVE, (IP_SLOTS - 2) * WAVE  # threads
    period, total = 5, S * cols
    assert nsw is None and period * many == 4 * cols and period * few == 3 * cols
    n, n5 = -(-total // many), -(-total // few)

    def at(pc, js):
        nthr = five.select(fx.Int32(few), fx.Int32(many))
        rows = five.select(fx.Int32(3), fx.Int32(4))
        own = {}
        for k in sorted({j % period for j in js}):
            q = pc + k * nthr
            t = q // cols
            own[k] = (t, (q - t * cols) * 2)
        out = []
        for j in js:
            t, i = own[j % period]
            t = t + (j // period) * rows
            all_have = (j + 1) * (many if j < n else few) <= total
            out.append((None if all_have else t < S, t, i))
        return out

    return list(range(n)), list(range(n, n5)), at


@flyc.jit
def _stage_codes(c, x, row_codes, code, scale, sw, nsw, act, five=None):
    """The staging waves of a GEMM whose activation arrives quantized (``layout.og_codes``,
    ``layout.mixx_codes``): the FP8 rows of the mailbox ``x`` -> the LDS rows ``act``, and the
    rows' scales -> ASC. Pair ``code(t, i)`` holds the four codes of dword i of row t, ``i <
    row_codes``; pair ``scale(t)`` its scale. Nothing is computed, so there is one LDS
    barrier, at the end, and the waves with the weights wait for that one only.

    Staging wave ``sw`` of ``nsw`` (or 8 / 6 under ``five``: ``_code_rounds``), two pairs a
    load.

    **What is read twice.** All CTAs read all rows, 21 .. 31 MB at S = 16: 2 .. 3 us of the
    L2's bandwidth, so reading them again costs as much as the codes save. Therefore

    * a wave first waits, with a pair a lane, for ``GATE_LANES`` samples of the codes, evenly
      over the rows (requests and QSA rounds finish apart; a row's codes appear together,
      once its max is known). The first wave's other lanes take the rows' scales in the same
      poll. Only that wave does: the scales are one cache line, which every CTA reads;
    * it then loads again only the pairs that were missing (``_poll_wave``). ``c.poll`` loads
      a thread's whole batch again for one late pair.

    A staging wave publishes nothing and the CTA's barrier needs every scale and every code
    in any case, so the order of these waits cannot deadlock."""
    S = c.S
    act_off, stride = act
    rounds, more, at = _code_rounds(S, row_codes, nsw, five)
    assert S <= WAVE - GATE_LANES and act_off % 2 == 0 and stride % 2 == 0, act
    sidx = sw * WAVE + c.lane
    row = c.lane  # whose scale the thread takes
    if const_expr(GATE_LANES > 0):
        every = WAVE // GATE_LANES
        k = c.lane // every
        sample = c.lane % every == 0
        row = c.lane - k - 1  # (of the lanes without a sample: 0, 1, ..)
        ns = (IP_SLOTS if nsw is None else nsw) * GATE_LANES
        step = row_codes // ns
        i = ((sw * GATE_LANES + k + c.bid) % ns) * step + (c.bid * 7) % step
        pair = sample.select(
            code((k * S // GATE_LANES + sw) % S, i), scale(fx.min(row, S - 1))
        )
        mine = ~sample & (sidx < WAVE) & (row < S)
        got = c.poll([(x, pair, 1, sample | mine)])[0][0]
    else:
        mine = sidx < S
        got = c.poll([(x, scale(fx.min(row, S - 1)), 1, mine)])[0][0]
    if mine:
        fx.ptr_store(got.bitcast(fx.Float32), c.xs + (c.M.ASC + row))
    _mark(c, TL_GATE, sidx == 0)

    def take(js, first):
        """The loads of the rounds ``js`` -> LDS."""
        for b0 in range_constexpr(0, len(js), STAGE_BATCH):
            its = at(fresh(sidx), js[b0 : b0 + STAGE_BATCH])
            # (``_poll_wave``: the last one is a load that every lane has)
            its = sorted(its, key=lambda it: it[0] is None)
            specs = []
            for ok, t, i in its:
                spec = (x, code(t, i), 2)
                specs.append(spec if ok is None else spec + (ok,))
            got = _poll_wave(c, specs)
            if const_expr(first and b0 == 0):
                _mark(c, TL_POLLED, sidx == 0)
            for k in range_constexpr(len(its)):
                ok, t, i = its[k]
                pair = fx.Vector.from_elements(got[k], fx.Int32)
                word = c.xi + (act_off + t * stride + i)
                if const_expr(ok is None):
                    fx.ptr_store(pair, word)
                else:
                    if ok:
                        fx.ptr_store(pair, word)

    take(rounds, True)
    if const_expr(len(more) > 0):
        if five:
            take(more, False)
    _mark(c, TL_QUANT, sidx == 0)
    c.barrier()


# ====================================================================== in_proj
def stage_in_proj(c, layer, place="hv", sk=None, relay=True, late=None):
    """``ip`` [S][16480] := W8A8(packed in_proj, ``a.mixx``) (module docstring).
    ``place``: which tiles a die computes ("hv" / "kh" / "bid"). ``sk``: the K parts
    summed apart (default: aiter's, ``aiter_sk``). ``relay=False``: the waves of a
    part chain apart (``_kparts``).

    ``late`` = (die, [(first die-local slot, CTAs, tiles), ..]): the CTAs of that
    die which enter the stage late, because the stage before keeps them busy (the
    mixer's site runs on one die: its down tasks end before ``a.mixx`` exists, its
    up tasks publish it), and how many tiles each of them takes; their weights are
    not in flight before. The die's other CTAs take 5 tiles, and the die computes
    only what it then has room for: the other die (5 tiles a CTA) takes the rest
    (``_ip_split``; at most 640 tiles a die)."""
    sk = aiter_sk("in_proj", c.S) if sk is None else sk
    assert place in IP_PLACES, place
    late = _ip_late(late)
    wa, sa = c.ptr(layer, LY.P_IP), c.ptr(layer, LY.P_IP_S)
    if place == "bid":
        assert late is None, "late CTAs need a die-aware placement"
        five = c.bid < LY.IP_RG - IP_BA0
    else:
        j0, n, total = _ip_die_share(
            c.dslot % LY.DIE_CTAS, c.dslot // LY.DIE_CTAS, late
        )
        five = (n == 5) & (j0 + 4 < total)
    _gemm_rows(
        c,
        c.mb(layer, "a.mixx"),
        lambda rg: (wa, sa, rg, LY.IP_PACKED_RG),
        lambda slot: _ip_slot_tile(c.bid, c.dslot, slot, place, late),
        five,
        c.mb(layer, "ip"),
        LY.IP_ROWS // 2,
        sk,
        relay,
    )


# ====================================================================== qsa_proj
def stage_qsa_proj(
    c, layer, index=True, idx_die=1, idx_s0=QP_IDX_S0, sk=None, relay=True
):
    """``qp`` [S][13952] := W8A8 of SGLang's ``qkv_proj`` (rows 0 .. 13311: 24 x
    [q (256) | gate (256)], k (512), v (512)) and, with ``index``,
    ``indexer.index_qk_proj`` (rows 13312 ..: index q 4 x 128, index k 128) with
    ``a.mixx``: the same activation codes for both, as SGLang's two quantizations of
    the same rows give. ``index=False`` (an MTP draft decode that reuses the draft
    extend's selection): the qkv rows only.

    The 40 index tiles are what the layer's critical chain waits for (prep -> scores
    -> top-512 -> attention): each is one of the four tiles of a CTA of die
    ``idx_die`` (die-local slots ``idx_s0 ..``): the die of the prep stage's index
    tasks, and CTAs the stage before leaves idle."""
    w0, s0 = c.ptr(layer, LY.P_IP), c.ptr(layer, LY.P_IP_S)
    n0 = LY.QP_RG_QKV

    def seg(rg):
        if not index:
            return w0, s0, rg, n0
        w1, s1 = c.ptr(layer, LY.P_IP2), c.ptr(layer, LY.P_IP2_S)
        lo = rg < n0
        # both descriptors get the larger weight's size: a tile index is below its
        # own weight's tile count
        return lo.select(w0, w1), lo.select(s0, s1), lo.select(rg, rg - n0), n0

    _gemm_rows(
        c,
        c.mb(layer, "a.mixx"),
        seg,
        lambda slot: _qp_slot_tile(c.bid, c.dslot, slot, index, idx_die, idx_s0),
        c.bid < 0,  # no CTA has a fifth tile
        c.mb(layer, "qp"),
        LY.QP_ROWS // 2,
        aiter_sk("qsa_proj", c.S) if sk is None else sk,
        relay,
    )


# ====================================================================== out_proj + combine
def _add(a, b):
    return a + b


COMBINE_GATE_SLOT = LY.MIX_KSPLIT - 1  # ``injp`` slot of the mixer's combine gate


def _combine_fetch(c, layer, hc, src, rg, sw, nsw):
    """The combine's inputs, polled by the staging waves before the GEMM's result
    exists (they do not depend on it): thread q = (row t, branch b, row pair p) of
    the tile takes its residual word and the combine gate ``2 sigmoid(logit / HC)``
    the site's mixer publishes (package S1: f32 pair ``(9 S + t) * 4 + b`` of
    ``injp``). -> [(ok, t, b, p, pair word index, residual pair word, gate)], an
    entry a round of the ``32 nsw`` staging threads."""
    S = c.S
    nq = 32 * S
    nthr = nsw * WAVE
    sidx = sw * WAVE + c.lane
    injp = c.mb(layer, hc + ".injp")
    out = []
    for i in range((nq + nthr - 1) // nthr):
        q = sidx + i * nthr
        ok = q < nq
        qc = fx.min(q, nq - 1)
        t = qc // 32
        b = (qc % 32) // 8
        p = qc % 8
        word = (b * HIDDEN + rg * 16 + p * 2) // 2
        gspec = (injp, (COMBINE_GATE_SLOT * S + t) * HC + b, 1, ok)
        if src[0] == "mb":
            got = c.poll([(src[1], t * (HC_DIM // 2) + word, 1, ok), gspec])
            hw, gate = got[0][0], got[1][0].bitcast(fx.Float32)
        else:
            gate = c.poll([gspec])[0][0].bitcast(fx.Float32)
            hw = h_words(c, src, t, [word])[0]
        out.append((ok, t, b, p, word, hw, gate))
    return out


def _pair_scales(c, sa, rg, p):
    """The fp32 row scales of rows ``16 rg + 2 p`` and ``+ 1`` of the out_proj
    weight (its scale vector at ``sa``): a thread's row pair is the same in every
    round of the combine, so it loads them once, before the activation arrives."""
    w = fx.Vector(
        bo.buffer_load(
            rsrc(sa, LY.OUT_RG * 16 * 4), rg * 16 + p * 2, vec_width=2, dtype=T.f32
        )
    )
    return w[0], w[1]


def _tile_y(c, sk, npiece, wsc, t, p):
    """(y[t][16 rg + 2 p], y[.. + 1]): the two bf16 values aiter's GEMM returns for
    row ``t`` of the tile, as fp32, from the accumulators its weight waves left in
    the LDS (``_parts_store``: K piece P of ``npiece`` at exchange slot P; lane
    (m, h) of a piece holds rows 8 h .. 8 h + 7 of token m): the pieces of a part
    added in K order, then aiter's epilogue ``bf16(sum over the parts, in K order,
    of (acc * w_scale) * x_scale)``. ``wsc``: ``_pair_scales``."""
    nct = c.NCT
    lane = (p // 4) * 16 + t % 16
    xs = fx.ptr_load(c.xs + (c.M.ASC + t))
    per = npiece // sk
    tot = [None, None]
    for part in range(sk):
        acc = [None, None]
        for j in range(per):
            word = (
                c.M.RED
                + (((part * per + j) * nct + t // 16) * WAVE + lane) * ACC
                + (p * 2) % 8
            )
            for e in range(2):
                v = fx.ptr_load(c.xs + (word + e))
                acc[e] = v if acc[e] is None else acc[e] + v
        for e in range(2):
            term = (acc[e] * wsc[e]) * xs
            tot[e] = term if tot[e] is None else tot[e] + term
    return bf16_round(tot[0]), bf16_round(tot[1])


@flyc.jit
def _combine_apply(c, pre, y_of, dst, dst_ssq, rg):
    """h1[t, b * 2560 + 16 rg + r] := bf16(fma(gate[t, b], y[t, 16 rg + r], H)) and
    the sum-of-squares partial ``rg`` of (t, b); ``y_of(p, t)``: the tile's bf16
    values (``_tile_y``). (Package S1's ``combine_rows`` math and thread map, with
    the polls moved ahead of the GEMM: ``_combine_fetch``.)"""
    for i in range_constexpr(len(pre)):
        ok, t, b, p, word, hw, gate = pre[i]
        h0, h1 = bf2_f32(hw)
        v0, v1 = y_of(p, t)
        # SGLang's combine kernel contracts the multiply-add (hipcc), on the bf16
        # block output: bf16(fma(gate, y, h)), as S1's ``combine_rows``
        o0 = bf16_round(fmath.fma(gate, v0, h0))
        o1 = bf16_round(fmath.fma(gate, v1, h1))
        ss = o0 * o0 + o1 * o1
        ss = xred(xred(xred(ss, 4, _add), 2, _add), 1, _add)
        if ok:
            c.put_bf(dst, t * (HC_DIM // 2) + word, o0, o1)
            if p == 0:
                c.put(dst_ssq, (t * HC + b) * LY.NPART + rg, ss, split=False)


@flyc.jit
def _parts_store(c, sk, ks, part, units, relay):
    """A weight wave of out_proj: its K piece of the tile chained (``relay``: onto
    the piece before it of the same aiter part, ``_relay``), and the accumulators
    of what it ends left in the LDS for the combine's threads (``_tile_y``):
    exchange slot P = aiter's part P (``relay``, or a wave a part), or piece P of
    ``ks`` (pieces chained apart). Ends with an LDS barrier; ``_parts_barriers``
    of them for every wave of the CTA."""
    kr = ks // sk
    nct = c.NCT
    apart = kr > 1 and not relay
    own = _exchange(c, 0, nct, ks if apart else sk, part if apart else part // kr)
    if const_expr(kr == 1 or apart):
        acc = _chain(c, c.zero_acc(nct), units, nct)
    else:
        acc = _relay(c, kr, part % kr, units, own)
    if const_expr(kr == 1 or apart):
        for ct in range_constexpr(nct):
            fx.ptr_store(acc[ct], c.xs + own[ct])
    else:
        if part % kr == kr - 1:  # the wave that ends the part's chain
            for ct in range_constexpr(nct):
                fx.ptr_store(acc[ct], c.xs + own[ct])
    c.barrier()


def _parts_barriers(sk, ks, relay):
    return (ks // sk - 1 if relay else 0) + 1


def out_proj_pieces(S, ks=None, sk=None, relay=True):
    """(K parts summed apart, accumulator sets a tile's weight waves leave in the
    LDS) of ``stage_out_proj`` with these arguments (``_tile_y`` reads them)."""
    sk = aiter_sk("out_proj", S) if sk is None else sk
    ks = sk if ks is None else ks
    return sk, (ks if (ks > sk and not relay) else sk)


def stage_out_proj(
    c,
    layer,
    src,
    kind,
    base=None,
    mode="spread",
    hc="a",
    ks=None,
    sk=None,
    relay=True,
    combine=None,
):
    """``h1`` / ``h1ssq`` := combine(residual ``src``, W8A8(out_proj / o_proj, ``og``)).

    ``src``: the layer's residual-stream source (``base.h_words``). ``kind``: "gdn" /
    "qsa" (who produced ``og`` and its ``og_amax`` partials: ``OG_PARTS``). Row tile
    rg (0 .. 159) runs on CTA ``out_proj_cta(rg, base, mode)`` (default base
    ``out_proj_base(kind)``); the other CTAs skip the stage. ``sk``: the K parts
    summed apart (default: aiter's, ``aiter_sk``); ``ks``: the waves that hold a tile
    (a multiple of ``sk``, 48 / ks chunks each; default ``sk``: a wave a part, no
    relay; ``relay`` as ``_kparts``). They chain and leave their accumulators in the
    LDS; the other ``16 - ks`` waves stage ``og`` and then run the GEMM's epilogue
    and the combine on their own threads (a thread a (row, branch, row pair):
    ``_tile_y``), so the result never makes a second trip through the LDS.
    ``combine``: package S1's ``stages.mix.combine_rows`` to run it after the GEMM
    as S1 wrote it; default: the same math and thread map with the residual and
    gate polls issued before the GEMM (off the critical path; ``_combine_fetch`` /
    ``_combine_apply``)."""
    sk = aiter_sk("out_proj", c.S) if sk is None else sk
    ks = sk if ks is None else ks
    assert ks in (4, 8, 12) and ks % sk == 0, (ks, sk)  # 12, 8, 4 staging waves
    base = out_proj_base(kind) if base is None else base
    npiece = out_proj_pieces(c.S, ks, sk, relay)[1]
    _out_proj(
        c, layer, src, OG_PARTS[kind], base, mode, hc, ks, sk, npiece, relay, combine
    )


def _fetch(c, combine, layer, hc, src, rg, sw, nsw):
    """The local combine's inputs (``_combine_fetch``); nothing for S1's."""
    return [] if combine is not None else _combine_fetch(c, layer, hc, src, rg, sw, nsw)


def _apply(c, combine, pre, y_of, layer, hc, src, rg, sw, nsw):
    """The combine of tile ``rg`` on the staging waves: the local one on the inputs
    fetched before the GEMM, or ``combine`` = S1's ``combine_rows`` (it polls them
    now)."""
    dst, ssq = c.mb(layer, "h1"), c.mb(layer, "h1ssq")
    if combine is None:
        _combine_apply(c, pre, y_of, dst, ssq, rg)
    else:
        combine(
            c, layer, hc, src, rg, y_of, dst, ssq, q=sw * WAVE + c.lane, tpt=nsw * WAVE
        )


@flyc.jit
def _out_proj(c, layer, src, parts, base, mode, hc, ks, sk, npiece, relay, combine):
    task = c.placed(base, mode)
    if task < LY.OUT_RG:
        K = GDN_VAL_DIM
        rg = _out_tile(task, mode)
        act = (c.M.ACT, LY.act_stride8(K))
        nsw = WAVES - ks
        nj = K // 4 // (nsw * WAVE)  # column rounds of the staging waves
        # the scale from the activation itself while its words fit the registers;
        # wider launches take it from the producers' partials and quantize in one pass
        amx = None if c.S * nj <= OUT_HOLD else c.mb(layer, "og_amax")
        codes = LY.og_codes(c.key)  # ``og`` arrives as FP8 codes and scales
        if c.wave < ks:
            part = c.wave  # the tile's K pieces, in K order
            units = _issue(
                c,
                c.ptr(layer, LY.P_OUT),
                rg,
                part < ks,
                LY.OUT_RG,
                K,
                ks,
                part,
                act,
                CM_NT,
            )
            _mark(c, TL_ISSUED)
            for _ in range_constexpr(1 if codes else NB_STAGE):
                c.barrier()
            _mark(c, TL_STAGED)
            _parts_store(c, sk, ks, part, units, relay)
            _mark(c, TL_RELAYED)
        else:
            sw = c.wave - ks
            # a thread's row pair p = its lane % 8 in every round of the combine
            wsc = _pair_scales(c, c.ptr(layer, LY.P_OUT_S), rg, c.lane % 8)
            pre = _fetch(c, combine, layer, hc, src, rg, sw, nsw)
            og = c.mb(layer, "og")
            if const_expr(codes):
                _stage_codes(
                    c, og, LY.OG_CODES, LY.og_code, partial(LY.og_scale, c.S), sw, nsw, act
                )  # fmt: skip
            else:
                _stage_cols(c, og, K, sw, nsw, None, act, amx, parts)
            for _ in range_constexpr(_parts_barriers(sk, ks, relay)):
                c.barrier()
            _mark(c, TL_CHAINED, (sw == 0) & (c.lane == 0))
            _apply(
                c,
                combine,
                pre,
                lambda p, t: _tile_y(c, sk, npiece, wsc, t, p),
                layer,
                hc,
                src,
                rg,
                sw,
                nsw,
            )
            _mark(c, TL_PUT, (sw == 0) & (c.lane == 0))
