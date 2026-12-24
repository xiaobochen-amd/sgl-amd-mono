# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250: the FP8 projection stages (``stages/proj.py``), each
launched alone through the stage harness on one MI455.

* ``stage_in_proj``: ``ip`` bit-identical to SGLang's packed GDN input projection
  (``per_token_group_quant_fp8`` + ``aiter.gemm_a8w8_bpreshuffle`` on the packed
  [16512, 2560] weight built as ``_finalize_fused_fp8_in_proj`` builds it);
* ``stage_qsa_proj``: ``qp`` bit-identical to SGLang's ``qkv_proj`` and
  ``indexer.index_qk_proj``;
* ``stage_out_proj``: the out_proj / o_proj result bit-identical to SGLang's (the
  activation scale from the producers' ``og_amax`` partials), the combined streams
  ``h1`` against the combine in float64 and ``h1ssq`` against their sums of squares;
* S = 4 and 8, eager and under CUDA graph replay with new inputs every replay;
* the tile maps (CPU): every row tile on exactly one CTA, both dies streaming;
* the same stages on SGLang's own recorded forwards (package B2's fixtures and
  oracle: ``test_oracle_*``): the tiny model's weights read in place through the
  gfx1250 pointer rows, verify / draft extend / draft decode steps, every GDN and
  QSA layer kind, eager and in graph replays over consecutive recorded steps.

The synthetic reference lives in ``s2/ref.py`` (SGLang's and aiter's own functions
on random weights transformed as SGLang transforms them at load).
"""

import os
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2"))
import ref as R  # noqa: E402

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY  # noqa: E402
from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (  # noqa: E402
    clock,
    rsrc,
    uniform,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import (  # noqa: E402
    HC_DIM,
    HIDDEN,
    MonoBuild,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import proj as P  # noqa: E402

needs_gpu = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

WIDTHS = [4, 8, 12, 16]
TICK_NS = 1e9 / 99.85e6  # the in-kernel clock
IP_BYTES = LY.IP_RG * 16 * HIDDEN  # weight bytes in_proj reads
QP_BYTES = LY.QP_RG * 16 * HIDDEN
OP_BYTES = LY.OUT_RG * 16 * P.GDN_VAL_DIM


def _key(S, kind="gdn", L=4, codes=True):
    """A launch of ``S`` rows: S / L requests of L tokens (L = 1: an MTP draft decode).
    ``codes``: the activation arrives as FP8 codes where the rows allow it (``LY.og_codes``,
    ``LY.mixx_codes``), as the runner builds the launches."""
    return MonoBuild(plan=kind, nreq=S // L, ntok=L, og_codes=codes, mixx_codes=codes)


# (rows, the hand-off option): both formats where the option makes a difference
WIDTH_CODES = [(S, c) for S in WIDTHS for c in (True, False) if c or 4 < S <= 16]
WIDTH_IDS = [f"S{S}-{'codes' if c and S > 4 else 'bf16'}" for S, c in WIDTH_CODES]


def _publish_codes(host, name, x, tag):
    """The rows ``x`` as FP8 codes and, behind them, their scales -> region ``name``."""
    from qwen38_gfx1250.reference import fp8_codes_ref

    codes, scale = fp8_codes_ref(x)
    words = torch.cat([codes.reshape(-1), scale.view(torch.int32)])
    host.publish(0, name, words.view(torch.bfloat16), tag=tag)


def _publish_x(host, x, tag=None):
    """``a.mixx`` as the mixer leaves it for ``host``'s launch: bf16 pairs or FP8 codes."""
    if LY.mixx_codes(host.key):
        _publish_codes(host, "a.mixx", x, tag)
    else:
        host.publish(0, "a.mixx", x, tag=tag)


def _publish_og(host, og, kind, tag=None):
    """``og`` as its producers of ``kind`` leave it for ``host``'s launch: bf16 pairs and the
    row maxima's partials, or the FP8 codes and scales (and then nothing in ``og_amax``:
    out_proj must not wait for it)."""
    if LY.og_codes(host.key):
        _publish_codes(host, "og", og, tag)
        return
    host.publish(0, "og", og, tag=tag)
    host.publish(0, "og_amax", R.og_amax_parts(og, kind), tag=tag)


# ---------------------------------------------------------------- kernels under test
GATE, LOOK, HOLD = P.GATE_LANES, P.LOOK, P.STAGE_HOLD  # the stages' defaults


def _traced(body, detail=False, landed=False, gate=None, look=None, hold=None):
    """``body(c)`` traced with the stages' timeline marks (``P.TL_DETAIL``), the
    weights-landed probe, the poll gate (``P.GATE_LANES``), the activation operands in
    flight (``P.LOOK``) and the activation words kept for the scales (``P.STAGE_HOLD``)
    switched as asked (None: the stages' defaults)."""

    lanes = GATE if gate is None else gate
    ahead = LOOK if look is None else look
    held = HOLD if hold is None else hold

    def run(c):
        P.TL_DETAIL, P.PROBE_LANDED = detail, landed
        P.GATE_LANES, P.LOOK, P.STAGE_HOLD = lanes, ahead, held
        try:
            body(c)
        finally:
            P.TL_DETAIL, P.PROBE_LANDED = False, False
            P.GATE_LANES, P.LOOK, P.STAGE_HOLD = GATE, LOOK, HOLD

    return flyc.jit(run)


def _sw(gate, look):
    """A kernel-name suffix of the non-default switches."""
    return ("" if gate is None else f"_g{gate}") + ("" if look is None else f"_a{look}")


def build_in_proj(
    S,
    place="hv",
    stamps=False,
    sk=None,
    landed=False,
    relay=True,
    late=None,
    detail=False,
    gate=None,
    look=None,
    key=None,
    tag="",
    codes=True,
):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    what = "".join(
        ch if ch.isalnum() else "_" for ch in f"{place}_sk{sk}_r{int(relay)}_{late}"
    )
    return build_stage_kernel(
        key or _key(S, codes=codes),
        _traced(
            lambda c: P.stage_in_proj(c, 0, place, sk, relay, late),
            detail or landed,
            landed,
            gate,
            look,
        ),
        name=f"in_proj_{what}_l{int(landed)}_d{int(detail)}{_sw(gate, look)}{tag}",
        stamps=stamps,
    )


def build_qsa_proj(
    S,
    index=True,
    stamps=False,
    sk=None,
    detail=False,
    L=4,
    gate=None,
    look=None,
    key=None,
    tag="",
    codes=True,
):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    return build_stage_kernel(
        key or _key(S, "qsa", L, codes),
        _traced(
            lambda c: P.stage_qsa_proj(c, 0, index, sk=sk), detail, False, gate, look
        ),
        name=f"qsa_proj_i{int(index)}_sk{sk}_d{int(detail)}{_sw(gate, look)}{tag}",
        stamps=stamps,
    )


def build_out_proj(
    S,
    kind="gdn",
    src="global",
    dump=True,
    stamps=False,
    base=None,
    mode="spread",
    ks=None,
    sk=None,
    relay=True,
    detail=False,
    L=4,
    gate=None,
    look=None,
    key=None,
    tag="",
    s1=False,
    codes=True,
):
    """``stage_out_proj`` of layer 0; the residual source ``src`` is the global
    ``h_in``, "mb": the mailbox ``L1.h2``, or a mailbox of layer 0 by name
    (``ple_h``, ``mtp_h``). ``dump``: every CTA with a tile also stores its y
    [S][16] (the GEMM's bf16 outputs as f32, ``proj._tile_y`` as the combine's
    threads compute them) to the F32 [S][2560] buffer at G_TEST0. ``s1``: the
    combine is package S1's ``combine_rows``."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    base = P.out_proj_base(kind) if base is None else base
    parts = P.out_proj_pieces(S, ks, sk, relay)
    combine = None
    if s1:
        from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mix import combine_rows

        combine = combine_rows

    def source(c):
        if src == "global":
            return ("global", c.h_in, None, None, 0)
        if src == "mb":
            return ("mb", c.mb(1, "h2"), None, None, 0)
        return ("mb", c.mb(0, src), None, None, 0)

    @flyc.jit
    def body(c):
        P.stage_out_proj(
            c,
            0,
            source(c),
            kind,
            base,
            mode,
            ks=ks,
            sk=sk,
            relay=relay,
            combine=combine,
        )
        if const_expr(dump):
            c.fresh()
            task = c.placed(base, mode)
            if (task < LY.OUT_RG) & (c.tid < 16 * c.S):
                t, p = c.tid // 16, (c.tid % 16) // 2
                rg = P._out_tile(task, mode)
                wsc = P._pair_scales(c, c.ptr(0, LY.P_OUT_S), rg, p)
                y0, y1 = P._tile_y(c, parts[0], parts[1], wsc, t, p)
                out = rsrc(c.gptr(LY.G_TEST0), c.S * HIDDEN * 4)
                bo.buffer_store(
                    (c.tid % 2 == 0).select(y0, y1),
                    out,
                    t * HIDDEN + rg * 16 + c.tid % 16,
                )

    return build_stage_kernel(
        key or _key(S, kind, L, codes),
        _traced(body, detail, False, gate, look),
        name=f"out_proj_{kind}_{src}_d{int(dump)}_{mode}{base}_k{ks}_sk{sk}_r{int(relay)}_d{int(detail)}{_sw(gate, look)}{tag}_c{int(s1)}",
        stamps=stamps,
    )


TL_PUB = 13  # timeline mark: a late-input test's publisher has issued its puts


@flyc.jit
def _late_publish(c, npub, base, mode, delay_ticks, what, busy=None, scales=None):
    """Emulate the stage before: ``npub`` CTAs (placed ``mode`` at ``base``) publish
    the stage's inputs ``delay_ticks`` after CTA 0 entered the launch, then go on to
    the stage like every other CTA (they are the late ones). ``what``: [(mailbox,
    global slot of the int32 pair words [S][row_pairs], row_pairs, pairs a row and
    publisher)]: publisher k owns pairs ``k * per ..`` of every row. ``busy`` =
    (first placed index, CTAs, lead ticks): CTAs that go on to the stage only
    ``lead`` ticks before the publish (their weights are not in flight before).
    ``scales`` = (mailbox, first pair, global slot of S words): publisher 0 puts them too
    (the rows' scales behind FP8 codes)."""
    sync = c.mb(0, "part")
    if (c.bid == 0) & (c.tid == 0):
        c.put(sync, 0, fx.Int32(clock()), split=False)
    if const_expr(busy is not None):
        kb = c.placed(busy[0], mode)
        if kb < busy[1]:
            tb = uniform(c.poll([(sync, 0, 1)])[0][0])
            while (fx.Int32(clock()) - tb) < delay_ticks - busy[2]:
                rocdl.s_sleep(1)
    k = c.placed(base, mode)
    if k < npub:
        words = []
        for mbx, slot, row_pairs, per in what:
            assert per * c.S <= 512 and per * npub == row_pairs
            i = fx.min(c.tid // per, c.S - 1) * row_pairs + k * per + c.tid % per
            w = bo.buffer_load(rsrc(c.gptr(slot)), i, vec_width=1, dtype=T.i32)
            words.append((mbx, i, fx.Int32(w), c.tid < per * c.S))
        if const_expr(scales is not None):
            mbx, pair0, slot = scales
            i = fx.min(c.tid, c.S - 1)
            w = bo.buffer_load(rsrc(c.gptr(slot)), i, vec_width=1, dtype=T.i32)
            words.append((mbx, pair0 + i, fx.Int32(w), (c.tid < c.S) & (k == 0)))
        t0 = uniform(c.poll([(sync, 0, 1)])[0][0])
        while (fx.Int32(clock()) - t0) < delay_ticks:
            rocdl.s_sleep(1)
        for j in range_constexpr(len(words)):
            mbx, i, w, ok = words[j]
            if ok:
                c.put(mbx, i, w)
        c.stamp(TL_PUB)


# a late-input test's publishers of ``a.mixx``: 40 CTAs of die 0 from die slot 70 (the
# mixer runs on one die: 70 down CTAs, then its up tasks)
MIX_UP_SLOT0, MIX_UP_CTAS = 70, 40
IP_LATE = (0, MIX_UP_SLOT0, MIX_UP_CTAS, 2)  # in_proj: those CTAs take 2 tiles each
# package S1's mixer site at R = 1: 84 down CTAs (they end before
# ``a.mixx`` is out), then 40 up CTAs (they publish it), on one die. in_proj: 4 and 2
# tiles on them, their die computes 436 tiles and the other one 594
SITE_DOWN, SITE_UP, SITE_LEAD = 84, 40, 150
IP_SITE = (0, [(0, SITE_DOWN, 4), (SITE_DOWN, SITE_UP, 2)])


def build_late(stage, S, delay_ticks, **kw):
    """A projection stage behind ``_late_publish``: "in_proj" / "qsa_proj" get
    ``a.mixx`` from 40 CTAs of die 0 (as the mixer's up tasks, which run on one
    die), "out_proj" gets ``og`` and ``og_amax`` from the 48 R CTAs of the GDN
    core's units (both dies)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    kind = "qsa" if stage == "qsa_proj" else "gdn"
    R_ = S // 4
    site = bool(kw.get("site"))  # the mixer's whole site on die 0 (IP_SITE)
    combine = None
    if kw.get("s1"):
        from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mix import combine_rows

        combine = combine_rows

    codes = LY.og_codes(_key(S, kind))  # (and ``LY.mixx_codes``)

    @flyc.jit
    def body(c):
        if const_expr(stage == "out_proj" and codes):
            _late_publish(
                c,
                48 * R_ if R_ != 3 else 128,  # (1536 pairs a row: a divisor of them)
                0,
                "spread",
                delay_ticks,
                [(c.mb(0, "og"), LY.G_TEST1, LY.OG_CODES, LY.OG_CODES // (48 * R_ if R_ != 3 else 128))],
                scales=(c.mb(0, "og"), LY.og_scale(S, 0), LY.G_TEST2),
            )  # fmt: skip
        elif const_expr(codes):
            _late_publish(
                c,
                MIX_UP_CTAS,
                SITE_DOWN if site else MIX_UP_SLOT0,
                "die",
                delay_ticks,
                [(c.mb(0, "a.mixx"), LY.G_TEST1, LY.MIXX_CODES, LY.MIXX_CODES // MIX_UP_CTAS)],
                (0, SITE_DOWN, SITE_LEAD) if site else None,
                scales=(c.mb(0, "a.mixx"), LY.mixx_scale(S, 0), LY.G_TEST2),
            )  # fmt: skip
        elif const_expr(stage == "out_proj"):
            _late_publish(
                c,
                48 * R_,
                0,
                "spread",
                delay_ticks,
                [(c.mb(0, "og"), LY.G_TEST1, R.VAL_DIM // 2, R.VAL_DIM // 2 // (48 * R_)),
                 (c.mb(0, "og_amax"), LY.G_TEST2, 192, 192 // (48 * R_))],
            )  # fmt: skip
        else:
            _late_publish(
                c,
                MIX_UP_CTAS,
                SITE_DOWN if site else MIX_UP_SLOT0,
                "die",
                delay_ticks,
                [
                    (
                        c.mb(0, "a.mixx"),
                        LY.G_TEST1,
                        HIDDEN // 2,
                        HIDDEN // 2 // MIX_UP_CTAS,
                    )
                ],
                (0, SITE_DOWN, SITE_LEAD) if site else None,
            )
        c.fresh()
        if const_expr(stage == "in_proj"):
            P.stage_in_proj(
                c,
                0,
                kw.get("place", "hv"),
                relay=kw.get("relay", True),
                late=kw.get("late"),
            )
        if const_expr(stage == "qsa_proj"):
            P.stage_qsa_proj(c, 0, True)
        if const_expr(stage == "out_proj"):
            P.stage_out_proj(
                c, 0, ("global", c.h_in, None, None, 0), "gdn", combine=combine
            )

    tag = "".join(ch if ch.isalnum() else "_" for ch in str(sorted(kw.items())))
    return build_stage_kernel(
        _key(S, kind),
        _traced(
            body,
            kw.get("detail", False),
            False,
            kw.get("gate"),
            kw.get("look"),
            kw.get("hold"),
        ),
        name=f"late_{stage}_{delay_ticks}_{tag}",
        stamps=True,
    )


def _host(S, kind="gdn", stamps=False, L=4, codes=True):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    return StageHost(
        _key(S, kind, L, codes),
        deadline_s=float(os.environ.get("S2_DEADLINE_S", "20")),
        stamps=stamps,
    )


# ---------------------------------------------------------------- tile maps (CPU)
@pytest.mark.parametrize(
    "place,late",
    [(p, None) for p in P.IP_PLACES]
    + [
        ("hv", IP_LATE),
        ("kh", (1, 10, 41, 2)),
        ("hv", (0, 0, 62, 3)),
        ("kh", (1, 88, 40, 2)),
        ("hv", IP_SITE),
        ("kh", (1, [(0, 84, 4), (84, 40, 2)])),
        ("hv", (0, [(0, 124, 3)])),
        ("hv", (1, [(4, 30, 0), (64, 64, 4)])),
    ],
)
def test_in_proj_tile_map_covers_every_tile_once(place, late):
    norm = P._ip_late(late)
    split = P._ip_split(norm)
    assert sum(split) == LY.IP_RG and max(split) <= 5 * LY.DIE_CTAS
    seen = {}
    per_die = [0, 0]
    for bid in range(LY.GRID):
        tiles = P.in_proj_tiles(bid, place, late)
        d, s = divmod(LY.die_slot(bid), LY.DIE_CTAS)
        room = 5
        if norm is not None and d == norm[0]:
            for s0, n, k in norm[1]:
                if s0 <= s < s0 + n:
                    room = k  # a late CTA: at most the tiles it was given
            assert len(tiles) <= room, (bid, tiles)  # fewer where the die's entries end
        else:
            assert 4 <= len(tiles) <= 5, (bid, tiles)
        per_die[d] += len(tiles)
        for rg in tiles:
            assert rg not in seen, (rg, bid, seen.get(rg))
            seen[rg] = bid
    assert sorted(seen) == list(range(LY.IP_RG))
    if place == "bid":  # die-agnostic: the six b / a tiles sit on CTAs 0 .. 5
        assert abs(per_die[0] - per_die[1]) <= 2, per_die
        return
    assert per_die == list(split), (per_die, split)
    # the consumer's die: value head hv's GDN core unit
    core_die = (lambda hv: hv % 2) if place == "hv" else (lambda hv: (hv // 3) % 2)
    local = total = 0
    for hv in range(48):
        d = core_die(hv)
        kh = hv // 3
        need = (
            [kh * 8 + i for i in range(8)]  # q
            + [128 + kh * 8 + i for i in range(8)]  # k
            + [256 + hv * 8 + i for i in range(8)]  # v
            + [640 + hv * 8 + i for i in range(8)]  # z
        )
        local += sum(LY.die_of(seen[rg]) == d for rg in need)
        total += len(need)
        if split[d] >= 2 * 192:
            # v and z (the first entries of a die's list) come from the unit's own
            # die whenever that die computes at least those
            assert all(LY.die_of(seen[rg]) == d for rg in need[16:])
    if split[0] == split[1]:
        assert local * (6 if place == "hv" else 1) == total * (
            5 if place == "hv" else 1
        )
    print(
        f"IP_MAP {place} {late}: tiles a die {per_die}, {local} of {total} core inputs on the unit's die"
    )


@pytest.mark.parametrize("index", [True, False])
def test_qsa_proj_tile_map_covers_every_tile_once(index):
    seen = {}
    for bid in range(LY.GRID):
        tiles = P.qsa_proj_tiles(bid, index)
        assert 3 <= len(tiles) <= 4
        for rg in tiles:
            assert rg not in seen
            seen[rg] = bid
    assert sorted(seen) == list(range(LY.QP_RG if index else LY.QP_RG_QKV))
    if index:  # the index tiles: one a CTA, on the die asked for
        for die in (0, 1):
            ctas = [
                bid
                for bid in range(LY.GRID)
                if any(rg >= LY.QP_RG_QKV for rg in P.qsa_proj_tiles(bid, True, die))
            ]
            assert len(ctas) == P.QP_IDX_TILES and all(
                LY.die_of(b) == die for b in ctas
            )


@pytest.mark.parametrize("R_", [1, 2])
def test_out_proj_tiles_avoid_the_gdn_core_and_use_both_dies(R_):
    base = P.out_proj_base("gdn")
    ctas = [P.out_proj_cta(rg, base) for rg in range(LY.OUT_RG)]
    assert len(set(ctas)) == LY.OUT_RG
    assert sum(LY.die_of(b) for b in ctas) == LY.OUT_RG // 2
    core = {LY.task_cta(u, 0, "spread") for u in range(48 * R_)}
    assert not core & set(ctas)
    # the tiles of a 128-byte line of ``h1`` (2) and ``h1ssq`` (16) are one die's
    for n in (2, 16):
        for rg0 in range(0, LY.OUT_RG, n):
            assert len({LY.die_of(b) for b in ctas[rg0 : rg0 + n]}) == 1
    # the host mirror is the kernel's map
    for k in range(LY.OUT_RG):
        assert P.out_proj_cta(P._out_tile(k, "spread"), base) == LY.task_cta(
            k, base, "spread"
        )


# ---------------------------------------------------------------- in_proj
def _check_rows(host, name, ref_y, step, what):
    """The first ``ref_y.shape[1]`` elements of every row of region ``name`` written
    with the launch's tag and bit-identical, and nothing else written."""
    S, n = ref_y.shape
    reg = host.region(0, name)
    tag = LY.launch_tag(step, 0)
    rows = reg.view(S, reg.shape[0] // S, 2)[:, : n // 2]
    stale = int((rows[..., 1] != tag).sum())
    assert stale == 0, f"{what}: {stale} of {S * n // 2} pairs not written"
    got = rows[..., 0].contiguous().view(torch.bfloat16).view(S, n)
    bad = (R.bits(got) != R.bits(ref_y)).nonzero()
    assert bad.numel() == 0, (
        f"{what}: {bad.shape[0]} of {got.numel()} outputs differ from SGLang's "
        f"(first: row {int(bad[0][0])}, channel {int(bad[0][1])})"
    )
    assert int((reg[:, 1] == tag).sum()) == S * n // 2, (
        f"{what}: pairs written past the output"
    )


def _replays(host, launch, publish, check, n=2):
    """CUDA graph of [publish with the device-side tag; launch; step += 1], replayed
    with new inputs; ``check(step)`` after each."""
    host.next_step()
    step0 = host.step
    graph = host.capture(launch, before=lambda: publish(host.tag_dev(), None))
    for i in range(n):
        publish(None, 100 + i)  # new input values (tags are written by the graph)
        graph.replay()
        torch.cuda.synchronize()
        check(step0 + i)
    assert host.error_words() == [0, 0, 0]


@needs_gpu
@pytest.mark.parametrize("S,codes", WIDTH_CODES, ids=WIDTH_IDS)
@pytest.mark.parametrize(
    "place,spread,late",
    [
        ("hv", False, None),
        ("kh", True, None),
        ("bid", False, None),
        ("hv", False, IP_SITE),  # the mixer's site on die 0: 436 / 594 tiles a die
    ],
)
def test_in_proj_is_bit_identical_to_sglang(place, spread, late, S, codes):
    weight, scale = R.packed_in_proj(seed=11, spread=spread)
    host = _host(S, codes=codes)
    host.set_ptr(0, LY.P_IP, weight)
    host.set_ptr(0, LY.P_IP_S, scale)
    launch = build_in_proj(S, place, late=late, codes=codes)
    x = R.acts(S, HIDDEN, seed=S)

    def publish(tag, seed):
        if seed is not None:
            x.copy_(R.acts(S, HIDDEN, seed=seed + S))
        if tag is not None or seed is None:
            _publish_x(host, x, tag)

    def check(step):
        y = R.fp8_linear(x, weight, scale)[0][:, : LY.IP_ROWS].contiguous()
        _check_rows(host, "ip", y, step, f"in_proj {place} S={S} codes={codes}")

    publish(None, None)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    check(host.step)
    _replays(host, launch, publish, check)


# ---------------------------------------------------------------- qsa_proj
@needs_gpu
@pytest.mark.parametrize("S,codes", WIDTH_CODES, ids=WIDTH_IDS)
@pytest.mark.parametrize("index", [True, False])
def test_qsa_proj_is_bit_identical_to_sglang(index, S, codes):
    wq, sq = R.linear_param(R.QKV_ROWS, HIDDEN, seed=21, spread=index)
    wi, si = R.linear_param(R.IDX_ROWS, HIDDEN, seed=22)
    host = _host(S, "qsa", codes=codes)
    host.set_ptr(0, LY.P_IP, wq)
    host.set_ptr(0, LY.P_IP_S, sq)
    host.set_ptr(0, LY.P_IP2, wi)
    host.set_ptr(0, LY.P_IP2_S, si)
    launch = build_qsa_proj(S, index, codes=codes)
    x = R.acts(S, HIDDEN, seed=S + 40)

    def publish(tag, seed):
        if seed is not None:
            x.copy_(R.acts(S, HIDDEN, seed=seed + S))
        if tag is not None or seed is None:
            _publish_x(host, x, tag)

    def check(step):
        # two GEMMs, each with its own quantization of x, as SGLang runs them
        y = R.fp8_linear(x, wq, sq)[0]
        if index:
            y = torch.cat([y, R.fp8_linear(x, wi, si)[0]], 1)
        _check_rows(
            host,
            "qp",
            y.contiguous(),
            step,
            f"qsa_proj index={index} S={S} codes={codes}",
        )

    publish(None, None)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    check(host.step)
    _replays(host, launch, publish, check)


# ---------------------------------------------------------------- out_proj + combine
COMBINE_ULP = 1  # bf16 steps a combined stream may be off the float64 combine
COMBINE_FRAC = 2e-3  # ... and the share of elements that may be off at all


# (producer kind, residual source, waves that hold a tile: None = aiter's K parts, a
# wave each). At S = 8 a tile on 8 waves takes its FP8 scales from the producers'
# og_amax partials; the others take them from ``og``.
OP_CASES = [
    ("gdn", "global", None),
    ("gdn", "mb", None),
    ("qsa", "global", None),
    ("gdn", "global", 8),
    ("qsa", "mb", 8),
    ("gdn", "global", "s1"),  # the combine by package S1's combine_rows
    ("gdn", "mb", "s1"),
]


@needs_gpu
@pytest.mark.parametrize("S,codes", WIDTH_CODES, ids=WIDTH_IDS)
@pytest.mark.parametrize("kind,src,ks", OP_CASES)
def test_out_proj_and_combine(kind, src, ks, S, codes):
    weight, scale = R.linear_param(HIDDEN, R.VAL_DIM, seed=31, spread=(src == "mb"))
    host = _host(S, kind, codes=codes)
    host.set_ptr(0, LY.P_OUT, weight)
    host.set_ptr(0, LY.P_OUT_S, scale)
    y_out = torch.zeros(S, HIDDEN, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, y_out)
    s1 = ks == "s1"
    ks = None if s1 else ks
    launch = build_out_proj(S, kind, src, ks=ks, s1=s1, codes=codes)
    og = R.acts(S, R.VAL_DIM, seed=S + 50, scale=0.3)
    h = R.acts(S, HC_DIM, seed=S + 51, scale=0.5)
    injp = R.injp_parts(S, seed=S + 52)

    def publish(tag, seed):
        if seed is not None:
            og.copy_(R.acts(S, R.VAL_DIM, seed=seed + S, scale=0.3))
            h.copy_(R.acts(S, HC_DIM, seed=seed + S + 1, scale=0.5))
            injp.copy_(R.injp_parts(S, seed=seed + S + 2))
            if src == "global":
                host.h_in.copy_(h)
        if tag is not None or seed is None:
            _publish_og(host, og, kind, tag)
            host.publish(0, "a.injp", injp, tag=tag)
            if src == "mb":
                host.publish(1, "h2", h, tag=tag)
            else:
                host.h_in.copy_(h)

    def check(step):
        what = f"out_proj {kind} {src} ks={ks} s1={s1} S={S} codes={codes}"
        y, _, xs = R.fp8_linear(og, weight, scale)
        assert torch.allclose(
            xs, og.float().abs().amax(-1).clamp_min(1e-10) / 448.0, rtol=1e-6
        )
        bad = (R.bits(y_out.to(torch.bfloat16)) != R.bits(y)).nonzero()
        assert bad.numel() == 0, (
            f"{what}: {bad.shape[0]} of {y.numel()} GEMM outputs differ from SGLang's"
        )
        assert torch.equal(y_out, y.float()), f"{what}: y is not a bf16 value"
        tag = LY.launch_tag(step, 0)
        reg = host.region(0, "h1")
        assert bool((reg[:, 1] == tag).all()), f"{what}: h1 pairs not written"
        h1 = reg[:, 0].contiguous().view(torch.bfloat16).view(S, HC_DIM)
        want, exact, _ = R.combine(h, y, injp)
        step_ = (R.bits(h1).int() - R.bits(want).int()).abs()
        off = int((step_ != 0).sum())
        print(
            f"COMBINE {what}: {off} of {h1.numel()} elements off the float64 combine, max {int(step_.max())} bf16 step(s)"
        )
        assert int(step_.max()) <= COMBINE_ULP and off <= COMBINE_FRAC * h1.numel(), (
            off,
            int(step_.max()),
        )
        sreg = host.region(0, "h1ssq")
        assert bool((sreg[:, 1] == tag).all()), f"{what}: h1ssq partials not written"
        ssq = sreg[:, 0].contiguous().view(torch.float32).view(S, R.HC, R.NPART)
        want_ssq = h1.double().pow(2).view(S, R.HC, R.NPART, 16).sum(-1)
        rel = float(((ssq.double() - want_ssq).abs() / want_ssq.clamp_min(1e-30)).max())
        assert rel <= 2e-6, f"{what}: h1ssq rel {rel}"

    publish(None, None)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    check(host.step)
    _replays(host, launch, publish, check)


# ---------------------------------------------------------------- MTP draft decode widths
@needs_gpu
@pytest.mark.parametrize("R_", [1, 2, 3, 4])
def test_draft_decode_rows(R_):
    """An MTP draft decode launch (R requests x 1 token): the QSA layer's projection
    without the indexer (it reuses the draft extend's selection) and o_proj +
    combine, S = R rows."""
    S = R_
    wq, sq = R.linear_param(R.QKV_ROWS, HIDDEN, seed=21)
    host = _host(S, "qsa", L=1)
    host.set_ptr(0, LY.P_IP, wq)
    host.set_ptr(0, LY.P_IP_S, sq)
    x = R.acts(S, HIDDEN, seed=S + 70)
    _publish_x(host, x)
    host.run(build_qsa_proj(S, False, L=1))
    assert host.error_words() == [0, 0, 0]
    _check_rows(
        host, "qp", R.fp8_linear(x, wq, sq)[0], host.step, f"draft qsa_proj S={S}"
    )
    host.next_step()

    weight, scale = R.linear_param(HIDDEN, R.VAL_DIM, seed=31)
    host.set_ptr(0, LY.P_OUT, weight)
    host.set_ptr(0, LY.P_OUT_S, scale)
    y_out = torch.zeros(S, HIDDEN, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, y_out)
    og = R.acts(S, R.VAL_DIM, seed=S + 71, scale=0.3)
    h = R.acts(S, HC_DIM, seed=S + 72, scale=0.5)
    injp = R.injp_parts(S, seed=S + 73)
    host.h_in.copy_(h)
    _publish_og(host, og, "qsa")
    host.publish(0, "a.injp", injp)
    host.run(build_out_proj(S, "qsa", "global", L=1))
    assert host.error_words() == [0, 0, 0]
    y = R.fp8_linear(og, weight, scale)[0]
    assert torch.equal(R.bits(y_out.to(torch.bfloat16)), R.bits(y)), (
        f"draft o_proj S={S}"
    )
    reg = host.region(0, "h1")
    assert bool((reg[:, 1] == host.tag()).all())
    h1 = reg[:, 0].contiguous().view(torch.bfloat16).view(S, HC_DIM)
    step_ = (R.bits(h1).int() - R.bits(R.combine(h, y, injp)[0]).int()).abs()
    assert int(step_.max()) <= COMBINE_ULP and int((step_ != 0).sum()) <= max(
        2, COMBINE_FRAC * h1.numel()
    )


# ---------------------------------------------------------------- SGLang's recorded forwards
# Package B2's fixtures and oracle: (step kind, the target's layer) -> the stages
# launched on that layer of SGLang's own forward, [(stage, its arguments)]. A draft
# step has one layer (QSA). The residual streams of layer 1 come from the PLE
# (mailbox ``ple_h``) and a draft's from the MTP fusion (``mtp_h``): the combine
# then polls them.
ORACLE = {
    ("verify", 0): [("in_proj", {}), ("out_proj", {})],
    ("verify", 1): [("in_proj", {"place": "bid"}), ("out_proj", {"src": "ple_h"})],
    ("verify", 2): [("in_proj", {"place": "kh"})],
    ("verify", 3): [("qsa_proj", {}), ("out_proj", {})],
    ("draft_extend", 0): [("qsa_proj", {}), ("out_proj", {"src": "mtp_h"})],
    ("draft_decode", 0): [("qsa_proj", {"index": False}), ("out_proj", {"src": "mtp_h"})],
}  # fmt: skip
ORACLE_REPLAYS = 3  # recorded steps a graph is replayed on after the eager one


def build_oracle(key, kind, step_kind, layer, stage, kw):
    """A stage's launch with a ``StageBench``'s key (``kind``: the layer's)."""
    S = key.nreq * key.ntok
    tag = f"_o_{step_kind}{layer}"
    if stage == "in_proj":
        return build_in_proj(S, kw.get("place", "hv"), key=key, tag=tag)
    if stage == "qsa_proj":
        return build_qsa_proj(S, kw.get("index", True), key=key, tag=tag)
    return build_out_proj(
        S, kind, kw.get("src", "global"), L=key.ntok, key=key, tag=tag
    )


class _OracleStage:
    """One of the stages on a ``StageBench`` (a layer of a recorded forward)."""

    def __init__(self, bench, stage, kw):
        self.bench, self.stage, self.kw = bench, stage, kw
        self.S = S = bench.host.S
        step = bench.step
        self.what = f"{step.kind} layer {bench.layer} {stage} {kw} S={S}"
        self.launch = build_oracle(
            bench.key, bench.kind, step.kind, bench.layer, stage, kw
        )
        self.inputs = ("a.mixx",)
        self.outputs = ("ip",) if stage == "in_proj" else ("qp",)
        if stage == "out_proj":
            src = kw.get("src", "global")
            self.inputs = ("og",) + (() if src == "global" else (src,))
            self.outputs = ("h1", "h1ssq")
            self.gate = torch.zeros(S, R.HC, device="cuda")
            self.y = torch.zeros(S, HIDDEN, device="cuda")
            bench.set_test_ptr(0, self.y)
        self.refresh()

    def refresh(self):
        """What the oracle's regions do not hold: the combine gate package S1's
        mixer publishes in ``injp`` slot 9. Here it has SGLang's own bits: its
        combine kernel's partial dots (``hc_combine_split``), summed and passed
        through ``2 / (1 + exp(-total / 4))`` as its apply kernel does (after a
        ``bench.switch`` too)."""
        if self.stage != "out_proj":
            return
        from qwen38_gfx1250 import reference as REF
        from sglang.kernels.ops.elementwise import hc_combine as HCC

        b = self.bench
        inject = b.W[
            f"model.layers.{b.layer}.attn_hyper_connection.block_inject_weight.weight"
        ]
        out = REF.hc_combine(b.t[b.kind]["y"], b.t["h_in"], b.t["a"]["hn"], inject)
        assert torch.equal(R.bits(out), R.bits(b.t["a"]["h"])), self.what
        part = HCC._partials_cache[(out.device, R.HC)][: self.S]  # [S][8][4] fp32
        total = torch.zeros(self.S, R.HC, device=out.device)
        for k in range(part.shape[1]):
            total = total + part[:, k, :]
        self.gate.copy_(2.0 / (1.0 + torch.exp(-total / R.HC)))

    def publish(self, tag=None):
        b = self.bench
        own = ("a.mixx", "og")  # bf16 or FP8 codes
        b.publish(*(n for n in self.inputs if n not in own), tag=tag)
        if "a.mixx" in self.inputs:
            _publish_x(b.host, b.regions["a.mixx"].value.reshape(self.S, -1), tag)
        if self.stage == "out_proj":
            og = b.regions["og"].value.reshape(self.S, -1)
            _publish_og(b.host, og, b.kind, tag)
            b.host.publish(
                0, "a.injp", self.gate, 0, P.COMBINE_GATE_SLOT * self.S * R.HC, tag
            )

    def capture(self):
        """A graph of [publish the inputs; the launch; copy the outputs out; step
        += 1] (``StageBench.capture`` plus the gate)."""
        host = self.bench.host
        self.copies = {n: torch.zeros_like(host.region(0, n)) for n in self.outputs}

        def after():
            for n, cp in self.copies.items():
                cp.copy_(host.region(0, n))

        self.graph = host.capture(
            self.launch, (0,), lambda: self.publish(host.tag_dev()), after
        )

    def check(self, step=None):
        """The outputs against SGLang. ``step``: None = the eager launch just run,
        else the replayed step (its outputs were copied out inside the graph)."""
        from qwen38_gfx1250.mailbox_host import decode

        b, S = self.bench, self.S

        def report(name):
            if step is None:
                return b.compare(name)
            return b.compare_copy(name, self.copies[name], step)

        def values(name):
            if step is None:
                return b.read(name)[0]
            tag = LY.launch_tag(step, 0)
            return decode(name, self.copies[name], tag, b.regions[name])[0]

        reps = {name: report(name) for name in self.outputs}
        for rep in reps.values():
            print(f"ORACLE {self.what}: {rep}")
        if self.stage != "out_proj":  # the FP8 GEMM's outputs: SGLang's bits
            rep = reps[self.outputs[0]]
            assert rep.exact, f"{self.what}: {rep}"
            return
        # the GEMM inside: SGLang's bits too
        want = b.t[b.kind]["y"]
        bad = int((R.bits(self.y.to(torch.bfloat16)) != R.bits(want)).sum())
        print(
            f"ORACLE {self.what}: out_proj y: {want.numel() - bad} of {want.numel()} bit-identical"
        )
        assert bad == 0 and torch.equal(self.y, want.float()), (
            f"{self.what}: {bad} of {want.numel()} out_proj outputs differ from SGLang's"
        )
        # the streams: the oracle's tolerance (one bf16 step); the partials: the
        # sums of squares of the streams the launch published (what the next
        # mixer's norm must agree with), and SGLang's wherever the streams are
        assert reps["h1"].ok, f"{self.what}: {reps['h1']}"
        own = values("h1").double().pow(2).view(S, R.HC, R.NPART, 16).sum(-1)
        rel = float(
            ((values("h1ssq").double() - own).abs() / own.clamp_min(1e-30)).max()
        )
        assert rel <= 2e-6, f"{self.what}: h1ssq off its own streams by {rel}"
        if reps["h1"].exact:
            assert reps["h1ssq"].ok, f"{self.what}: {reps['h1ssq']}"


@needs_gpu
@pytest.mark.parametrize(
    "fixture", ["r1", "r2", "r3", "r4"], ids=["R1", "R2", "R3", "R4"]
)
@pytest.mark.parametrize(
    "step_kind,layer", list(ORACLE), ids=[f"{k}{i}" for k, i in ORACLE]
)
def test_oracle(step_kind, layer, fixture):
    """The stages on SGLang's recorded forwards: ``ip`` / ``qp`` / the out_proj
    output bit-identical to SGLang's, ``h1`` / ``h1ssq`` within the oracle's combine
    tolerance; an eager launch, then CUDA graph replays on the next recorded steps
    (new data at the same addresses); no pool is written."""
    from qwen38_gfx1250.conftest import load_fixture
    from qwen38_gfx1250.mailbox_host import StageBench

    steps = load_fixture(fixture).steps(step_kind)
    bench = StageBench(steps[0], layer, og_codes=True, mixx_codes=True)
    stages = [_OracleStage(bench, stage, kw) for stage, kw in ORACLE[step_kind, layer]]
    for st in stages:
        st.publish()
        bench.run(st.launch)
        st.check()
        bench.host.next_step()  # a (step, launch) is launched once
    assert not bench.untouched(list(bench.pools)), bench.untouched(list(bench.pools))
    for st in stages:
        st.capture()
    for step in steps[1 : 1 + ORACLE_REPLAYS]:
        bench.switch(step)
        for st in stages:
            st.refresh()
            now = bench.host.step
            st.graph.replay()
            torch.cuda.synchronize()
            assert bench.host.error_words() == [0, 0, 0]
            st.check(now)


# ---------------------------------------------------------------- timing (graph replay)
MARKS = {
    "issued": P.TL_ISSUED,
    "gate": P.TL_GATE,
    "polled": P.TL_POLLED,
    "amax": P.TL_AMAX,
    "scaled": P.TL_SCALED,
    "quant": P.TL_QUANT,
    "staged": P.TL_STAGED,
    "relayed": P.TL_RELAYED,
    "chained": P.TL_CHAINED,
    "put": P.TL_PUT,
    "emitted": P.TL_EMITTED,
    "done": 1,
    "stored": 2,
}


def _stage_times(host, graph, n=40, t0_point=0):
    """Per timeline mark, median over ``n`` replays of: ``last`` = us from the first
    CTA's entry (or the last CTA's ``t0_point`` mark) to the last CTA's mark; ``own``
    = the median over the CTAs of the us from a CTA's own entry to its mark."""
    last = {k: [] for k in MARKS}
    own = {k: [] for k in MARKS}
    spread = []
    for _ in range(n):
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline
        enter = tl[:, 0]
        t0 = int(enter.min()) if t0_point == 0 else int(tl[:, t0_point].max())
        spread.append((int(enter.max()) - int(enter.min())) * TICK_NS * 1e-3)
        for k, pt in MARKS.items():
            col = tl[:, pt]
            on = col >= enter.min()  # CTAs that made the mark in this launch
            if not bool(on.any()):
                continue
            last[k].append((int(col[on].max()) - t0) * TICK_NS * 1e-3)
            own[k].append(
                float((col[on] - enter[on]).float().median()) * TICK_NS * 1e-3
            )
    med = lambda v: float(torch.tensor(v).median()) if v else float("nan")  # noqa: E731
    return {k: (med(last[k]), med(own[k])) for k in MARKS}, med(spread)


def _report(name, S, res, nbytes, budget):
    times, spread = res
    done, own = times["done"]
    print(
        f"STAGE_TIME {name} S={S}: {done:.2f} us from the first CTA's entry to the last CTA's end "
        f"(budget {budget} us on the critical path), a CTA's own {own:.2f} us, entry spread {spread:.2f} us, "
        f"stores acknowledged {times['stored'][0]:.2f} us; {nbytes / 1e6:.1f} MB of weights = "
        f"{nbytes / (done * 1e-6) / 1e12:.1f} TB/s over the stage"
    )
    marks = {
        k: v for k, v in times.items() if v[0] == v[0] and k not in ("done", "stored")
    }
    if marks:
        print(
            f"STAGE_MARKS {name} S={S} (a build with marks is slower) last/own us: "
            + ", ".join(
                f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in times.items() if v[0] == v[0]
            )
        )


def _in_proj_host(S, stamps=False, codes=True):
    weight, scale = R.packed_in_proj(seed=11)
    host = _host(S, stamps=stamps, codes=codes)
    host.set_ptr(0, LY.P_IP, weight)
    host.set_ptr(0, LY.P_IP_S, scale)
    return host, weight, scale


def _out_proj_host(S, kind, stamps=False, codes=True):
    weight, scale = R.linear_param(HIDDEN, R.VAL_DIM, seed=31)
    host = _host(S, kind, stamps=stamps, codes=codes)
    host.set_ptr(0, LY.P_OUT, weight)
    host.set_ptr(0, LY.P_OUT_S, scale)
    og = R.acts(S, R.VAL_DIM, seed=S + 50, scale=0.3)
    host.h_in.copy_(R.acts(S, HC_DIM, seed=S + 51, scale=0.5))
    injp = R.injp_parts(S, seed=S + 52)

    def publish(tag=None):
        _publish_og(host, og, kind, tag)
        host.publish(0, "a.injp", injp, tag=tag)

    return host, weight, scale, og, publish


# in_proj variants timed: (placement, K parts summed apart: None = aiter's 1, the two
# waves of a part relay its chain)
IP_TIMED = [
    ("hv", None, True),
    ("bid", None, True),
    ("hv", None, False),
    ("hv", 2, True),
]
# out_proj variants timed: (producer kind, waves that hold a tile, K parts summed
# apart, relay): None = aiter's 4 parts on a wave each
OP_TIMED = [
    ("gdn", None, None, True),
    ("qsa", None, None, True),
    ("gdn", 8, None, True),
    ("gdn", 8, None, False),
    ("gdn", 12, None, False),
    ("gdn", 4, 1, True),
]


@needs_gpu
@pytest.mark.parametrize("S,codes", WIDTH_CODES, ids=WIDTH_IDS)
@pytest.mark.parametrize("place,sk,relay", IP_TIMED)
def test_time_in_proj(place, sk, relay, S, codes):
    host, _, _ = _in_proj_host(S, stamps=True, codes=codes)
    launch = build_in_proj(S, place, stamps=True, sk=sk, relay=relay, codes=codes)
    x = R.acts(S, HIDDEN, seed=S)
    _publish_x(host, x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    host.next_step()
    graph = host.capture(launch, before=lambda: _publish_x(host, x, host.tag_dev()))
    _report(
        f"in_proj[{place}, sk={sk}, relay={relay}, codes={codes}]",
        S,
        _stage_times(host, graph),
        IP_BYTES,
        3,
    )
    assert host.error_words() == [0, 0, 0]


@needs_gpu
def test_time_in_proj_weights_landed():
    """When a CTA's weights are in its registers (a build whose weight waves wait
    for them and mark it): the stream's rate with nothing else in the way."""
    S = 4
    host, _, _ = _in_proj_host(S, stamps=True)
    launch = build_in_proj(S, "hv", stamps=True, landed=True)
    x = R.acts(S, HIDDEN, seed=S)
    _publish_x(host, x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    host.next_step()
    graph = host.capture(launch, before=lambda: _publish_x(host, x, host.tag_dev()))
    last, own = [], []
    for _ in range(40):
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline
        enter, land = tl[:, 0], tl[:, P.TL_LANDED]
        last.append((int(land.max()) - int(enter.min())) * TICK_NS * 1e-3)
        own.append(float((land - enter).float().median()) * TICK_NS * 1e-3)
    last, own = float(torch.tensor(last).median()), float(torch.tensor(own).median())
    print(
        f"WEIGHTS_LANDED in_proj S={S}: {IP_BYTES / 1e6:.1f} MB in the registers of all 256 CTAs {last:.2f} us after the "
        f"first CTA entered ({IP_BYTES / (last * 1e-6) / 1e12:.1f} TB/s); a CTA's own 160 KB {own:.2f} us after its entry "
        f"({160e3 / (own * 1e-6) / 1e9:.0f} GB/s a CTA)"
    )


@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize("stage", ["in_proj", "qsa_proj", "out_proj"])
def test_time_breakdown(stage, S):
    """Where a stage's time goes: a build with the stages' timeline marks (slower
    than the stage: every mark waits for its store's acknowledgement)."""
    if stage == "in_proj":
        host, _, _ = _in_proj_host(S, stamps=True)
        launch = build_in_proj(S, "hv", stamps=True, detail=True)
        nbytes, budget = IP_BYTES, 3
    elif stage == "qsa_proj":
        wq, sq = R.linear_param(R.QKV_ROWS, HIDDEN, seed=21)
        wi, si = R.linear_param(R.IDX_ROWS, HIDDEN, seed=22)
        host = _host(S, "qsa", stamps=True)
        for slot, t in (
            (LY.P_IP, wq),
            (LY.P_IP_S, sq),
            (LY.P_IP2, wi),
            (LY.P_IP2_S, si),
        ):
            host.set_ptr(0, slot, t)
        launch = build_qsa_proj(S, True, stamps=True, detail=True)
        nbytes, budget = QP_BYTES, 4
    else:
        host, _, _, _, publish = _out_proj_host(S, "gdn", stamps=True)
        launch = build_out_proj(
            S, "gdn", "global", dump=False, stamps=True, detail=True
        )
        nbytes, budget = OP_BYTES, 3
    if stage != "out_proj":
        x = R.acts(S, HIDDEN, seed=S)

        def publish(tag=None):
            _publish_x(host, x, tag)

    publish()
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    host.next_step()
    graph = host.capture(launch, before=lambda: publish(host.tag_dev()))
    _report(f"{stage}[marks]", S, _stage_times(host, graph), nbytes, budget)
    assert host.error_words() == [0, 0, 0]


@needs_gpu
@pytest.mark.parametrize("S,codes", WIDTH_CODES, ids=WIDTH_IDS)
def test_time_qsa_proj(S, codes):
    wq, sq = R.linear_param(R.QKV_ROWS, HIDDEN, seed=21)
    wi, si = R.linear_param(R.IDX_ROWS, HIDDEN, seed=22)
    host = _host(S, "qsa", stamps=True, codes=codes)
    for slot, t in ((LY.P_IP, wq), (LY.P_IP_S, sq), (LY.P_IP2, wi), (LY.P_IP2_S, si)):
        host.set_ptr(0, slot, t)
    launch = build_qsa_proj(S, True, stamps=True, codes=codes)
    x = R.acts(S, HIDDEN, seed=S)
    _publish_x(host, x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    host.next_step()
    graph = host.capture(launch, before=lambda: _publish_x(host, x, host.tag_dev()))
    _report(f"qsa_proj[codes={codes}]", S, _stage_times(host, graph), QP_BYTES, 4)
    assert host.error_words() == [0, 0, 0]


@needs_gpu
@pytest.mark.parametrize("S,codes", WIDTH_CODES, ids=WIDTH_IDS)
@pytest.mark.parametrize("kind,ks,sk,relay", OP_TIMED)
def test_time_out_proj(kind, ks, sk, relay, S, codes):
    host, _, _, _, publish = _out_proj_host(S, kind, stamps=True, codes=codes)
    launch = build_out_proj(
        S, kind, "global", dump=False, stamps=True, ks=ks, sk=sk, relay=relay, codes=codes
    )  # fmt: skip
    publish()
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    host.next_step()
    graph = host.capture(launch, before=lambda: publish(host.tag_dev()))
    _report(
        f"out_proj[{kind}, ks={ks}, sk={sk}, relay={relay}, codes={codes}]",
        S,
        _stage_times(host, graph),
        OP_BYTES,
        3,
    )
    assert host.error_words() == [0, 0, 0]


# ---------------------------------------------------------------- other K associations
# (stage, waves that hold a tile, K parts summed apart, relay inside a part)
K_ASSOC = [
    ("in_proj", None, None, False),  # aiter's one part, its two halves chained apart
    ("in_proj", None, 2, True),  # the two halves scaled apart
    ("out_proj", 8, None, False),  # aiter's 4 parts, each in two pieces chained apart
    ("out_proj", 4, 1, True),  # one chain
    ("out_proj", 8, 8, True),  # 8 parts
]


@needs_gpu
@pytest.mark.parametrize("S", [4, 8])  # the widths its bound was measured on
@pytest.mark.parametrize("stage,ks,sk,relay", K_ASSOC)
def test_other_split_k_associations_differ_from_aiter(stage, ks, sk, relay, S):
    """Why the stages keep aiter's association (its split_k K parts, each one chain):
    the same products summed in another association against aiter: how many bf16
    outputs differ, and by how much. Measured, not a requirement on the stages.
    ``relay=False`` with aiter's parts (a part's pieces chained apart, then added)
    equals aiter wherever the pieces' sums are exact in fp32."""
    if stage == "in_proj":
        host, weight, scale = _in_proj_host(S)
        launch = build_in_proj(S, "hv", sk=sk, relay=relay)
        n_in, n_out = HIDDEN, LY.IP_ROWS
    else:
        host, weight, scale, _, _ = _out_proj_host(S, "gdn")
        y_out = torch.zeros(S, HIDDEN, device="cuda")
        host.set_ptr(host.n_layers, LY.G_TEST0, y_out)
        launch = build_out_proj(S, "gdn", "global", ks=ks, sk=sk, relay=relay)
        n_in, n_out = R.VAL_DIM, HIDDEN
    bad = total = worst = 0
    for rep in range(3):
        x = R.acts(S, n_in, seed=200 + rep + S, scale=0.3)
        if stage == "in_proj":
            _publish_x(host, x)
        else:
            _publish_og(host, x, "gdn")
            host.publish(0, "a.injp", R.injp_parts(S, seed=rep))
        host.run(launch)
        assert host.error_words() == [0, 0, 0]
        ref = R.fp8_linear(x, weight, scale)[0][:, :n_out].contiguous()
        if stage == "in_proj":
            reg = host.region(0, "ip")
            assert bool((reg[:, 1] == host.tag()).all())
            got = reg[:, 0].contiguous().view(torch.bfloat16).view(S, n_out)
        else:
            got = y_out.to(torch.bfloat16)
        step = (R.bits(got).int() - R.bits(ref).int()).abs()
        bad += int((step != 0).sum())
        worst = max(worst, int(step.max()))
        total += got.numel()
        host.next_step()
    print(
        f"K_ASSOC {stage} ks={ks} sk={sk} relay={relay} S={S}: {bad} of {total} bf16 outputs differ from aiter "
        f"(split_k {P.aiter_sk(stage, S)}), at most {worst} bf16 step(s)"
    )
    assert worst <= 2 and bad <= total // 500, (bad, total, worst)


@needs_gpu
def test_aiter_split_k_table():
    """``aiter_sk`` is what aiter runs on this device for every row count."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import aiter_split_k

    shapes = {
        "in_proj": [(LY.IP_PACKED_ROWS, HIDDEN)],
        "qsa_proj": [(R.QKV_ROWS, HIDDEN), (R.IDX_ROWS, HIDDEN)],
        "out_proj": [(HIDDEN, R.VAL_DIM)],
    }
    got = {}
    for stage, nk in shapes.items():
        for n, k in nk:
            got[(stage, n)] = [aiter_split_k(m, n, k) for m in range(1, 33)]
    print(
        "AITER_SK rows 1..32: "
        + "; ".join(f"{k[0]} N={k[1]}: {v}" for k, v in got.items())
    )
    for S in (1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32):
        for (stage, n), v in got.items():
            assert v[S - 1] == P.aiter_sk(stage, S), (stage, n, S, v[S - 1])


# ---------------------------------------------------------------- latency behind a late input
LATE_TICKS = (
    800  # the input is published 8 us after the launch entered: weights have landed
)


# (stage, its arguments; "gate" / "look" / "hold": the stages' switches (what the poll
# gate, the operands loaded ahead and the words kept in registers for the scales buy; at
# "hold" 40 a launch of 12 or 16 rows polls the activation a second time); "detail": a
# build with the stages' marks;
# "s1": out_proj with package S1's ``combine_rows`` after the GEMM)
LATE_CASES = [
    ("in_proj", {}),
    ("in_proj", {"late": IP_LATE}),
    ("in_proj", {"late": IP_LATE, "relay": False}),
    ("in_proj", {"late": IP_SITE, "site": True}),
    ("in_proj", {"gate": 0}),
    ("in_proj", {"look": 1}),
    ("in_proj", {"hold": 40}),
    ("in_proj", {"detail": True}),
    ("qsa_proj", {}),
    ("qsa_proj", {"site": True}),
    ("qsa_proj", {"look": 1}),
    ("qsa_proj", {"hold": 40}),
    ("qsa_proj", {"detail": True}),
    ("out_proj", {}),
    ("out_proj", {"gate": 0}),
    ("out_proj", {"look": 1}),
    ("out_proj", {"s1": True}),
    ("out_proj", {"detail": True}),
]


@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize("stage,kw", LATE_CASES)
def test_latency_behind_a_late_input(stage, kw, S):
    """The stage's time on the critical path of a layer: from the moment its input
    is published (by the CTAs of the stage before, which join late) to its last
    output, with the weights of every idle CTA in flight before."""
    kind = "qsa" if stage == "qsa_proj" else "gdn"
    host = _host(S, kind, stamps=True)
    if stage == "in_proj":
        weight, scale = R.packed_in_proj(seed=11)
        host.set_ptr(0, LY.P_IP, weight)
        host.set_ptr(0, LY.P_IP_S, scale)
        x = R.acts(S, HIDDEN, seed=S)
        ref, out_name = (
            R.fp8_linear(x, weight, scale)[0][:, : LY.IP_ROWS].contiguous(),
            "ip",
        )
    elif stage == "qsa_proj":
        wq, sq = R.linear_param(R.QKV_ROWS, HIDDEN, seed=21)
        wi, si = R.linear_param(R.IDX_ROWS, HIDDEN, seed=22)
        for slot, t in (
            (LY.P_IP, wq),
            (LY.P_IP_S, sq),
            (LY.P_IP2, wi),
            (LY.P_IP2_S, si),
        ):
            host.set_ptr(0, slot, t)
        x = R.acts(S, HIDDEN, seed=S)
        ref = torch.cat(
            [R.fp8_linear(x, wq, sq)[0], R.fp8_linear(x, wi, si)[0]], 1
        ).contiguous()
        out_name = "qp"
    else:
        weight, scale = R.linear_param(HIDDEN, R.VAL_DIM, seed=31)
        host.set_ptr(0, LY.P_OUT, weight)
        host.set_ptr(0, LY.P_OUT_S, scale)
        x = R.acts(S, R.VAL_DIM, seed=S + 50, scale=0.3)
        amax = R.og_amax_parts(x, "gdn").contiguous()
        host.set_ptr(host.n_layers, LY.G_TEST2, amax)
        host.h_in.copy_(R.acts(S, HC_DIM, seed=S + 51, scale=0.5))
        injp = R.injp_parts(S, seed=S + 52)
    if LY.og_codes(host.key):
        from qwen38_gfx1250.reference import fp8_codes_ref

        x, scales = fp8_codes_ref(x)
        host.set_ptr(host.n_layers, LY.G_TEST2, scales)
    host.set_ptr(host.n_layers, LY.G_TEST1, x)
    launch = build_late(stage, S, LATE_TICKS, **kw)

    def before(tag=None):
        if stage == "out_proj":
            host.publish(0, "a.injp", injp, tag=tag)

    before()
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    if stage != "out_proj":  # the same bits as with an early input
        _check_rows(host, out_name, ref, host.step, f"late {stage} S={S}")
    host.next_step()
    graph = host.capture(launch, before=lambda: before(host.tag_dev()))
    early, late_, acked = [], [], []
    marks = {k: [] for k in MARKS}
    for _ in range(40):
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline
        t_in = int(tl[:, 0].min())
        pub = tl[:, TL_PUB] >= t_in  # the CTAs that published in this launch
        t0 = int(tl[pub, TL_PUB].max())
        late_.append((int(tl[pub, 1].max()) - t0) * TICK_NS * 1e-3)
        early.append((int(tl[~pub, 1].max()) - t0) * TICK_NS * 1e-3)
        acked.append((int(tl[:, 2].max()) - t0) * TICK_NS * 1e-3)
        for k, pt in MARKS.items():
            col = tl[~pub, pt]
            on = col >= t_in  # the CTAs that made the mark in this launch
            if bool(on.any()):
                d = (col[on] - t0).float() * TICK_NS * 1e-3
                marks[k].append((float(d.median()), float(d.max())))
    med = lambda v: float(torch.tensor(v).median())  # noqa: E731
    budget = {"in_proj": 3, "qsa_proj": 4, "out_proj": 3}[stage]
    print(
        f"LATE_INPUT {stage} {kw} S={S}: last output {max(med(early), med(late_)):.2f} us after the input was "
        f"published (budget {budget} us): the CTAs idle before {med(early):.2f} us, the {int(pub.sum())} publishers "
        f"{med(late_):.2f} us; stores acknowledged {med(acked):.2f} us"
    )
    if kw.get("detail"):
        print(
            f"LATE_MARKS {stage} S={S} (us after the publish, the CTAs idle before: median CTA / last CTA; "
            "a build with marks is slower): "
            + ", ".join(
                f"{k} {med([m[0] for m in v]):.2f}/{med([m[1] for m in v]):.2f}"
                for k, v in marks.items()
                if v
            )
        )
    assert host.error_words() == [0, 0, 0]
