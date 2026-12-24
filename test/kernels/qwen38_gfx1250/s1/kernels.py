# SPDX-License-Identifier: Apache-2.0
"""Single-stage launches of the HC mixer and combine for the S1 stage tests (built on
the base library's stage harness).

A launch is keyed by plan "gdn,gdn": pointer-table rows 0, 1 = layers, 2 = globals,
3 = the final mixer. The sites under test:

* ``a``: layer 1's attention-side mixer reading the previous layer's MoE combine
  (mailbox ``L0.h2`` / ``L0.h2ssq``), the global ``h_in`` / ``G_HIN_SSQ`` (the first
  layer of a launch), or the token embedding rows (launch 0);
* ``m``: layer 1's MoE-side mixer reading the attention combine (``L1.h1``);
* ``final``: the model-level mixer (row 3, no combine) with the global ``x_out``.

``build_chain`` is a whole hand-off chain in one launch, for the latency test: mixer
"a" -> a stand-in block (the block output comes from a global buffer, published by
``combine_rows`` on 160 CTAs as the output projection does) -> mixer "m".
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
    ACC,
    _wmma_bf16,
    clock,
    fresh,
    mma_units,
    rsrc,
    uniform,
    unit_bf16,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import (
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MonoBuild,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mix import (
    TL_ALL,
    TL_X,
    _brow,
    _mix_down,
    _site,
    _task,
    combine_rows,
    mix_geom,
    stage_mix,
)

LAYER = 1  # the layer whose sites are tested
FINAL_ROW = 3  # pointer-table row of the final mixer (n_layers + 1)
TL_BLOCK = 32  # timeline point: the stand-in block has published its combine
TL_GO = 33  # timeline point: the stand-in block starts (its inputs "arrive")
TL_M = 24  # first timeline point of the chain's second mixer
OUT_TILES = HIDDEN // 16  # 160 block-output row tiles
PROBE_WAVES = 16


def key(
    S: int, first_src: str = "global", prelude: bool = False, codes: bool = False
) -> MonoBuild:
    """The launch key of S rows: S / 4 requests x 4 tokens (a verify, a draft extend),
    or S requests x 1 token (a draft decode) when S is not a multiple of 4. ``codes``:
    ``a.mixx`` as FP8 codes (``layout.mixx_codes``)."""
    nreq, ntok = (S // 4, 4) if S % 4 == 0 else (S, 1)
    return MonoBuild(
        plan="gdn,gdn", nreq=nreq, ntok=ntok, first_src=first_src, prelude=prelude, mixx_codes=codes
    )  # fmt: skip


def src_of(c, kind: str):
    """The residual source of a test site (``base.py``: residual sources)."""
    if kind == "mb":
        return ("mb", c.mb(LAYER - 1, "h2"), "mb", c.mb(LAYER - 1, "h2ssq"), LY.NPART)
    if kind == "global":
        return ("global", c.h_in, "global", c.gptr(LY.G_HIN_SSQ), LY.NPART)
    if kind == "ple":
        return (
            "mb",
            c.mb(LAYER - 1, "ple_h"),
            "mb",
            c.mb(LAYER - 1, "ple_ssq"),
            LY.PLE_PARTS,
        )
    assert kind == "embed", kind
    return ("embed", c.gptr(LY.G_EMBED_W))


def _site_args(site: str):
    """(pointer-table row, hc, norm / down / up / inject slots) of a test site."""
    if site == "a":
        return LAYER, "a", LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, LY.P_HCA_INJ
    if site == "m":
        return LAYER, "m", LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ
    assert site == "final", site
    return FINAL_ROW, "a", LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, None


def build_mix(
    S: int,
    kind: str = "mb",
    site: str = "a",
    base: int = 0,
    stamps: bool = False,
    codes: bool = False,
    **kw,
):
    """``stage_mix`` alone: the site's inputs come from the host. ``codes``: the launch hands
    ``a.mixx`` over as FP8 codes. ``kw``: further ``stage_mix`` options."""
    row, hc, pn, pd, pu, pi = _site_args(site)
    opts = "".join(f"_{k}{int(v)}" for k, v in sorted(kw.items()))

    @flyc.jit
    def body(c):
        src = src_of(c, "mb" if (site == "m" and kind == "mb") else kind)
        if const_expr(site == "m" and kind == "mb"):
            src = ("mb", c.mb(LAYER, "h1"), "mb", c.mb(LAYER, "h1ssq"), LY.NPART)
        x_out = c.gptr(LY.G_FIN_OUT) if site == "final" else None
        stage_mix(c, row, hc, src, pn, pd, pu, pi, x_out=x_out, base=base, **kw)

    return build_stage_kernel(
        key(S, "embed" if kind == "embed" else "global", kind == "embed", codes),
        body,
        name=f"mix_{site}_{kind}_b{base}{opts}{'_codes' if codes else ''}",
        prologue=kind == "embed",
        stamps=stamps,
    )


def build_down(S: int):
    """The down tasks of site "a" alone, on the mailbox streams, one row tile a task: the only
    waits are the streams', and the branch-3 tasks' for the other branches' partials."""

    @flyc.jit
    def body(c):
        g = _site(c, True, 1, 1)
        k = _task(c, 0, g.D, "die", 1)
        if k < g.D:
            _mix_down(
                c, g, LAYER, "a", src_of(c, "mb"),
                LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_INJ, k, TL_X, (),
            )  # fmt: skip

    return build_stage_kernel(key(S), body, name="mix_down_a_mb")


@flyc.jit
def _stand_in_block(
    c, layer, hc, src, dst, dst_ssq, out_global, tile_base, delay_ticks, wait_x
):
    """A stand-in for the stages between a mixer and its combine: row tile rg of the
    block output (fp32 [S][2560] in the global buffer G_TEST0) on the CTA ``rg`` die
    slots past ``tile_base``, one ``combine_rows`` a tile. ``wait_x``: the tile first
    polls a pair of the mixer's output (as a real block does); ``delay_ticks``: it
    then waits that many clock ticks (the block's compute time, i.e. the lead the
    next mixer's tasks get on CTAs the block does not use)."""
    rg = c.placed(tile_base, "die")
    y = rsrc(c.gptr(LY.G_TEST0), c.S * HIDDEN * 4)

    def block_val(p, t):
        w = fx.Vector(
            bo.buffer_load(y, t * HIDDEN + rg * 16 + p * 2, vec_width=2, dtype=T.f32)
        )
        return w[0], w[1]

    if rg < OUT_TILES:
        if const_expr(wait_x):
            c.poll([(c.mb(layer, hc + ".mixx"), c.tid, 1)])
        if const_expr(delay_ticks > 0):
            t0 = clock()
            now = clock()
            while (now - t0) < fx.Int64(delay_ticks):
                rocdl.s_sleep(1)
                now = clock()
        c.stamp(TL_GO)
        combine_rows(c, layer, hc, src, rg, block_val, dst, dst_ssq, out_global)
        c.stamp(TL_BLOCK)


def build_combine(
    S: int,
    kind: str = "mb",
    site: str = "a",
    out_global: bool = False,
    tile_base: int = 0,
):
    """``stage_mix`` of a site, then the stand-in block with ``combine_rows``: the new
    streams -> ``h1`` (site "a") / ``h2`` (site "m") and their partials."""
    row, hc, pn, pd, pu, pi = _site_args(site)
    assert site in ("a", "m")

    @flyc.jit
    def body(c):
        src = src_of(c, kind)
        if const_expr(site == "m"):
            src = ("mb", c.mb(LAYER, "h1"), "mb", c.mb(LAYER, "h1ssq"), LY.NPART)
        stage_mix(c, row, hc, src, pn, pd, pu, pi)
        c.fresh()
        out = "h1" if site == "a" else "h2"
        _stand_in_block(
            c,
            row,
            hc,
            src,
            c.mb(row, out),
            c.mb(row, out + "ssq"),
            out_global,
            tile_base,
            0,
            False,
        )

    return build_stage_kernel(
        key(S, "embed" if kind == "embed" else "global", kind == "embed"),
        body,
        name=f"combine_{site}_{kind}_g{int(out_global)}_t{tile_base}",
        prologue=kind == "embed",
    )


def build_chain(
    S: int,
    base_a: int = 0,
    base_m: int = 0,
    tile_base: int = 0,
    delay_ticks: int = 0,
    ends: bool = False,
    pts: int = -1,
    **kw,
):
    """mixer "a" (global source) -> stand-in block + combine (``h1``) -> mixer "m":
    the real hand-off chain of a layer's first half, stamped (the latency test).
    ``ends``: only the end stamps (a stamp costs time); ``pts``: a bit mask
    of the mixers' timeline points to stamp (default all). ``kw``: further
    ``stage_mix`` options."""
    tlp = tuple(p for p in TL_ALL if (pts >> p) & 1)
    if ends:
        tlp = (TL_X,)
    a_slots = (LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, LY.P_HCA_INJ)
    m_slots = (LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ)
    opts = "".join(f"_{k}{int(v)}" for k, v in sorted(kw.items()))

    @flyc.jit
    def body(c):
        src = src_of(c, "global")
        stage_mix(c, LAYER, "a", src, *a_slots, base=base_a, tlp=tlp, **kw)
        c.fresh()
        h1 = ("mb", c.mb(LAYER, "h1"), "mb", c.mb(LAYER, "h1ssq"), LY.NPART)
        _stand_in_block(
            c, LAYER, "a", src, h1[1], h1[3], False, tile_base, delay_ticks, True
        )
        c.fresh()
        stage_mix(c, LAYER, "m", h1, *m_slots, base=base_m, tl=TL_M, tlp=tlp, **kw)

    return build_stage_kernel(
        key(S),
        body,
        name=f"chain_a{base_a}_m{base_m}_t{tile_base}_d{delay_ticks}_p{'x' if ends else pts & 127}{opts}",
        stamps=True,
    )


def build_simd_probe(iters: int = 2000):
    """Which waves of a CTA share a SIMD: the waves whose bit is set in the int32 mask
    at G_TEST1 run ``iters`` iterations of a small ALU loop; lane 0 of each stores the
    loop's clock ticks to G_TEST0 [CTA][wave] (int32)."""

    @flyc.jit
    def body(c):
        mask = uniform(
            bo.buffer_load(rsrc(c.gptr(LY.G_TEST1)), 0, vec_width=1, dtype=T.i32)
        )
        out = rsrc(c.gptr(LY.G_TEST0), LY.GRID * PROBE_WAVES * 4)
        if ((mask >> c.wave) & 1) == 1:
            x = fx.Float32(c.lane) * 0.5 + 1.0
            i = fx.Int32(0)
            t0 = clock()
            while i < iters:
                x = x * 1.0000001 + 0.5
                i = i + 1
            t1 = clock()
            if c.lane == 0:
                ticks = fx.Int32(t1 - t0) + (x > 0.0).select(fx.Int32(0), fx.Int32(1))
                bo.buffer_store(ticks, out, c.bid * PROBE_WAVES + c.wave)

    return build_stage_kernel(key(4), body, name=f"simd_probe_{iters}")


OP_PROBES = ("wmma", "mma", "barrier", "lds", "poll1", "poll2", "load")


def build_op_probe(op: str, n: int = 16):
    """What ``n`` operations cost a wave: the waves whose bit is set in the int32 mask
    at G_TEST1 run them between two clock reads (the second one behind a branch on
    the last result, so it is read after the result exists); lane 0 stores the
    ticks to G_TEST0 [CTA][wave] (int32). ``op``:

    * "wmma": bf16 WMMAs on register operands, chained through one accumulator;
    * "mma": GEMM steps as the mixer's tasks run them (``mma_units``: the weights in
      registers before the clock starts, the B operand of each step from LDS);
    * "barrier": barriers (every wave runs them whatever the mask);
    * "lds": LDS loads, each address the value loaded before;
    * "poll1" / "poll2": ONE poll round of n specs a lane of 1 / 2 pairs (``L0.h2``,
      published by the host with the current tag);
    * "load": n plain 16-byte loads a lane of the same memory.
    """
    assert op in OP_PROBES and 1 <= n <= 24

    @flyc.jit
    def body(c):
        mask = uniform(
            bo.buffer_load(rsrc(c.gptr(LY.G_TEST1)), 0, vec_width=1, dtype=T.i32)
        )
        out = rsrc(c.gptr(LY.G_TEST0), LY.GRID * PROBE_WAVES * 4)
        g = mix_geom(c.S)
        mb = c.mb(LAYER - 1, "h2")
        live = ((mask >> c.wave) & 1) == 1
        if const_expr(op == "barrier"):
            live = c.wave >= 0
        if live:
            if const_expr(op == "mma"):
                r_w = rsrc(c.ptr(LAYER, LY.P_HCA_UP), HC_DIM * HC_LOWRANK * 2)
                base = fresh(c.m * (HC_LOWRANK // 2) + c.h * 8) & 0x1FFFFFFF
                units = [
                    unit_bf16(
                        c,
                        r_w,
                        None,
                        e % (HC_LOWRANK // 32),
                        HC_LOWRANK,
                        _brow(c, g.TACT, g.TACT_STRIDE, 32 * (e % (HC_LOWRANK // 32))),
                        base=base + (e // (HC_LOWRANK // 32)) * HC_LOWRANK * 8,
                    )
                    for e in range(n)
                ]
                # loads return in issue order: the weights are in when this poll is
                c.poll([(mb, c.tid, 1)])
            if const_expr(op == "lds"):
                fx.ptr_store(fx.Int32(g.RSTD) + c.wave, c.xi + (g.RSTD + c.wave))
                c.barrier()
            t0 = clock()
            # (a zero the compiler cannot fold: what is timed depends on the clock read)
            zi = fx.Int32(t0 >> 62)
            zf = fx.Float32(zi)
            if const_expr(op == "wmma"):
                seed = fx.Vector.from_elements(
                    [c.lane + 1 + zi, c.lane * 3 + 7] * 4, fx.Int32
                )
                acc = fx.Vector.from_elements([zf] * ACC, fx.Float32)
                for _ in range_constexpr(n):
                    acc = _wmma_bf16(
                        seed.bitcast(fx.BFloat16), seed.bitcast(fx.BFloat16), acc
                    )
                res = acc[0].bitcast(fx.Int32)
            elif const_expr(op == "mma"):
                acc0 = [fx.Vector.from_elements([zf] * ACC, fx.Float32)] * c.NCT
                res = mma_units(c, acc0, units, c.NCT)[0][0].bitcast(fx.Int32)
            elif const_expr(op == "barrier"):
                for _ in range_constexpr(n):
                    c.barrier()
                res = zi
            elif const_expr(op == "lds"):
                res = fx.Int32(g.RSTD) + c.wave + zi
                for _ in range_constexpr(n):
                    res = fx.ptr_load(c.xi + res)
            elif const_expr(op in ("poll1", "poll2")):
                npair = 1 if op == "poll1" else 2
                got = c.poll(
                    [(mb, c.tid * 32 + 2 * i + zi, npair) for i in range(n)], 24
                )
                res = got[0][0]
                for i in range_constexpr(1, n):
                    res = res ^ got[i][0]
            else:
                r = rsrc(mb)
                res = zi
                for i in range_constexpr(n):
                    w = fx.Vector(
                        bo.buffer_load(
                            r, (c.tid * 32 + 2 * i) * 2 + zi, vec_width=4, dtype=T.i32
                        )
                    )
                    res = res ^ w[0]
            if uniform(res) != 0x7FC12345:
                t1 = clock()
                if c.lane == 0:
                    bo.buffer_store(
                        fx.Int32(t1 - t0), out, c.bid * PROBE_WAVES + c.wave
                    )

    return build_stage_kernel(key(4), body, name=f"op_probe_{op}_{n}")


def build_site(
    bench_key: MonoBuild, site: str, src_kind: str = "global", out_global: bool = False
):
    """A launch of one HC site of a recorded layer for B2's ``StageBench`` (its key
    has the one layer: row 0; row 1 the globals; row 2 the final mixer):

    * "a": mixer "a" (source: "global" ``h_in``, or the "ple" / "mtp" mailboxes) ->
      stand-in block (the recorded block output at G_TEST0) + ``combine_rows`` ->
      ``h1`` / ``h1ssq``;
    * "m": mixer "m" (source ``h1`` / ``h1ssq``, published by the host) -> stand-in
      block + ``combine_rows`` -> ``h2`` / ``h2ssq`` (+ the global ``h_out``);
    * "final": the model-level mixer of the global ``h_in`` -> row 2's ``a.mixx`` and
      the global x buffer.
    """
    n_layers = len(bench_key.layers)

    @flyc.jit
    def body(c):
        if const_expr(site == "a"):
            if const_expr(src_kind == "global"):
                src = ("global", c.h_in, "global", c.gptr(LY.G_HIN_SSQ), LY.NPART)
            elif const_expr(src_kind == "ple"):
                src = ("mb", c.mb(0, "ple_h"), "mb", c.mb(0, "ple_ssq"), LY.PLE_PARTS)
            else:
                src = ("mb", c.mb(0, "mtp_h"), "mb", c.mb(0, "mtp_ssq"), LY.NPART)
            stage_mix(
                c, 0, "a", src, LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, LY.P_HCA_INJ
            )
            c.fresh()
            _stand_in_block(
                c, 0, "a", src, c.mb(0, "h1"), c.mb(0, "h1ssq"), False, 0, 0, False
            )
        elif const_expr(site == "m"):
            src = ("mb", c.mb(0, "h1"), "mb", c.mb(0, "h1ssq"), LY.NPART)
            stage_mix(
                c, 0, "m", src, LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ
            )
            c.fresh()
            _stand_in_block(
                c, 0, "m", src, c.mb(0, "h2"), c.mb(0, "h2ssq"), out_global, 0, 0, False
            )
        else:
            src = ("global", c.h_in, "global", c.gptr(LY.G_HIN_SSQ), LY.NPART)
            stage_mix(
                c, n_layers + 1, "a", src, LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, None,
                x_out=c.gptr(LY.G_FIN_OUT),
            )  # fmt: skip

    return build_stage_kernel(
        bench_key, body, name=f"site_{site}_{src_kind}_g{int(out_global)}"
    )
