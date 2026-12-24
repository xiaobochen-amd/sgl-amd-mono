# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 monokernel, package S1: the hyper-connection (HC) mixer
(``stage_mix``) and combine (``combine_rows``) on one MI455, each launched alone
through the stage harness (256 CTAs x 512 threads; inputs published into mailbox
regions / global buffers with the launch's tag, outputs read back).

* the reference (``s1/ref.py``: float64 with the error envelope of fp32 accumulation
  and of the bf16 rounding points) against SGLang's own ``GatedResidual`` on this
  GPU (``grouped_gemma_rmsnorm`` + ``hc_mix_twopass`` + ``hc_combine_split``);
* ``stage_mix`` for S = 4 and 8 rows (and 1 .. 32), the residual sources (mailbox,
  global ``h_in``, token embedding rows, the PLE's output), the MoE-side site and
  the final mixer: rstd, the fp32 down / inject partials, the combine gate and the
  block input x, eager and under CUDA graph replay with new inputs each replay;
* ``combine_rows``: the new streams and their sum-of-squares partials, to a mailbox
  and to the global ``h_out``;
* SGLang's recorded forwards (B2's fixtures): the sites of a GDN layer, of the PLE
  layer, of the QSA layer and of the MTP draft, and the final mixer, on SGLang's
  inputs against SGLang's outputs;
* the chain mixer -> block -> combine -> mixer in one launch (what a layer does) and
  its latency inside a graph replay (reported against the 3 us budget).

The bound every comparison uses is stated in ``s1/ref.py``: fp32 GEMM outputs within
1e-6 of the largest output, norm / sigmoid / SiLU within 1e-6 relative, and every
bf16 output the rounding of a value inside that tolerance.

``QWEN38_TEST_TIMEOUT=1`` adds the launches that must stop: a down task's wait for a pair
that never comes (``test_a_starved_down_task_stops_the_launch``). The guard stops them with
a GPU page fault ON PURPOSE: the kernel log gets fault lines, and the driver has to tear the
queue down. Alone, last, on a card nobody else needs.
"""

import os
import re
import subprocess
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

on_gfx1250 = (
    torch.cuda.is_available()
    and bool(torch.version.hip)
    and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
)
needs_gpu = pytest.mark.skipif(not on_gfx1250, reason="needs a gfx1250 GPU")

WIDTHS = [4, 8, 12, 16]
REPLAYS = 3


def _ref_cpu(h, w, ssq=None):
    from s1 import ref as R

    return R.mix(h.cpu(), w["norm"].cpu(), w["down"].cpu(), w["up"].cpu(), w["inj"].cpu() if "inj" in w else None,
                 None if ssq is None else ssq.cpu())  # fmt: skip


# ---------------------------------------------------------------- task map (CPU)
@pytest.mark.parametrize("S", [4, 8, 12, 16, 32])
@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("tiles", [1, 2])
def test_task_map(S, inject, tiles):
    """The site's tasks fit one cache die, every (row tile, branch) and every output
    column group has exactly one task, and the LDS areas do not overlap."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mix as MX

    g = MX.mix_geom(S, inject, tiles)
    assert g.TASKS <= LY.DIE_CTAS
    held = [
        (k // MX.KS * tiles + j, k % MX.KS) for k in range(g.D) for j in range(tiles)
    ]
    held = [(rg, b) for rg, b in held if rg < g.TILES]
    assert sorted(held) == [(rg, b) for rg in range(g.TILES) for b in range(4)]
    assert g.U * 16 >= MX.UP_GROUPS > (g.U - 1) * 16
    ctas = [LY.task_cta(k, 0, "die") for k in range(g.TASKS)]
    assert len({LY.die_of(b) for b in ctas}) == 1 and len(set(ctas)) == g.TASKS
    m = LY.lds_map(S)
    assert tiles * g.NCT * LY.RED_SLOT <= g.RSTD < g.HN < g.TACT < g.END <= m.PERS
    # the frozen mailbox regions hold the site's private layout
    pairs = dict(LY.region_pairs(S, S // 4))
    assert pairs["a.mixd"] >= (MX.GATE_SLOT + 1) * S * 320 and MX.KS <= MX.GATE_SLOT
    assert pairs["a.injp"] == (MX.GATE_SLOT + 1) * S * 4 and pairs["a.mixx"] == S * 1280


@pytest.mark.parametrize("kind", ["gdn", "qsa"])
@pytest.mark.parametrize("R_", [1, 2, 3, 4, 8])
def test_launch_placement(kind, R_):
    """The launch's sites: every site on one die, or the MoE site at the same slots of both,
    a CTA one task at most, the MoE site's down tasks on CTAs without an out_proj tile, and
    the router's tiles on CTAs of one die without a task of the MoE site, which has down
    tasks on that die (``stage_router``)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.kernel import launch_place
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mix as MX
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import proj

    at = launch_place(kind, 4 * R_, R_)
    assert at.mix_a.dies == 1 and at.mix_m.dies == (2 if 2 < R_ <= 4 else 1)
    for site in (at.mix_a, at.mix_m):
        g = MX.mix_geom(4 * R_ // site.dies, True, site.tiles)
        assert g.END <= LY.lds_map(4 * R_).PERS
        up0 = site.base + g.D if site.base_up is None else site.base_up
        slots = [d * LY.DIE_CTAS for d in range(site.dies)]
        down = {LY.task_cta(k, s + site.base, "die") for s in slots for k in range(g.D)}
        up = {LY.task_cta(u, s + up0, "die") for s in slots for u in range(g.U)}
        assert not down & up and len(down | up) == site.dies * g.TASKS
        assert len({LY.die_of(b) for b in down | up}) == site.dies
    out = {proj.out_proj_cta(rg, at.out) for rg in range(LY.OUT_RG)}
    assert not down & out
    router = {LY.task_cta(k, at.router, "die") for k in range(LY.ROUTER_RG)}
    assert not router & (down | up)
    router_dies = {LY.die_of(b) for b in router}
    assert len(router_dies) == 1 and router_dies <= {LY.die_of(b) for b in down}


def test_down_tiles_boundary():
    """The tiles a down task holds: one while the CTAs suffice, then two, and none where
    neither fits or the exchange slots do not hold two: the launch then takes the
    default placement."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.kernel import launch_place
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mix as MX

    one, two = MX.down_tasks(True, 1), MX.down_tasks(True, 2)
    assert [MX.down_tiles(4, n) for n in (one, one - 1, two, two - 1)] == [1, 2, 2, 0]
    wide = 16 * (LY.RED_SLOTS // 2 + 1)  # rows whose two tiles need more slots
    assert MX.down_tiles(wide, one) == 1 and MX.down_tiles(wide, one - 1) == 0
    for kind in ("gdn", "qsa"):
        assert launch_place(kind, 4, 1).mix_m.tiles == 2
        assert launch_place(kind, wide, 1).mix_m == MX.MixPlace(0)


# ---------------------------------------------------------------- reference vs SGLang
@needs_gpu
@pytest.mark.parametrize("S", WIDTHS + [1, 32])
@pytest.mark.parametrize("seed", [0, 1])
def test_reference_matches_sglang(S, seed):
    """SGLang's ``GatedResidual`` (mix and combine, as the gfx1250 decode path
    dispatches them) lies inside the reference's envelope: the reference is the math
    SGLang runs, rounding points included."""
    from s1 import ref as R
    from s1.sglang_ref import sglang_site

    dev = torch.device("cuda")
    w = R.random_site(100 + seed, device=dev)
    h, y = R.random_streams(200 + seed + S, S, dev)
    sg = sglang_site(w, h, y)
    assert sg["paths"] == {
        "mix": "hc_mix_twopass",
        "combine": "hc_combine_split",
        "norm": "grouped_gemma_rmsnorm",
    }
    ref = _ref_cpu(h, w)
    comb = R.combine(h.cpu(), y.cpu(), ref.gate)
    lines = []
    ok = True
    for good, msg in (
        R.check_bf16("SGLang hc_norm", sg["hn"].cpu(), ref.hn_pre),
        R.check_bf16("SGLang mix", sg["x"].cpu(), ref.x_pre),
        R.check_bf16("SGLang combine", sg["h_new"].cpu(), comb.pre),
    ):
        ok &= good
        lines.append(msg)
    print("\n".join(lines))
    assert ok, "\n".join(lines)


# ---------------------------------------------------------------- stage_mix
def _run_mix(S, kind, site, seeds=(11,), graph=True, sites=None, **kw):
    """Launch ``stage_mix`` of one site eagerly for ``seeds[0]`` and, with ``graph``,
    replay a captured CUDA graph for further seeds; every result against the
    reference. Returns the report lines."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    inject, dies = site != "final", kw.get("dies", 1)
    w = (sites or {}).get(site) or R.random_site(
        7 if site == "a" else 8 if site == "m" else 9, inject
    )
    host = H.MixHost(S, {site: w}, kind)
    launch = K.build_mix(S, kind, site, **kw)
    lines = []

    def verify(h, ssq, what):
        assert host.error_words() == [0, 0, 0], what
        got = host.read_mix(site, dies)
        ref = _ref_cpu(h, w, ssq)
        ok, ls = H.check_mix({k: v.cpu() for k, v in got.items()}, ref, inject)
        lines.extend(f"S={S} {kind} {site} {what}: {ln}" for ln in ls)
        assert ok, "\n".join(lines)
        assert host.written_counts(site) == H.expected_written(S, inject, dies), what
        if site == "final":
            assert torch.equal(host.x_out, got["x"]), "global x_out differs from mixx"
        return got

    nparts = 64 if kind == "ple" else 160
    # the launch's input buffers: a captured graph publishes from these
    h_buf, _, tok_buf = host.streams(seeds[0])

    def publish(tag=None):
        return host.publish_streams(h_buf, tok_buf, site, tag=tag)

    ssq = publish()
    host.run(launch)
    eager = verify(h_buf, ssq, "eager")
    host.next_step()
    if graph:
        gr = host.capture(launch, before=lambda: publish(tag=host.tag_dev()))
        host.back = 1  # a replay ends with the step moved on
        for i, seed in enumerate(tuple(seeds) + (1000 + S,)):
            h2, _, tok2 = host.streams(seed)
            h_buf.copy_(h2)
            if tok_buf is not None:
                tok_buf.copy_(tok2)
            gr.replay()
            torch.cuda.synchronize()
            ssq2 = None if kind == "embed" else R.ssq_partials(h_buf, nparts)
            got = verify(h_buf, ssq2, f"replay {i}")
            if i == 0:
                for name in eager:
                    assert torch.equal(got[name], eager[name]), (
                        f"replay differs from eager in {name}"
                    )
    return lines


@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize(
    "kind,site",
    [
        ("mb", "a"),
        ("global", "a"),
        ("embed", "a"),
        ("ple", "a"),
        ("mb", "m"),
        ("mb", "final"),
    ],
)
def test_mix(S, kind, site):
    lines = _run_mix(S, kind, site, seeds=(11, 12))
    print("\n".join(lines))


@needs_gpu
@pytest.mark.parametrize("S", [8, 12, 16])
@pytest.mark.parametrize("kind", ["mb", "global", "embed"])
def test_mix_as_fp8_codes(S, kind):
    """``layout.mixx_codes``: a layer's attention site hands over SGLang's quantization of the
    x the bf16 build hands over, byte for byte, with everything else as in that build; eager
    and in a graph on changing inputs. The other sites do not change."""
    from qwen38_gfx1250.reference import fp8_codes_ref
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = H.MixHost(S, {"a": R.random_site(7)}, kind)
    old, new = (K.build_mix(S, kind, "a", codes=c) for c in (False, True))
    h_buf, _, tok_buf = host.streams(31)

    def inputs(seed):
        h, _, tok = host.streams(seed)
        h_buf.copy_(h)
        if tok_buf is not None:
            tok_buf.copy_(tok)

    def publish(tag=None):
        host.publish_streams(h_buf, tok_buf, "a", tag=tag)

    def check(got, want, what):
        codes, scale = fp8_codes_ref(want["x"])
        top = want["x"].float().abs().view(S, LY.MIX_UPS, -1).amax(-1)
        want = {**want, "x": codes, "x_scale": scale, "x_amax": top}
        assert got.keys() == want.keys()
        for name in want:
            assert torch.equal(got[name], want[name]), (what, name)

    want, seeds = {}, (31, 32, 33)
    for seed in seeds:
        inputs(seed)
        publish()
        host.run(old)
        want[seed] = {k: v.clone() for k, v in host.read_mix("a").items()}
        host.next_step()
        publish()
        host.run(new)
        assert host.error_words() == [0, 0, 0]
        check(host.read_mix("a", codes=True), want[seed], f"eager {seed}")
        host.next_step()
    graph = host.capture(new, before=lambda: publish(tag=host.tag_dev()))
    host.back = 1  # a replay ends with the step moved on
    for i in range(60):
        seed = seeds[(i * 2 + i // 3) % 3]
        inputs(seed)
        graph.replay()
        torch.cuda.synchronize()
        assert host.error_words() == [0, 0, 0]
        check(host.read_mix("a", codes=True), want[seed], f"replay {i}")
    if kind == "mb":
        for site in ("m", "final"):
            _run_mix(S, "mb", site, seeds=(34,), graph=False, codes=True)


@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize("base", [4, 130, 200])
def test_mix_placement(S, base):
    """The site at other die slots (one that wraps around the die boundary)."""
    lines = _run_mix(S, "mb", "a", seeds=(13,), base=base)
    print("\n".join(lines))


@needs_gpu
@pytest.mark.parametrize("S", [1, 4, 8, 12, 16, 32])
@pytest.mark.parametrize("site", ["a", "final"])
@pytest.mark.parametrize("dies", [1, 2])
def test_mix_two_tiles(S, site, dies):
    """Two row tiles a down task and the up tasks at a base of their own, as the launch
    places the MoE site, on one die or half of the rows on each: against the reference,
    and bit for bit the default placement."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    if dies == 2 and (S % 2 or S > 16):
        # (32 rows on one die are two column tiles, compiled apart: a last bit of x differs
        # from the same rows in launches of 16, with or without the second die)
        pytest.skip("a launch splits even row counts up to 16")
    place = dict(base=80, base_up=0, tiles=2, dies=dies)
    lines = _run_mix(S, "mb", site, seeds=(14,), graph=S in WIDTHS, **place)
    print("\n".join(lines))
    host = H.MixHost(S, {site: R.random_site(5, site != "final")}, "mb")
    h, _, tok = host.streams(15)
    got = []
    for kw in ({}, place):
        host.publish_streams(h, tok, site)
        host.run(K.build_mix(S, "mb", site, **kw))
        assert host.error_words() == [0, 0, 0]
        out = host.read_mix(site, kw.get("dies", 1))
        got.append({k: v.clone() for k, v in out.items()})
        host.next_step()
    # (which partials are published goes by the rows a die takes: compare the common ones)
    n = min(len(g["part"]) for g in got)
    for g in got:
        g["part"] = g["part"][:n]
    for name in got[0].keys() & got[1].keys():
        assert torch.equal(got[0][name], got[1][name]), name


@needs_gpu
@pytest.mark.parametrize("R_", [1, 2, 3, 4])
@pytest.mark.parametrize("kind", ["gdn", "qsa"])
def test_moe_site_as_a_launch_places_it(R_, kind):
    """The MoE site at the slots, tiles and dies ``launch_place`` gives a layer of ``kind``:
    against the reference, and bit for bit the default placement."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    from sgl_amd_mono.qwen38_flash_next.gfx1250.kernel import launch_place

    S = 4 * R_
    place = launch_place(kind, S, R_).mix_m._asdict()
    lines = _run_mix(S, "mb", "m", seeds=(16,), **place)
    print("\n".join(lines))
    host = H.MixHost(S, {"m": R.random_site(6, True)}, "mb")
    h, _, tok = host.streams(17)
    got = []
    for kw in ({}, place):
        host.publish_streams(h, tok, "m")
        host.run(K.build_mix(S, "mb", "m", **kw))
        assert host.error_words() == [0, 0, 0]
        out = host.read_mix("m", kw.get("dies", 1))
        got.append({k: v.clone() for k, v in out.items()})
        host.next_step()
    for name in ("x", "gate"):
        assert torch.equal(got[0][name], got[1][name]), name


@needs_gpu
@pytest.mark.parametrize("S", [1, 2, 12, 16, 32])
def test_mix_wide(S):
    """The other row counts the launch is parameterized for: a draft decode's R x 1
    rows and the verify widths beyond R = 2 (eager only)."""
    lines = _run_mix(S, "mb", "a", seeds=(21,), graph=False)
    print("\n".join(lines))


@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize("site", ["L0.m", "final"])
def test_mix_real_weights(S, site):
    """The same on real checkpoint weights (skipped without the dump)."""
    path = os.environ.get("S1_REAL_HC", "/s1/real_hc.pt")
    if not os.path.exists(path):
        pytest.skip(f"no real HC weights at {path}")
    real = torch.load(path)[site]
    name = "final" if site == "final" else "m"
    lines = _run_mix(S, "mb", name, seeds=(31,), graph=False, sites={name: real})
    print("\n".join(lines))


# ---------------------------------------------------------------- combine_rows
@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize(
    "kind,site,out_global",
    [
        ("mb", "a", False),
        ("global", "a", True),
        ("embed", "a", False),
        ("mb", "m", True),
    ],
)
def test_combine(S, kind, site, out_global):
    """``stage_mix`` then a stand-in block that calls ``combine_rows`` on 160 CTAs: the
    new streams, their sum-of-squares partials, the global ``h_out`` copy; eager
    and under graph replay."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    w = R.random_site(17 if site == "a" else 18)
    host = H.MixHost(S, {site: w}, kind)
    launch = K.build_combine(S, kind, site, out_global)
    out = "h1" if site == "a" else "h2"
    lines = []

    def verify(h, y, ssq, what):
        assert host.error_words() == [0, 0, 0], what
        ref = _ref_cpu(h, w, ssq)
        comb = R.combine(h.cpu(), y.cpu(), ref.gate)
        got = host.read(K.LAYER, out).view(S, R.HC_DIM)
        good, msg = R.check_bf16("combined streams", got.cpu(), comb.pre)
        lines.append(f"S={S} {kind} {site} {what}: {msg}")
        assert good, "\n".join(lines)
        # the partials are the fp32 sums of squares of the 16 values the kernel published
        part = host.read(K.LAYER, out + "ssq").view(S, 4, LY.NPART)
        want = (got.double().view(S, 4, LY.NPART, 16) ** 2).sum(-1)
        rel = ((part.double() - want).abs() / want.clamp_min(1e-30)).max().item()
        lines.append(f"S={S} {kind} {site} {what}: ssq partials max rel err {rel:.2e}")
        assert rel <= 1e-6, rel
        if out_global:
            assert torch.equal(host.h_out, got), (
                "global h_out differs from the mailbox streams"
            )
            assert torch.equal(host.hout_ssq, part), "global partials differ"
        return got

    h, y, tok = host.streams(41)
    host.y.copy_(y.float())
    ssq = host.publish_streams(h, tok, site)
    host.run(launch)
    eager = verify(h, y, ssq, "eager")
    host.next_step()
    gr = host.capture(
        launch, before=lambda: host.publish_streams(h, tok, site, tag=host.tag_dev())
    )
    host.back = 1  # a replay ends with the step moved on
    for i, seed in enumerate((41, 42)):
        h2, y2, tok2 = host.streams(seed)
        h.copy_(h2)
        host.y.copy_(y2.float())
        if tok is not None:
            tok.copy_(tok2)
        gr.replay()
        torch.cuda.synchronize()
        got = verify(
            h2, y2, None if kind == "embed" else R.ssq_partials(h2), f"replay {i}"
        )
        if i == 0:
            assert torch.equal(got, eager), "replay differs from eager"
    print("\n".join(lines))


# ---------------------------------------------------------------- B2's oracle (SGLang's forward)
# The recorded forwards of SGLang itself (fixtures of the tiny model with the real
# geometry): the HC sites of a GDN layer, of layer 1 (its attention site reads the
# PLE output), of the QSA layer, and of the MTP draft layer in both draft modes. The
# launches get SGLang's bits as inputs (streams, block outputs).
#
# Acceptance against SGLang's outputs (``_accept``). The mixer accumulates its GEMMs
# in fp32 in another order than SGLang's kernels, so an output is SGLang's value
# unless a rounding on the way (hn, tt, the output itself) sits on a tie within fp32
# accumulation tolerance: the two then differ by a bf16 step there and by what that
# step does to everything computed from it. In bf16 steps OF THE OUTPUT this is not
# bounded where the output cancels (1e-3 of its row's scale: a few elements in 1e4
# come out 2 - 7 steps apart, 1e-5 of the row's scale), so the bound is stated on
# the computation: with ``ref.py``'s envelope of SGLang's inputs (fp32 GEMMs within
# 1e-6 of their largest output, norm / sigmoid / SiLU within 1e-6 relative, every
# bf16 value the rounding of a value inside that)
#   * the kernel's output lies inside the envelope,
#   * SGLang's recorded output lies inside the same envelope (so the envelope is
#     about SGLang's computation, not about ours), and
#   * at most ``STEP_RATE`` of the elements are more than one bf16 step from
#     SGLang's (B2's ``ulp`` acceptance of these regions, which the others meet).
ORACLE_SITES = [
    ("verify", 0, "global"),
    ("verify", 1, "ple"),
    ("verify", 3, "global"),
    ("draft_extend", 0, "mtp"),
    ("draft_decode", 0, "mtp"),
]
A_IN = {"global": (), "ple": ("ple_h", "ple_ssq"), "mtp": ("mtp_h", "mtp_ssq")}
SITE_OUT = {"a": ("a.mixx", "h1", "h1ssq"), "m": ("m.mixx", "h2", "h2ssq")}
STEP_RATE = 1e-3


def _oracle_bench(step, layer):
    """B2's ``StageBench`` of a recorded layer with the block output in a global
    test buffer (G_TEST0: the attention block's y or the MoE's)."""
    from qwen38_gfx1250.mailbox_host import StageBench

    bench = StageBench(step, layer)
    bench.y_buf = bench.t["a"]["y"].float().contiguous()
    bench.set_test_ptr(0, bench.y_buf)
    return bench


def _site_in(bench, site, src_kind="global"):
    """SGLang's streams a site of the bench's layer reads."""
    if site == "m":
        return bench.regions["h1"].value
    if src_kind == "global":
        return bench.t["h_in"]
    return bench.regions["ple_h" if src_kind == "ple" else "mtp_h"].value


def _oracle_ref(W, prefix, h, inject=True):
    """``ref.py``'s envelope of a site on SGLang's streams ``h`` and weights."""
    from s1 import ref as R

    return R.mix(
        h.reshape(h.shape[0], R.HC_DIM),
        W[prefix + "hc_norm.weight"],
        W[prefix + "input_mix_weight_down.weight"],
        W[prefix + "input_mix_weight_up.weight"],
        W[prefix + "block_inject_weight.weight"] if inject else None,
    )


def _site_prefix(bench, site):
    side = "attn" if site == "a" else "mlp"
    return f"model.layers.{bench.layer}.{side}_hyper_connection."


def _accept(what, got, want, pre, rep, lines):
    """A bf16 output ``got`` against SGLang's ``want`` (``rep``: B2's comparison of
    the two) and the envelope ``pre`` of SGLang's inputs: see the section comment."""
    from s1 import ref as R

    ok_k, msg_k = R.check_bf16(f"{what}: ours", got, pre)
    ok_s, msg_s = R.check_bf16(f"{what}: SGLang's", want, pre)
    lines += [str(rep), "    " + msg_k, "    " + msg_s]
    text = "\n".join(lines[-3:])
    assert rep.stale == 0, text
    assert ok_s, "the envelope does not hold SGLang's own output\n" + text
    assert ok_k, text
    assert rep.bad <= STEP_RATE * rep.total, text


def _accept_ssq(what, part, got_h, want_h, expect, rep, lines):
    """The sum-of-squares partials ``part`` [S, 4, 160] beside the streams ``got_h``
    the launch published: they are the fp32 sums of squares of those 16 values
    (rel 1e-6), and differ from SGLang's (B2's ``expect``: rel 1e-5 of the row
    maximum) only where a value of ours is not SGLang's bits."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    S = got_h.shape[0]
    tiles = (S, 4, LY.NPART, 16)
    own = (got_h.double().reshape(tiles) ** 2).sum(-1)
    rel = ((part.double().reshape(own.shape) - own).abs() / own.clamp_min(1e-30)).max()
    want = expect.value.double().reshape(own.shape)
    scale = want.abs().reshape(S, -1).amax(1).reshape(S, 1, 1)
    off = (part.double().reshape(own.shape) - want).abs() > expect.tol * scale
    differs = (got_h.reshape(tiles) != want_h.reshape(tiles)).any(-1)
    lines.append(
        f"{rep}\n    {what}: max rel error against the published streams "
        f"{rel.item():.2e}; {int(off.sum())} partials off SGLang's, "
        f"{int((off & ~differs).sum())} of them over streams with SGLang's bits"
    )
    assert rep.stale == 0, lines[-1]
    assert rel.item() <= 1e-6, lines[-1]
    assert not bool((off & ~differs).any()), lines[-1]


def _accept_site(bench, site, h_in, got, reps, lines):
    """One site's outputs ``got`` {mixx, h, ssq} against SGLang's trace."""
    from s1 import ref as R

    t = bench.t[site]
    ref = _oracle_ref(bench.W, _site_prefix(bench, site), h_in)
    comb = R.combine(h_in.reshape(h_in.shape[0], R.HC_DIM), t["y"], ref.gate)
    mixx, hname, sname = SITE_OUT[site]
    tag = f"L{bench.layer}.{site} {bench.step.kind} #{bench.step.index}"
    ok, msg = R.check_bf16(f"{tag} hn: SGLang's", t["hn"], ref.hn_pre)
    assert ok, "the envelope does not hold SGLang's own normed streams: " + msg
    _accept(f"{tag} mixx", got[mixx], t["x"], ref.x_pre, reps[mixx], lines)
    _accept(f"{tag} {hname}", got[hname], t["h"], comb.pre, reps[hname], lines)
    _accept_ssq(
        f"{tag} {sname}", got[sname], got[hname], t["h"], bench.regions[sname],
        reps[sname], lines,
    )  # fmt: skip
    return ref


def _oracle_site(bench, site, src_kind, lines):
    """Launch one site of the bench's layer eagerly (the m site with the global
    ``h_out`` copy) and accept it against SGLang's trace, private regions included."""
    from s1 import host as H
    from s1 import kernels as K

    host = bench.host
    bench.y_buf.copy_(bench.t[site]["y"].float())
    if site == "a":
        bench.publish(*A_IN[src_kind])
        bench.run(K.build_site(bench.key, "a", src_kind))
    else:
        bench.publish("h1", "h1ssq")
        bench.run(K.build_site(bench.key, "m", out_global=True))
    assert host.error_words() == [0, 0, 0]
    got = {n: bench.read(n)[0] for n in SITE_OUT[site]}
    reps = {n: bench.compare(n) for n in SITE_OUT[site]}
    ref = _accept_site(bench, site, _site_in(bench, site, src_kind), got, reps, lines)
    # the site's private regions: rstd, the branch partials, the inject partials, the gate
    ok, msgs = H.check_mix(H.read_site(host, 0, site), ref)
    lines += ["    " + m for m in msgs]
    assert ok, "\n".join(msgs)
    if site == "m":
        h2, ssq = got["h2"], got["h2ssq"]
        assert torch.equal(host.h_out.reshape(-1), h2.reshape(-1)), "h_out != h2"
        assert torch.equal(bench.hout_ssq.reshape(-1), ssq.reshape(-1)), "G_HOUT_SSQ"
    host.next_step()


@needs_gpu
@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4"], ids=["R1", "R2", "R3", "R4"])
@pytest.mark.parametrize("kind,layer,src_kind", ORACLE_SITES, ids=lambda v: str(v))
def test_oracle_sites(name, kind, layer, src_kind):
    """Both HC sites of a recorded layer against SGLang's forward: mixx, the streams
    after the combine and their partials (and the global ``h_out`` copy)."""
    from qwen38_gfx1250.conftest import load_fixture

    fx = load_fixture(name)
    lines = []
    for index in range(2):
        bench = _oracle_bench(fx.step(kind, index), layer)
        _oracle_site(bench, "a", src_kind, lines)
        _oracle_site(bench, "m", src_kind, lines)
    print("\n".join(lines))


@needs_gpu
@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4"], ids=["R1", "R2", "R3", "R4"])
@pytest.mark.parametrize(
    "kind,layer", [("verify", 3), ("draft_extend", 0), ("draft_decode", 0)]
)
def test_oracle_final_mixer(name, kind, layer):
    """The model-level mixer (the target's after layer 3 of the tiny model, the MTP
    draft's) on SGLang's final streams against SGLang's x: the mailbox and the
    global buffer the logits processor reads."""
    from qwen38_gfx1250 import reference as REF
    from qwen38_gfx1250.conftest import load_fixture
    from qwen38_gfx1250.mailbox_host import _ssq_partials, compare
    from s1 import host as H
    from s1 import kernels as K

    fx = load_fixture(name)
    lines = []
    for index in range(2):
        step = fx.step(kind, index)
        bench = _oracle_bench(step, layer)
        host = bench.host
        h = step.trace["h"]  # the streams after the last layer
        host.h_in.copy_(h)
        bench.hin_ssq.copy_(_ssq_partials(h))
        bench.run(K.build_site(bench.key, "final"))
        assert host.error_words() == [0, 0, 0]
        row = len(bench.key.layers) + 1
        got = H.read_site(host, row, "a", inject=False)
        want = step.trace["final"]["x"]
        ref = _oracle_ref(bench.W, "model.hyper_connection_mixer.", h, inject=False)
        what = f"final x ({kind} #{index})"
        rep = compare(got["x"], REF.Expect(want, "ulp", REF.ULP), None, what)
        _accept(what, got["x"], want, ref.x_pre, rep, lines)
        ok, msgs = H.check_mix(got, ref, inject=False)
        assert ok, "\n".join(msgs)
        assert torch.equal(bench.x_buf, got["x"]), "the global x buffer != mixx"
    print("\n".join(lines))


@needs_gpu
@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4"], ids=["R1", "R2", "R3", "R4"])
@pytest.mark.parametrize("site", ["a", "m"])
def test_oracle_graph_replay(name, site):
    """A site of a GDN layer under CUDA graph replay on four recorded steps (new
    data at the same addresses, the step moving on): accepted against SGLang's
    trace every time."""
    from qwen38_gfx1250.conftest import load_fixture
    from qwen38_gfx1250.mailbox_host import decode
    from s1 import kernels as K

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    fx = load_fixture(name)
    steps = fx.steps("verify")
    bench = _oracle_bench(steps[0], 0)
    host = bench.host
    ins, outs = ((), SITE_OUT["a"]) if site == "a" else (("h1", "h1ssq"), SITE_OUT["m"])
    launch = K.build_site(bench.key, site, "global")
    bench.y_buf.copy_(bench.t[site]["y"].float())
    bench.publish(*ins)
    bench.run(launch)
    host.next_step()
    step0 = host.step
    graph, copies = bench.capture(launch, inputs=ins, outputs=outs)
    lines = []
    for i, step in enumerate(steps[:4]):
        bench.switch(step)
        bench.y_buf.copy_(bench.t[site]["y"].float())
        graph.replay()
        torch.cuda.synchronize()
        assert host.error_words() == [0, 0, 0]
        tag = LY.launch_tag(step0 + i, 0)
        got = {n: decode(n, copies[n], tag, bench.regions[n])[0] for n in outs}
        reps = {n: bench.compare_copy(n, copies[n], step0 + i) for n in outs}
        _accept_site(bench, site, _site_in(bench, site), got, reps, lines)
    print("\n".join(lines))


# ---------------------------------------------------------------- a wait that nobody ends
STARVE_S = 2.0  # the wait deadline of the starved launch


def _down_written(host, tag):
    """What the down tasks of site "a" published with ``tag``: pairs of [the partials of
    branches 0 .. 2, tt, the combine gate]; the last two are the branch-3 tasks'."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    n = host.S * R.LOWRANK
    mixd = host.region(K.LAYER, "a.mixd")[:, 1]
    gate = host.region(K.LAYER, "a.injp")[H.GATE_SLOT * host.S * 4 :, 1]
    part = mixd[: H.KS * n].view(-1, H.KS)[:, : H.KS - 1]
    tt = mixd[H.TT_SLOT * n :][:n].view(host.S, -1)[:, : R.LOWRANK // 2]
    return [int((t == tag).sum()) for t in (part, tt, gate[: host.S * 4])]


def _down_all(S):
    """``_down_written`` of a launch that is well."""
    return [3 * S * 320, S * 160, S * 4]


def _down_fed(S, deadline_s=20.0):
    """The down tasks alone (``K.build_down``) with every pair there -> (host, launch, H)."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    host = H.MixHost(S, {"a": R.random_site(7)}, "mb", deadline_s=deadline_s)
    launch = K.build_down(S)
    h, _, _ = host.streams(31)
    host.publish_streams(h)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    assert _down_written(host, host.tag()) == _down_all(S)
    return host, launch, h


@needs_gpu
@pytest.mark.parametrize("S", [12, 16])
def test_down_tasks_alone(S):
    """The launch that the next test starves, with nothing missing."""
    _down_fed(S)


@needs_gpu
@pytest.mark.skipif(
    os.environ.get("QWEN38_TEST_TIMEOUT") != "1",
    reason="stops a launch with a GPU page fault on purpose: QWEN38_TEST_TIMEOUT=1",
)
@pytest.mark.parametrize("S,region", [(12, "h2"), (16, "h2ssq")])
def test_a_starved_down_task_stops_the_launch(S, region):
    """RISK: ends in a GPU page fault (``guard.stop_launch``), see the top of this file.

    One pair of the last row's branch 3 keeps the step before's tag: a pair of H, or a
    sum-of-squares partial. Only ``_poll_wave`` of the branch-3 down tasks waits for it (the
    up tasks, whose own waits would starve with them and stop the launch instead, are left
    out), so the launch stops only if that wait gives up at the deadline. The fault injection
    does not get there: a wait it stalls polls in another loop (``sync._spin_masked``)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mix import hn_folds

    assert hn_folds(S, 1), "the down tasks no longer wait in _poll_wave"
    out = subprocess.run(
        ["timeout", "-k", "10", "240", sys.executable, "-m", __spec__.name, "starve", str(S), region],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",  # no core file of the VRAM
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )  # fmt: skip
    print(out.stdout)
    _check_starved(S, out.returncode, out.stdout)


def _check_starved(S, code, out):
    """The verdict on ``_starve``'s exit code and output."""
    assert "READY" in out, "the child did not get to the starved launch"
    seen = re.search(r"^WAITING \[(\d+), (\d+), (\d+)\]", out, re.M)
    assert seen, "no look at the output while the launch waited"
    # the other branches' tasks have published, those that miss the pair have not
    assert [int(n) for n in seen.groups()] == [_down_all(S)[0], 0, 0]
    assert "RETURNED" not in out, "the launch ran on without the pair"
    assert code not in (0, 124, 137), f"exit {code}: it hung or left as if well"
    stopped = re.search(r"^STOPPED (.*)", out, re.M)  # where HIP survives the fault
    assert stopped is None or stopped[1] == "[2, 0, 0] [%d, 0, 0]" % _down_all(S)[0]
    # the guard stores to the null page: a fault elsewhere is a real one
    faults = re.findall(r"fault by GPU .* on address \(?(0x[0-9a-fA-F]+|nil)", out)
    assert {int(a, 16) for a in faults if a != "nil"} <= {0}, faults


def _starve(S, region):
    """The child of the test above."""
    from s1 import kernels as K

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host, launch, h = _down_fed(S, STARVE_S)
    host.next_step()
    host.publish_streams(h)
    row = (S - 1) * 4 + 3  # (the last row, branch 3): its last pair
    n = {"h2": 1280, "h2ssq": LY.NPART}[region]
    host.region(K.LAYER - 1, region)[row * n + n - 1, 1] = host.tag() - LY.LAUNCH_SLOTS
    tag, look = host.tag(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(look):  # (its memory is there before the launch, too)
        assert _down_written(host, tag) == [0, 0, 0]
    print("READY", flush=True)
    host.run(launch, sync=False)
    time.sleep(STARVE_S / 4)
    with torch.cuda.stream(look):  # beside the launch, before its deadline
        print("WAITING", _down_written(host, tag), flush=True)
    torch.cuda.synchronize()
    # HIP may let this return after a fault; no error word means that nothing stopped
    err = host.error_words()
    print("STOPPED" if any(err) else "RETURNED", err, _down_written(host, tag), flush=True)  # fmt: skip
    sys.exit(3 if any(err) else 0)


# ---------------------------------------------------------------- the chain, and its latency
@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
def test_chain(S):
    """mixer "a" -> block + combine -> mixer "m" in one launch: the second mixer reads
    the streams and partials the combine published (no host in between)."""
    from s1 import host as H
    from s1 import kernels as K
    from s1 import ref as R

    wa, wm = R.random_site(51), R.random_site(52)
    host = H.MixHost(S, {"a": wa, "m": wm}, "global", stamps=True)
    launch = K.build_chain(S)
    h, y, _ = host.streams(53)
    host.y.copy_(y.float())
    ssq = host.publish_streams(h, None, "a")
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    ra = _ref_cpu(h, wa, ssq)
    ok, lines = H.check_mix({k: v.cpu() for k, v in host.read_mix("a").items()}, ra)
    assert ok, "\n".join(lines)
    h1 = host.read(K.LAYER, "h1").view(S, R.HC_DIM)
    good, msg = R.check_bf16("h1", h1.cpu(), R.combine(h.cpu(), y.cpu(), ra.gate).pre)
    assert good, msg
    # mixer "m" against the reference on the streams the kernel itself produced
    ssq1 = host.read(K.LAYER, "h1ssq").view(S, 4, 160)
    rm = _ref_cpu(h1, wm, ssq1)
    ok, lines = H.check_mix({k: v.cpu() for k, v in host.read_mix("m").items()}, rm)
    print("\n".join(lines))
    assert ok, "\n".join(lines)


@needs_gpu
@pytest.mark.parametrize("S", WIDTHS)
def test_site_latency(S):
    """The latency of mixer "m" inside CUDA graph replays of the chain, weights cold
    (every replay another copy): us from the last store of the streams to the last
    store of mixx, with the breakdown of ``s1/bench.py``. Budget: 3 us at S = 4
    (reported; the assertion only guards against a stalled chain)."""
    from s1 import bench

    out = bench.measure(S, replays=24, copies=12, base_m=128, delay_ticks=300)
    print("LATENCY " + bench.fmt(out))
    assert 0 < out["m.x"] < 20.0, out


if __name__ == "__main__":
    from qwen38_gfx1250 import reference

    reference.setup()  # what ``conftest.py`` does for a test process
    assert sys.argv[1] == "starve"
    _starve(int(sys.argv[2]), sys.argv[3])
