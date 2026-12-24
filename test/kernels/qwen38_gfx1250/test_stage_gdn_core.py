# SPDX-License-Identifier: Apache-2.0
"""The GDN core stage (``gfx1250/stages/gdn_core.py``) on one MI455 against stock SGLang.

Acceptance (B2's oracle, ``test_oracle_*``): on verify steps SGLang itself ran (fixtures ``r1``,
S = 4, and ``r2``, S = 8: SGLang's weights, pools, batch), the stage is launched alone on SGLang's
``ip`` and its ``og`` / ``og_amax`` and its state writes (``intermediate_ssm``, the conv windows)
are **bit-identical** to SGLang's forward, eager and in graph replays on changing steps; nothing
else in the pools moves.

Cross-check and coverage beyond the fixtures (the package's own reference):

* the torch reference (``s3/ref.py``) is SGLang's verify, bit for bit: ``causal_conv1d_update``,
  ``fused_sigmoid_gating_delta_rule_update`` with per-token snapshots and the gated RMS norm are
  run on random pools and every output and state write is compared;
* the stage launch equals the reference **bitwise** (og, og_amax, the four bf16 state
  snapshots of every request, the conv windows), eager and under CUDA-graph replay, with inputs
  published before the launch and arriving during it (re-polls), in both layouts of the stage
  (one unit a CTA, two units a CTA), up to S = 32, with edge inputs
  (zero and -0.0 states, the softplus threshold) and a padded request;
* it writes only its own scratch rows and never a committed state;
* its latency inside a graph replay against the 6 us budget (printed with the breakdown), back to
  back and after other traffic has evicted the caches;
* the code object: VGPRs, spills, barriers.

Run (one GPU through gpulock; ``run.sh`` mounts the fixtures):

    PKG=s3 test/kernels/qwen38_gfx1250/run.sh gpu "core stage" -- \\
        python3 -m pytest -q -s -p no:cacheprovider test/kernels/qwen38_gfx1250/test_stage_gdn_core.py
"""

import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3"))

BUDGET_US = 6.0
OUTPUTS = ("win", "snap", "og", "og_amax")


@pytest.fixture(scope="module")
def dev():
    return torch.device("cuda:0")


def _mods():
    import core_harness as ch
    import prove_ref as pr

    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import gdn_core

    return ch, pr, gdn_core


def _check(case, c, what, step=None):
    """The stage's outputs and state writes equal the reference's bits; nothing else was written."""
    _, pr, _ = _mods()
    out = case.outputs(step)
    ref = pr.run_ref(c)
    if "og_scale" in out:
        # handed over as FP8 codes: SGLang's quantization of the reference
        from qwen38_gfx1250.reference import fp8_codes_ref

        ref["og"], ref["og_scale"] = fp8_codes_ref(ref["og"])
        ref["og_amax"] = ref["og_amax"].view(-1, 48, 4).amax(-1)
    assert case.host.error_words() == [0, 0, 0], (what, case.host.error_words())
    assert out["tags"], f"{what}: an output pair without the launch's tag"
    for name in OUTPUTS + (("og_scale",) if "og_scale" in out else ()):
        bad, tot, mx = pr.diff(name, out[name], ref[name])
        assert bad == 0, (
            f"{what}: {name} differs in {bad} of {tot} elements (max {mx:.3g})"
        )
    assert case.untouched(), (
        f"{what}: a committed state or a scratch row past the batch changed"
    )
    return out


# ---------------------------------------------------------------- B2's oracle: SGLang's steps
ORACLE_IN = ("ip",)  # what the stage polls: SGLang's packed in_proj output
ORACLE_OUT = ("og", "og_amax")  # what it publishes
FIXTURES = pytest.mark.parametrize(
    "name", ["r1", "r2", "r3", "r4"], ids=["S4", "S8", "S12", "S16"]
)


def _bench(fx, index, layer, stamps=False):
    from qwen38_gfx1250.mailbox_host import StageBench

    return StageBench(fx.step("verify", index), layer, stamps=stamps)


def _core_body(c):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import gdn_core

    gdn_core.stage_core(c, 0)  # the bench's launch has one layer: layer 0


def _oracle_launch(bench, stamps=False):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    return build_stage_kernel(
        bench.key, _core_body, name="gdn_core", prologue=True, stamps=stamps
    )


def _oracle_check(bench, reports):
    """og and og_amax are SGLang's bits; the core's verify scratch (the four snapshots of every
    request, the conv windows) holds SGLang's bits; no other pool moved. ``bench.writes`` is what
    the layer's stages write together (on layer 1 also the PLE's scratch): the core's share is
    ``issm`` and ``iconv``, and the rest of the layer's pools must be as before the forward."""
    for rep in reports:
        assert rep.exact, str(rep)
    mine = [bench.P + leaf for leaf in ("issm", "iconv")]
    assert set(mine) <= set(bench.writes), (mine, bench.writes)
    bad = bench.compare_pools(mine)
    assert not bad, [str(r) for r in bad]
    others = [n for n in bench.pools if n not in mine]
    assert not bench.untouched(others), bench.untouched(others)


@FIXTURES
@pytest.mark.parametrize("layer", [0, 1, 2])
def test_oracle_eager(fixture_of, name, layer):
    """Every GDN layer of the recorded model (layer 1 carries the PLE as well), three recorded
    verify steps each."""
    fx = fixture_of(name)
    for index in range(3 if layer == 0 else 1):
        bench = _bench(fx, index, layer)
        launch = _oracle_launch(bench)
        bench.publish(*ORACLE_IN)
        bench.run(launch)  # asserts the guard's error words
        _oracle_check(bench, [bench.compare(out) for out in ORACLE_OUT])


@FIXTURES
def test_oracle_graph_replay(fixture_of, name):
    """One captured graph replayed on four recorded steps: new inputs, pools and request slots at
    the same addresses."""
    fx = fixture_of(name)
    steps = fx.steps("verify")
    bench = _bench(fx, 0, 0)
    launch = _oracle_launch(bench)
    bench.publish(*ORACLE_IN)
    bench.run(launch)  # eager once: nothing may compile inside a capture
    bench.host.next_step()  # a (step, launch) is launched once
    step0 = bench.host.step
    graph, copies = bench.capture(launch, inputs=ORACLE_IN, outputs=ORACLE_OUT)
    for i, step in enumerate(steps[:4]):
        bench.switch(step)
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        _oracle_check(
            bench,
            [bench.compare_copy(out, copies[out], step0 + i) for out in ORACLE_OUT],
        )


@FIXTURES
def test_oracle_time_in_replay(fixture_of, name, record_property):
    """B2's stage time: first CTA's entry -> last CTA done, the inputs published before the
    launch (so the state loads, which a real launch overlaps with the input projection, are
    inside it), and where it goes. The critical path proper is ``test_core_latency``."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import harness

    ch, _, gc = _mods()
    fx = fixture_of(name)
    bench = _bench(fx, 0, 0, stamps=True)
    launch = _oracle_launch(bench, stamps=True)
    bench.publish(*ORACLE_IN)
    bench.run(launch)
    bench.host.next_step()
    graph, _ = bench.capture(launch, inputs=ORACLE_IN)
    stage = bench.stage_us(graph)
    record_property("stage_us", stage)
    assert bench.host.error_words() == [0, 0, 0]
    n = gc.core_ctas(bench.key.nreq)
    tl = bench.host.timeline[:n].cpu().double()  # of the last replay
    t0 = bench.host.timeline[:, harness.TL_ENTER].min().item()
    marks = [
        (nm, p) for nm, p in ch.MARKS if nm not in ("polled", "conv", "kq", "gate")
    ]
    print(
        f"\n{name}: S = {bench.host.S}, {n} CTAs: stage {stage:.2f} us in a graph replay "
        f"(entry -> done, inputs present at entry); slowest CTA's marks, us after the first "
        f"entry: "
        + " ".join(f"{nm}={(tl[:, p].max() - t0) / ch.HZ * 1e6:.2f}" for nm, p in marks)
    )


# ---------------------------------------------------------------- the reference is SGLang
@pytest.mark.parametrize("R", [1, 2, 3, 4, 6])
def test_reference_is_sglang_bitwise(dev, R):
    """R = 3 and 6: SGLang's gated norm runs 2 and 4 rows a program there (another sum tree)."""
    _, pr, _ = _mods()
    for seed in range(2 if R <= 2 else 1):
        c = pr.make_case(R, 1000 * R + seed, dev, edge=seed == 1)
        sg, rf = pr.sglang_verify(c), pr.run_ref(c)
        for name in ("y", "win", "o", "snap", "og"):
            bad, tot, mx = pr.diff(name, rf[name], sg[name])
            assert bad == 0, (
                f"R={R} seed={seed}: {name} differs in {bad} of {tot} (max {mx:.3g})"
            )
        # SGLang's conv kernel leaves the last three draft inputs in the committed conv slot (the
        # commit restores the accepted window); the monokernel leaves the slot alone
        assert sg["conv_touched"]


# ---------------------------------------------------------------- the stage, eager
@pytest.mark.parametrize(
    "R,dedup",
    [
        (1, True),
        (2, True),
        (1, False),
        (3, True),
        (4, True),
        (5, True),
        (6, True),
        (8, True),
    ],
)
@pytest.mark.parametrize("og_codes", [True, False], ids=["codes", "bf16"])
def test_core_eager(dev, R, dedup, og_codes):
    """S = 4 and 8, the dense conv-window layout, S = 12 and 16 (SGLang's other norm tree), 20 (240
    CTAs), 24 and 32 (two units a CTA); ``og`` as FP8 codes (S = 8, 12, 16) and as bf16."""
    ch, pr, _ = _mods()
    key = ch.make_key(R, dedup=dedup, og_codes=og_codes)
    if og_codes != ch.LY.og_codes(key):
        pytest.skip("og is bf16 at this width: the other case")
    launch = ch.core_launch(key)
    for seed in range(2 if R <= 2 else 1):
        c = pr.make_case(R, 1000 * R + seed, dev, edge=seed == 1)
        case = ch.CoreCase(key, c)
        case.publish()
        case.host.run(launch)
        _check(case, c, f"eager R={R} dedup={dedup} seed={seed}")


@pytest.mark.parametrize("map_i64", [True, False])
def test_core_pad_request(dev, map_i64):
    """A padded request (SGLang: request pool index 0, whose map entry names some slot) is computed
    like any other and lands in its own scratch row: nothing outside the batch's rows is written."""
    ch, pr, _ = _mods()
    R = 2
    key = ch.make_key(R, map_i64=map_i64)
    launch = ch.core_launch(key)
    c = pr.make_case(R, 77, dev)
    case = ch.CoreCase(key, c)
    case.req[1] = 0  # the pad row's request pool index
    case.mamba_map[0] = int(c["cache_indices"][1])
    case.publish()
    case.host.run(launch)
    _check(case, c, f"pad request map_i64={map_i64}")


@pytest.mark.parametrize("R", [1, 2, 3, 4])
def test_core_inputs_arrive_during_the_launch(dev, R):
    """The ip pairs are stored by other CTAs while the core waits (its polls re-poll)."""
    ch, pr, _ = _mods()
    key = ch.make_key(R)
    launch = ch.core_launch(key, producer=True)
    for delay in (0, 40):
        c = pr.make_case(R, 3000 * R + delay, dev)
        case = ch.CoreCase(key, c)
        case.stage_inputs(delay=delay)
        case.host.run(launch)
        _check(case, c, f"delayed inputs R={R} delay={delay}")


# ---------------------------------------------------------------- CUDA-graph replay
@pytest.mark.parametrize("R", [1, 2, 3, 4])
def test_core_graph_replay(dev, R):
    ch, pr, _ = _mods()
    key = ch.make_key(R)
    launch = ch.core_launch(key, producer=True)
    c0 = pr.make_case(R, 1000 * R, dev)
    case = ch.CoreCase(key, c0)
    case.stage_inputs()
    case.host.run(launch)
    eager = _check(case, c0, f"graph R={R}: eager")
    case.host.next_step()
    g = case.host.capture(launch)
    for i in range(3):
        c = c0 if i == 0 else dict(c0, ip=pr.make_case(R, 2000 * R + i, dev)["ip"])
        case.reset_outputs()
        case.set_inputs(c, delayed=True)
        step = case.host.step
        g.replay()
        torch.cuda.synchronize()
        out = _check(case, c, f"graph R={R}: replay {i}", step=step)
        if i == 0:
            for name in OUTPUTS:
                assert pr.diff(name, out[name], eager[name])[0] == 0, (
                    f"replay != eager: {name}"
                )


# ---------------------------------------------------------------- latency
def _replays(case, g, n, cold, big):
    """{mark: median over n replays of the slowest CTA's time} in us after the last ip store.
    ``cold``: 256 MB of other traffic before each replay (a step touches a layer's state, scratch
    and code once: nothing the stage uses is in a cache)."""
    rows = []
    for _ in range(n):
        if cold:
            big[0].copy_(big[1])
            big[1].add_(1)
            torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        tl = case.timeline_us(True)
        rows.append(torch.stack([v.max() for v in tl.values()]))
    rows = torch.stack(rows[n // 5 :])
    return dict(zip(tl, rows.median(dim=0).values.tolist())), rows[
        :, list(tl).index("out")
    ]


@pytest.mark.parametrize("R", [1, 2, 3, 4])
def test_core_latency(dev, R):
    """Stage latency inside a graph replay, from the in-kernel clock (99.85 MHz). The inputs are
    stored by producer CTAs during the launch and the outputs polled by consumer CTAs. Critical
    path: the last input store -> the stage's last output store (``out``); ``seen``: every output
    pair was seen by a consumer's poll. The budget is for R = 1."""
    ch, pr, gc = _mods()
    key = ch.make_key(R)
    launch = ch.core_launch(key, stamps=True, producer=True)
    c = pr.make_case(R, 1000 * R, dev)
    case = ch.CoreCase(key, c, stamps=True)
    case.stage_inputs()
    case.host.run(launch)
    _check(case, c, f"latency R={R}: eager")
    case.host.next_step()
    g = case.host.capture(launch)
    big = [torch.zeros(256 << 20, dtype=torch.uint8, device=dev) for _ in range(2)]
    res = {}
    for cold in (False, True):
        med, out = _replays(case, g, 40 if cold else 60, cold, big)
        res[cold] = med
        print(
            f"\nGDN core R={R} (S={4 * R}), {gc.core_ctas(R)} CTAs, graph replay, "
            f"{'cold caches' if cold else 'back to back'}: last ip store -> last output store "
            f"{med['out']:.2f} us (p10 {out.quantile(0.1):.2f}, p90 {out.quantile(0.9):.2f}), "
            f"-> outputs seen {med['seen']:.2f} us; budget {BUDGET_US} us"
        )
        print(
            "  slowest CTA's marks, us after the last ip store: "
            + " ".join(f"{nm}={v:.2f}" for nm, v in med.items())
        )
    step = case.host.step
    g.replay()
    torch.cuda.synchronize()
    _check(case, c, f"latency R={R}: last replay", step=step)
    if R == 1:
        assert res[True]["out"] <= BUDGET_US, (
            f"cold: {res[True]['out']:.2f} us, budget {BUDGET_US} us"
        )


# ---------------------------------------------------------------- the code object
@pytest.mark.parametrize("R", [1, 2, 3, 4, 8])
def test_core_code_object(R, tmp_path):
    """At most 256 VGPRs, nothing spilled, only LDS barriers (no ``s_wait_loadcnt`` /
    ``s_wait_storecnt`` in front of a barrier: ``gpu.barrier()`` would drain the loads and the
    snapshot stores in flight)."""
    import asm_stats

    ch, _, gc = _mods()
    cf = asm_stats.compile_only(ch.core_launch(ch.make_key(R)))
    st = asm_stats.kernel_stats(cf, f"core_r{R}", str(tmp_path))[0]
    print(
        f"\nGDN core R={R} ({gc.units_per_cta(R)} units a CTA): "
        f"{st['code_bytes']} B, {st['instructions']} instructions, {st['vgpr_count']} VGPRs, "
        f"{st['sgpr_count']} SGPRs, spills {st['vgpr_spill']}/{st['sgpr_spill']}, LDS {st['lds_bytes']} B"
    )
    assert (
        st["vgpr_count"] <= 256 and st["vgpr_spill"] == 0 and st["sgpr_spill"] == 0
    ), st
    assert "scratch" not in st["ops"], st["ops"]
    near = asm_stats.barrier_neighbours(st["asm"])
    assert near, "no barrier"
    for ops in near:
        assert not any(
            o.startswith(("s_wait_loadcnt", "s_wait_storecnt")) for o in ops
        ), ops
