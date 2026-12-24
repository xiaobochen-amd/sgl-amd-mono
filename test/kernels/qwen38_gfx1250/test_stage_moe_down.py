# SPDX-License-Identifier: Apache-2.0
"""``stage_down`` of the Qwen3.8-Flash-Next gfx1250 launch (MoE down projection + routed sum + HC combine)
alone on one MI455, against what stock SGLang computes on this GPU: S = 4 on whole tiles (its down outputs reach
``dpart`` through the stage's test tap), S = 8 on shared slots.

Reference (``s5/reference.py``): aiter's ``fused_moe`` called as SGLang's Quark MXFP4 scheme calls it on
gfx1250 (A8W4), with the tensors between its kernels captured: the stage-1 mid rows (the stage's input), the
stage-2 per-(row, expert) outputs (bit-exact target of the down projection), the gather-reduced MoE output
(bit-exact target of the routed sum), and SGLang's ``hc_combine_split`` kernel for the residual streams.

Weights: the real checkpoint's layer-0 experts when ``S5_MODEL`` (default ``/model``) holds it, else random
experts in the same layout (``s5/fixture.py``). GPU tests need an MI455; the plan tests run anywhere FlyDSL
imports for gfx1250.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("flydsl")
from sgl_amd_mono.common.arch import GFX1250  # noqa: E402

pytestmark = pytest.mark.skipif(not GFX1250, reason="gfx1250 kernels")
if GFX1250:
    from s5 import checks, fixture, reference, shim, timing  # noqa: E402

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY  # noqa: E402
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import (  # noqa: E402
        moe_down as md,
    )
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_route import (  # noqa: E402
        MoeLds,
    )

ROWS = (4, 8, 12, 16)
RANKED_ROWS = (8, 12, 16)  # shares by rank (``LY.down_ranked``): R = 2 to 4
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an MI455")


# ------------------------------------------------------------------ the task map (no GPU)
@pytest.mark.parametrize("S", (1, 2, 3, 4))
def test_whole_tiles_cover_every_row_and_channel_once(S):
    """The whole-tiles map: every (row, output tile) on one CTA, a die writes the half of the channels that the
    shared-slots map gives it, and so no 128 B line of ``h2`` (8 pairs a tile and branch) or ``h2ssq`` (a pair a
    tile) is written from both dies: such a line arrives late at the CTAs that poll it."""
    assert md.whole_tiles(S)
    cpr, least, most = md.tile_split(S)
    own, h2, ssq = {}, {}, {}
    per_xcd = [0] * 8
    for bid in range(256):
        t, lo, n = md.tiles_of(bid, S)
        assert n == 0 or least <= n <= most
        per_xcd[bid % 8] += n
        for rg in range(lo, lo + n):
            assert (t, rg) not in own
            own[(t, rg)] = bid
            die = md.die_of(bid)[0]
            assert rg // (md.NRG // 2) == die
            for b in range(md.HC):
                pair = t * (md.HC_DIM // 2) + b * (md.HIDDEN // 2) + rg * 8
                h2.setdefault(pair // 16, set()).add(die)
                ssq.setdefault(((t * md.HC + b) * md.NPART + rg) // 16, set()).add(die)
    assert len(own) == S * md.NRG
    assert all(len(d) == 1 for d in [*h2.values(), *ssq.values()])
    assert max(per_xcd) - min(per_xcd) <= max(1, md.NRG * S % 8)


def test_more_rows_take_the_shared_slots():
    assert not any(md.whole_tiles(S) for S in (5, 6, 8, 16, 32))


@pytest.mark.parametrize("S", (8, 12, 16, 32))
def test_every_down_task_has_one_wave_on_its_die(S):
    for ns in sorted({2, 11, 39, 40, md.max_slots(S) - 1, md.max_slots(S)}):
        if ns > md.max_slots(S):
            continue
        plan = md.host_plan(ns, S)  # asserts rounds a wave and slots a CTA
        assert len(plan) == md.task_slots(ns, S) * md.SR
        for (_slot, sr), (bid, _wave, _r) in plan.items():
            assert (
                md.die_of(bid)[0] == sr // md.SRD
            )  # a die computes its half of the channels
        # the combine of super-row sr's two tiles runs on the same die
        for rg in range(md.NRG):
            die = rg // md.CMB_CTAS
            assert (rg // 2) // md.SRD == die


# ---- shares by rank
def test_five_to_sixteen_rows_go_by_rank():
    assert [S for S in range(1, 33) if LY.down_ranked(S)] == list(range(5, 17))


@pytest.mark.parametrize("S", (5, 8, 12, 16))
def test_rank_shares_are_a_partition(S):
    """For every number of slots: the shares are contiguous, start at 0, end at the last task, fall with the rank, and
    fit the rounds and staged slots the stage is built for; no more of either than with even shares."""
    tasks = (md.max_slots(S) - 1 + S) * md.SRD  # with even shares: a shared slot a row
    most = -(-tasks // md.DIE_CTAS)
    even = -(-tasks // md.DIE_WAVES), -(-(most - 1) // md.SRD) + 1
    for ns in range(1, md.max_slots(S) + 1):
        n = md.task_slots(ns, S) * md.SRD
        b = [md.rank_bound(n, r) for r in range(129)]
        size = [q - p for p, q in zip(b, b[1:])]
        assert b[0] == 0 and b[-1] == n and min(size) >= 0
        assert all(p >= q - 1 for p, q in zip(size, size[1:]))  # (whole tasks)
        assert max(size) <= -(-n // 128) + LY.RANK_RAMP
        assert max(size) <= md.down_rounds(S) * md.WAVES
        got = [
            t
            for r in range(128)
            for w in range(16)
            for t in range(*md.rank_tasks(r, w, n))
        ]
        assert got == list(range(n))
    assert md.down_rounds(S) <= even[0] and md.down_nsl(S) <= even[1]


@pytest.mark.parametrize("S", RANKED_ROWS)
@pytest.mark.parametrize("start", (0, 77))
def test_every_down_task_has_one_wave_whatever_the_order(S, start):
    """The CTAs count themselves in in any order, from any count the counter was left at."""
    g = torch.Generator().manual_seed(S + start)
    for ns in (2, 11, 40, md.max_slots(S)):
        ranks = []
        for _ in range(2):
            r = [0] * 128
            for count, c in enumerate(torch.randperm(128, generator=g).tolist(), start):
                r[c] = count & 127
            ranks.append(r)
        plan = md.host_plan(ns, S, ranks)
        assert len(plan) == md.task_slots(ns, S) * md.SR
        assert all(
            md.die_of(bid)[0] == sr // md.SRD for (_, sr), (bid, *_) in plan.items()
        )


@pytest.mark.parametrize("S", range(5, 17))
def test_shared_slots_have_every_row_once(S):
    g, n = md.shared_rows(S), md.task_slots(1, S)
    rows = [[t for t in range(S) if t // g == v] for v in range(n)]  # ``_task_rank``
    assert all(rows) and sorted(sum(rows, [])) == list(range(S))


@pytest.mark.parametrize("S", (5, 8, 12, 16))
def test_the_ranks_lds_words_are_free(S):
    """Behind the last word gate/up reads (its rows, scratch and the union's bitmap), in front of the down stage's
    staging area."""
    M, L = LY.lds_map(S), MoeLds(S)
    assert L.BITS + LY.N_EXPERTS // 32 <= L.PROG
    assert L.PROG + 32 <= (M.PERS - md.down_lds_words(S)) // 16 * 16


@pytest.mark.parametrize("S", (4, 8, 12, 16, 32))
def test_no_store_instruction_reaches_256_bytes(S):
    split, nbytes = md.store_parts(S)
    # routed columns x lane halves an instruction
    lanes = min(S, 16) * (1 if split else 2)
    assert lanes * nbytes < 256


@pytest.mark.parametrize("S", (4, 8, 12, 16, 32))
def test_a_tasks_records_are_close_together(S):
    """``dpart`` is a bijection of (tile, row, rank) onto the region's cache lines; a routed row's two tiles
    are one 128 B record and the shared expert's rows (rank 10 of every row) are adjacent records."""
    lines = {
        md.dp_pair(S, rg, t, rk)
        for rg in range(md.NRG)
        for t in range(S)
        for rk in range(md.NPAIR)
    }
    assert len(lines) == md.NRG * S * md.NPAIR and all(
        p % md.DP_TILE == 0 for p in lines
    )
    assert max(lines) + md.DP_TILE == S * md.NPAIR * md.DP_PAIRS
    for sr in (0, 39, 79):
        for t in range(S):
            assert (
                md.dp_pair(S, 2 * sr + 1, t, 3)
                == md.dp_pair(S, 2 * sr, t, 3) + md.DP_TILE
            )
        shared = [md.dp_pair(S, 2 * sr, t, md.NPAIR - 1) for t in range(S)]
        assert shared == list(
            range(shared[0], shared[0] + 2 * md.DP_TILE * S, 2 * md.DP_TILE)
        )


def test_dies_are_the_xcd_groups():
    dies = [[], []]
    for bid in range(256):
        d, c = md.die_of(bid)
        assert d == (1 if bid % 8 in (1, 2, 3, 4) else 0)
        dies[d].append(c)
    assert sorted(dies[0]) == sorted(dies[1]) == list(range(128))


# ------------------------------------------------------------------ the launch (GPU)
@pytest.fixture(scope="module")
def weights():
    real = os.path.exists(os.path.join(fixture.MODEL, "model.safetensors.index.json"))
    return fixture.real_moe(0) if real else fixture.random_moe(0)


@pytest.fixture(scope="module")
def cases(weights):
    """{S: (reference case, harness)}: SGLang's path run once per row count."""
    dev = torch.device("cuda:0")
    out = {}
    for S in ROWS:
        g = torch.Generator().manual_seed(100 + S)
        x = (torch.randn(S, reference.HIDDEN, generator=g) * 1.5).to(torch.bfloat16)
        ids, w = reference.route_host(weights, x)
        ref = reference.moe_reference(weights, x, ids, w, dev)
        ref["h1"] = (torch.randn(S, md.HC_DIM, generator=g) * 2.0).to(torch.bfloat16)
        ref["logits"] = (
            (torch.randn(S, md.HC, generator=g) * 3.0).to(torch.bfloat16).float()
        )
        h2 = reference.combine_reference(ref["y"], ref["h1"], ref["logits"], dev)
        assert isinstance(h2, torch.Tensor), (
            f"SGLang's hc_combine_split did not run: {h2}"
        )
        ref["h2"] = h2
        hz = shim.Harness(S)
        hz.set_weights(weights)
        out[S] = (ref, hz)
    return out


def _run(hz, ref, injp, h1=None):
    hz.next_step()  # a (step, launch) runs once: every case gets its own tag
    hz.clear_outputs()
    hz.write_inputs(
        ref["ids"],
        ref["w"],
        ref["mid_codes"],
        ref["mid_scales"],
        ref["h1"] if h1 is None else h1,
        injp,
    )
    hz.run()
    assert hz.errors() == [0, 0, 0], "a wait of the launch passed its deadline"
    return hz.read()


def _injp(ref, seed=None):
    """The ``m.injp`` image: the gate of the logits SGLang's kernel was given, or random gates in (0, 2)."""
    if seed is None:
        return checks.injp_image(reference.gate_host(ref["logits"]))
    g = torch.Generator().manual_seed(seed)
    return checks.injp_image(
        2.0 * torch.rand(ref["x"].shape[0], md.HC, generator=g), seed
    )


@gpu
@pytest.mark.parametrize("S", ROWS)
def test_down_outputs_are_bit_identical_to_aiters_stage2(cases, S):
    ref, hz = cases[S]
    out = _run(hz, ref, _injp(ref))
    assert out["down_tags_ok"], "a (row, rank) down row was not published"
    bad = int((checks.bits(out["down"]) != checks.bits(ref["down"])).sum())
    assert bad == 0, (
        f"{bad} of {ref['down'].numel()} down outputs differ from aiter's stage-2 kernel"
    )


@gpu
@pytest.mark.parametrize("S", ROWS)
def test_routed_sum_is_bit_identical_to_sglangs_moe_output(cases, S):
    """h1 = 0 and a gate of exactly 1: every branch of h2 is y."""
    ref, hz = cases[S]
    unit = checks.injp_image(torch.ones(S, md.HC))
    out = _run(hz, ref, unit, torch.zeros_like(ref["h1"]))
    bad, n = checks.y_probe(out, ref)
    assert bad == 0, (
        f"{bad} of {n} elements differ from aiter's moe_gather_reduce output"
    )


@gpu
@pytest.mark.parametrize("S", ROWS)
def test_combined_streams_match_sglangs_hc_combine(cases, S):
    """Against SGLang's ``hc_combine_split`` kernel on the same y, h1 and gate logits. The stage takes the
    gate from the mixer; here it is the host's fp32 ``2 / (1 + exp(-logit / 4))``, whose exp may differ from
    the kernel's libm in the last bit, which moves an output by at most one bf16 step where the fp32 sum sits
    at a rounding boundary: at most 1 bf16 ulp on fewer than 1e-3 of the elements. Against the host model of
    ``hc_combine.cuh`` with the same gate bits the streams are bit-identical."""
    ref, hz = cases[S]
    injp = _injp(ref)
    out = _run(hz, ref, injp)
    res = checks.compare(out, ref, injp)
    assert res["tags_ok"]
    assert (
        res["h2_vs_sglang_max_ulp"] <= 1
        and res["h2_vs_sglang_mismatch"] <= 1e-3 * res["h2_total"]
    ), res
    assert res["h2_vs_host_mismatch"] == 0, res
    # the partials are the sums of squares of the published streams
    assert res["ssq_bit_equal"], res
    assert res["global_equal"], "h_out / its partials differ from h2 / h2ssq"


@gpu
@pytest.mark.parametrize("S", ROWS)
def test_combine_takes_the_mixers_gate(cases, S):
    """Random gates in slot 9 of ``m.injp``; the inject-partial slots are not published at all."""
    ref, hz = cases[S]
    injp = _injp(ref, seed=7)
    res = checks.compare(_run(hz, ref, injp), ref, injp)
    assert res["tags_ok"] and res["h2_vs_host_mismatch"] == 0, res
    assert res["ssq_bit_equal"] and res["global_equal"], res


@gpu
@pytest.mark.parametrize("S", ROWS)
def test_mid_arriving_inside_the_launch(weights, cases, S):
    """The stage behind its producer: ``mid`` is published from inside the launch, 4 us after the stage has
    issued its weights, so the stage's waits really wait (the other tests' inputs are in the mailbox before
    the launch starts)."""
    ref, _ = cases[S]
    hz = shim.Harness(S, sync_start=True, feed_us=4.0)
    hz.set_weights(weights)
    injp = _injp(ref)
    res = checks.compare(_run(hz, ref, injp), ref, injp)
    assert res["tags_ok"] and res["down_mismatch"] == 0, res
    assert (
        res["h2_vs_sglang_max_ulp"] <= 1
        and res["h2_vs_sglang_mismatch"] <= 1e-3 * res["h2_total"]
    ), res
    assert res["ssq_bit_equal"] and res["global_equal"], res


@gpu
@pytest.mark.parametrize("S", ROWS)
def test_graph_replay_repeats_the_eager_launch(cases, S):
    ref, hz = cases[S]
    res = timing.measure(hz, ref, _injp(ref), iters=5)
    assert res["errors"] == [0, 0, 0]
    assert res["replay_identical_to_eager"], (
        "a CUDA graph replay's outputs differ from the eager launch's"
    )
    print(f"\nS={S} timeline (us, [min, median, max] over replays): {res}")


@gpu
@pytest.mark.parametrize("S", RANKED_ROWS)
def test_ranks_start_anywhere(cases, S):
    """Every CTA counts itself in once a launch, and the outputs do not depend on where the counters start (a launch that
    was stopped leaves them anywhere; near 2^31 they wrap)."""
    ref, hz = cases[S]
    at = hz.h.regions[f"L0.{LY.CLAIMS}"] // 4
    words = [at + d * LY.CLAIM_STRIDE // 4 for d in range(LY.DIES)]
    want = None
    for start in (0, 1, 77, 127, 2**31 - 50):
        for w in words:
            hz.h.scratch[w] = start
        out = _run(hz, ref, _injp(ref))
        for w in words:
            assert (int(hz.h.scratch[w]) - start) % 2**32 == 128
        assert out["down_tags_ok"]
        got = [checks.bits(out[k]) for k in ("down", "h2")]
        want = want or [checks.bits(ref["down"]), got[1]]
        assert all(torch.equal(a, b) for a, b in zip(got, want)), start
