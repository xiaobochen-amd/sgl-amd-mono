# SPDX-License-Identifier: Apache-2.0
"""The launches as the runner builds them (``kernel.build_qwen38_flash_next_kernel``),
one recorded layer at a time: a verify layer (behind the PLE for layer 1), a draft
extend, a draft decode; every mailbox region, the state and the outputs against
SGLang's recorded forward, and a CUDA graph replay against the eager launch.

What a launch must match. The stages' own tests hold each stage to SGLang on SGLang's
inputs; here a stage gets the launch's own values, and the mixer (whose fp32 sums add
in another order than SGLang's) moves some of them by one bf16 step. So:

* every pair a region holds was written with the launch's tag, and no other pool moved;
* every stage, from the launch's own values of its inputs, gives what SGLang's ops give on
  them, within ``CHAIN_TOL`` of the row's largest value (``_check_stages``);
* a row is within ``ROW_TOL`` (the layer's output: ``OUT_TOL``) of SGLang's recording: of the
  largest value of the row there;
* the selection is the exact top-512 of the launch's own scores, and a block it
  selects differently from SGLang sits at SGLang's cutoff, no farther from it than the
  two forwards' scores of that row differ (``_near_cutoff``); such a row attends other
  tokens: its later regions are held to ``FLIP_TOL``;
* a QSA layer's attention block, from the launch's own mixer output, is SGLang's: the
  projections and the RoPE'd query bit for bit with the same selection, the attention's
  output within ``CHAIN_TOL`` (``_check_chain``). So what separates a row from SGLang's
  recording is the mixer's rounding: one step in the row's largest element rescales all of
  the row's FP8 codes, and a block at the cutoff can change;
* the K / V rows and index keys a QSA layer stores are SGLang's bytes for the launch's own
  mixer output;
* a graph replay is bit-identical to the eager launch on the same inputs.

The serving builds hand ``og`` and ``a.mixx`` over as FP8 codes (``SERVED``; launches of
5 .. 16 rows).
The comparisons with SGLang above run on the builds that hand bf16 over, whose values they
can read; ``test_code_hand_offs_keep_every_bit`` holds the serving builds to those, and the
replay tests run the serving builds.

The QSA layer and the draft run with a bf16 and with an FP8 K / V cache (``kv8``: the
recorded steps on SGLang's cast of the pools, ``fixtures.Fixture``).
"""

import pytest
import torch
from qwen38_gfx1250 import reference as REF
from qwen38_gfx1250.conftest import load_fixture, needs_gpu
from qwen38_gfx1250.mailbox_host import RESERVED_ROWS, StageBench

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.runner import CODES

# ROW_TOL: a region inside the layer; OUT_TOL: the streams after the experts and the final
# mixer's output, where an expert near the router's cutoff can change. OUT_TOL is SGLang's own
# spread: its forward with the mixer outputs moved by one bf16 step, in the share of elements
# where the launch's mixer differs from SGLang's, moves an output row by up to 4.8e-2 (99 %:
# 4.3e-2; r1 / r2 drafts, 737 rows; the launches: at most 3.3e-2). FLIP_TOL: a row that
# selects another block near the cutoff (at most 6.9e-2 seen).
ROW_TOL, OUT_TOL, FLIP_TOL = 0.03, 0.05, 0.1
# two bf16 steps at the row's largest value: the launch and SGLang sum the attention in
# another order and round once each (``test_stage_qsa_attn.py`` holds the stage to its bound
# against the exact softmax); at most 8.2e-3 seen
CHAIN_TOL = 2 * 2.0**-7
# regions whose inner format belongs to one stage (reference.layer_regions), and
# og_amax of a QSA layer (32 producers a row, the oracle's region has 24)
PRIVATE = ("a.mixd", "a.injp", "m.mixd", "m.injp", "ple_ssq")
AFTER_SELECT = ("og", "h1", "h1ssq", "m.mixx", "logit", "h2", "h2ssq")
CHAINED = (
    "qp",
    "q",
)  # exact from the launch's own a.mixx: not compared to the recording

# half a step of E4M3 of each of two rounded values: relative, and of its subnormals
FP8_HALF, FP8_TINY = 2.0**-4, 2.0**-9

CASES = [("verify", i) for i in range(4)] + [("draft_extend", 0), ("draft_decode", 0)]
IDS = ["gdn", "ple_gdn", "gdn2", "qsa", "extend", "decode"]
# (kind, layer, FP8 K / V cache): only a QSA layer reads or writes one
KV_CASES = [(*c, False) for c in CASES] + [(*c, True) for c in CASES[3:]]
KV_IDS = IDS + [i + "_kv8" for i in IDS[3:]]


# the build options of the launches that serving runs
SERVED = CODES


def _build(bench):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.kernel import (
        build_qwen38_flash_next_kernel,
    )

    return build_qwen38_flash_next_kernel(bench.key)


def _row_err(got, want, mask=None, fp8=False):
    """max |got - want| of each row, as a fraction of the row's largest |want|. ``fp8``:
    beyond what rounding both sides to E4M3 can add."""
    n = want.shape[0]
    g, w = got.double().reshape(n, -1), want.double().reshape(n, -1)
    if mask is not None:
        m = mask.reshape(n, -1)
        g, w = torch.where(m, g, 0.0), torch.where(m, w, 0.0)
    d = (g - w).abs()
    if fp8:
        d = (d - FP8_HALF * (g.abs() + w.abs()) - FP8_TINY).clamp_min(0.0)
    return (d / w.abs().amax(1, keepdim=True).clamp_min(1e-30)).amax(1)


def _flipped_rows(bench) -> set:
    """The rows that select other blocks than SGLang, each such block at the cutoff."""
    if "sel" not in bench.regions:
        return set()
    e, ilog = bench.regions["sel"], bench.regions["ilog"]
    got, written = bench.read("sel")
    assert bool(written.all()), "sel: pairs not written"
    scores, _ = bench.read("ilog")
    flipped = set()
    for t in range(got.shape[0]):
        g, w = (sorted(x for x in s[t].tolist() if x >= 0) for s in (got, e.value))
        seen = ilog.mask[t]
        if not bool(seen.any()):  # at most 512 blocks: all of them
            assert g == w, f"row {t}"
            continue
        own, ref = scores[t][seen].double(), ilog.value[t][seen].double()
        # (SGLang's rule: larger score first, then the smaller block)
        order = torch.sort(-own, stable=True).indices[:512]
        assert g == sorted(order.tolist()), f"row {t}: not the top-512 of its scores"
        diff = sorted(set(g) ^ set(w))
        if diff:
            flipped.add(t)
            cut, err = ref[w].min(), (own - ref).abs().max()
            far = (ref[diff] - cut).abs().max()
            assert far <= 2 * err, f"row {t}: a block {far} from the cutoff, scores differ by {err}"  # fmt: skip
    return flipped


def _check_chain(bench):
    """The attention block of a QSA layer against SGLang's own on the launch's mixer output."""
    n = bench.host.S
    x = bench.read("a.mixx")[0].reshape(n, -1).clone()
    prefix = f"model.layers.{bench.layer}."
    pools = bench.step.pools()
    t = REF.qsa_attention_block(bench.W, prefix, x, pools, bench.P, bench.batch)
    qp = [t["qkv"]] + ([t["qk_idx"]] if "qk_idx" in t else [])
    want = {"qp": torch.cat([v.reshape(n, -1) for v in qp], 1), "q": t["q"]}
    for name, v in want.items():
        got = bench.read(name)[0].reshape(n, -1)[:, : v[0].numel()]
        assert torch.equal(got, v.reshape(n, -1)), (
            f"{name}: not SGLang's from the same x"
        )
    if "sel" in bench.regions:
        got = [set(r) - {-1} for r in bench.read("sel")[0].tolist()]
        assert got == [set(r) - {-1} for r in t["blocks"].tolist()], "selection"
    err = _row_err(bench.read("og")[0], t["og"])
    assert float(err.max()) <= CHAIN_TOL, ("og", err.tolist())
    # the stored rows, byte for byte (compressed slot 0: SGLang's dump)
    for name in ("k", "v") + (("ring", "comp") if "sel" in bench.regions else ()):
        got, want = (
            p[bench.P + name].contiguous().view(torch.uint8)[name == "comp" :]
            for p in (bench.pools, pools)
        )
        assert torch.equal(got, want), f"{name}: not SGLang's bytes from the same x"


def _bf16_region(bench, name):
    """A bf16 region of the launch's streams that the oracle's layer regions leave out."""
    words = bench.host.region(0, name)[:, 0].contiguous()
    return words.view(torch.bfloat16).view(bench.host.S, -1).clone()


def _check_stages(bench):
    """Every stage around the attention block (``_check_chain``, the GDN core's bits) against
    SGLang's own ops on the LAUNCH's values of the stage's inputs: the fusion or PLE streams the
    layer starts from, both mixers, both combines behind their projection and the experts, and
    the final mixer. What the stages before one did to its input does not count here."""
    n, W, pre = bench.host.S, bench.W, f"model.layers.{bench.layer}."

    def own(name):
        return bench.read(name)[0].reshape(n, -1).clone()

    def same(name, got, want):
        err = _row_err(got, want)
        assert float(err.max()) <= CHAIN_TOL, ("stage", name, err.tolist())

    if bench.draft:
        h = _bf16_region(bench, "mtp_h")
        same(
            "mtp_h", h, bench.step.trace["fusion"]["h"]
        )  # (its inputs are the recording's)
    else:
        h = (
            _bf16_region(bench, "ple_h")
            if bench.layer == 1
            else bench.host.h_in.clone()
        )
    a = REF.hc_site_mix(W, pre + "attn_hyper_connection.", h)
    same("a.mixx", own("a.mixx"), a["x"])
    proj = pre + ("o_proj" if bench.kind == "qsa" else "linear_attn.out_proj")
    y = REF.fp8_linear(own("og"), W[proj + ".weight"], W[proj + ".weight_scale"])
    inj = "_hyper_connection.block_inject_weight.weight"
    h1 = own("h1")
    same("h1", h1, REF.hc_combine(y, h, a["hn"], W[pre + "attn" + inj]))
    m = REF.hc_site_mix(W, pre + "mlp_hyper_connection.", h1)
    x = own("m.mixx")
    same("m.mixx", x, m["x"])
    y = REF.moe_block(W, pre + "mlp.", x)["y"]
    h2 = own("h2")
    same("h2", h2, REF.hc_combine(y, h1, m["hn"], W[pre + "mlp" + inj]))
    if bench.key.final_mix:
        f = REF.final_mix(W, "model.hyper_connection_mixer.", h2)
        same("x", bench.x_buf, f["x"])


def _check(bench):
    flipped = _flipped_rows(bench)
    if bench.kind == "qsa":
        _check_chain(bench)
    _check_stages(bench)
    n = bench.host.S
    worst = {}
    for name, e in bench.regions.items():
        if name in PRIVATE or name == "sel" or name in CHAINED:
            continue
        if name == "og_amax" and bench.kind == "qsa":
            continue
        got, written = bench.read(name)
        mask = e.mask if e.mask is not None else torch.ones_like(written)
        assert bool((written | ~mask).all()), f"{name}: pairs not written"
        err = _row_err(got, e.value, mask, fp8=name == "kvnew" and bench.key.kv_fp8)
        worst[name] = float(err.max())
        for t, v in enumerate(err.tolist()):
            late = name in AFTER_SELECT and len(err) == n and t in flipped
            tol = FLIP_TOL if late else OUT_TOL if name == "h2" else ROW_TOL
            assert v <= tol, (name, t, v, flipped)
    if bench.kind == "gdn" and bench.compare("a.mixx", mode="bitwise", tol=0.0).ok:
        # the FP8 GEMM and the GDN core reproduce SGLang's bits on SGLang's bits
        for name in ("ip", "og"):
            r = bench.compare(name, mode="bitwise", tol=0.0)
            assert r.ok, str(r)
    # the state: what the layer writes, and nothing else (ngram_ictx: launch 0's)
    before = bench.step.pools()
    for name in bench.writes:
        if name == "ngram_ictx":
            continue
        got, want = bench.pools[name], bench.post[name]
        reserved = RESERVED_ROWS.get(name.rsplit(".", 1)[-1])
        if reserved:  # SGLang parks its unused writes there; a launch writes none
            assert torch.equal(got[list(reserved)], before[name][list(reserved)]), name
            keep = torch.ones(want.shape[0], dtype=torch.bool, device=want.device)
            keep[list(reserved)] = False
            got, want = got[keep], want[keep]
        if want.is_floating_point():
            err = _row_err(got[None], want[None], fp8=want.dtype == REF.FP8)
            assert float(err[0]) <= ROW_TOL, name
        elif name not in ("D.mtp_indices",):  # the selection: checked above
            assert torch.equal(got, want), name
    others = [p for p in bench.pools if p not in bench.writes]
    assert not bench.untouched(others), bench.untouched(others)
    # the launch's outputs are its last region's values
    want = bench.regions["h2"].value.reshape(n, -1)
    err = _row_err(bench.host.h_out.reshape(n, -1), want)
    outs = [("h_out", err)]
    if bench.key.final_mix:
        outs.append(("x", _row_err(bench.x_buf, bench.step.trace["x"])))
    for name, err in outs:
        worst[name] = float(err.max())
        for t, v in enumerate(err.tolist()):
            assert v <= (FLIP_TOL if t in flipped else OUT_TOL), (name, t, v)
    return worst, flipped


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", ["r1", "r2", "r1_100k", "r3", "r4"])
def test_launch_matches_sglang(name, case):
    kind, layer, kv_fp8 = case
    fx = load_fixture(name, kv_fp8=kv_fp8)
    launch = None
    for index in range(sum(k == kind for k, _ in fx.kinds())):
        bench = StageBench(fx.step(kind, index), layer)
        launch = launch or _build(bench)
        bench.run(launch)
        worst, flipped = _check(bench)
        print(f"{name} {kind}#{index} L{layer}: "
              + " ".join(f"{k}={v:.1e}" for k, v in worst.items() if k in ("a.mixx", "og", "h2", "x"))
              + (f"; rows with another selection {sorted(flipped)}" if flipped else ""))  # fmt: skip


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", ["r1", "r2", "r1_100k", "r3", "r4"])
def test_stages_match_sglang_on_the_launchs_own_inputs(name, case):
    """The launch's own error alone: every stage against SGLang's ops on the launch's values of
    the stage's inputs, and the bytes a QSA layer stores (``_check_stages``, ``_check_chain``).
    ``test_launch_matches_sglang`` also has what SGLang's forward makes of a mixer output that
    differs in its last bit; the two together tell which of them a deviation is."""
    kind, layer, kv_fp8 = case
    fx = load_fixture(name, kv_fp8=kv_fp8)
    launch = None
    for index in range(sum(k == kind for k, _ in fx.kinds())):
        bench = StageBench(fx.step(kind, index), layer)
        launch = launch or _build(bench)
        bench.run(launch)
        if bench.kind == "qsa":
            _check_chain(bench)
        _check_stages(bench)


def _coded(key) -> dict:
    """The regions a build hands over as FP8 codes -> the elements of a row."""
    out = {"og": 6144} if LY.og_codes(key) else {}
    return {**out, "a.mixx": 2560} if LY.mixx_codes(key) else out


@needs_gpu
@pytest.mark.parametrize("option", list(SERVED))
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", ["r2", "r3", "r4"])
def test_code_hand_offs_keep_every_bit(name, case, option):
    """A build with the option against the one without (the launch as it was before the option:
    the same code object), on the same recorded step: the codes and scales are SGLang's
    quantization of the bf16 values the other build hands over, and everything else the
    launch writes, ``h1`` first of all, has the same bits. GDN, PLE, QSA and MTP launches;
    a draft decode has one row a request: nothing changes there."""
    kind, layer, kv_fp8 = case
    fx = load_fixture(name, kv_fp8=kv_fp8)
    launches = {}
    for step in fx.steps(kind)[:3]:
        old, new = (StageBench(step, layer, **{option: on}) for on in (False, True))
        for b in (old, new):
            if b.key not in launches:
                launches[b.key] = _build(b)
            b.run(launches[b.key])
        n, coded = new.host.S, _coded(new.key)
        assert bool(coded) == (n > 4), (n, coded)
        tag = new.host.tag()
        for region in old.regions:
            a, b = (x.host.region(0, region) for x in (old, new))
            if region in coded:
                k = coded[region]
                want = a[: n * k // 2, 0].contiguous().view(torch.bfloat16).view(n, k)
                codes, scale = REF.fp8_codes_ref(want)
                xq, xs = REF.fp8_quant_rows(want)  # (the reference is SGLang's)
                assert torch.equal(xq.contiguous().view(torch.int32), codes)
                assert torch.equal(xs.view(-1), scale)
                m = n * k // 4
                assert bool((b[: m + n, 1] == tag).all()), f"{region}: not written"
                assert torch.equal(b[:m, 0].contiguous().view(n, -1), codes), region
                assert torch.equal(b[m : m + n, 0], scale.view(torch.int32)), region
                continue
            if region == "og_amax" and "og" in coded and new.kind == "gdn":
                continue  # its producers' own exchange (a maximum a head)
            assert torch.equal(a, b), f"{region}: other bits"
        for a, b in ((old.host.h_out, new.host.h_out), (old.x_buf, new.x_buf)):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), "outputs"
        for p in old.pools:
            a, b = (y.pools[p].contiguous().view(torch.uint8) for y in (old, new))
            assert torch.equal(a, b), f"pool {p}"


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4"])
def test_graph_replay_is_the_eager_launch(name, case):
    kind, layer, kv_fp8 = case
    fx = load_fixture(name, kv_fp8=kv_fp8)
    steps = fx.steps(kind)[:4]
    eager, launch = [], None
    for step in steps:
        bench = StageBench(step, layer, **SERVED)
        launch = launch or _build(bench)
        bench.run(launch)
        eager.append((bench.host.h_out.clone(), bench.x_buf.clone(), {k: bench.pools[k].clone() for k in bench.writes}))  # fmt: skip
    bench = StageBench(steps[0], layer, **SERVED)
    bench.run(launch)  # nothing may compile inside a capture
    bench.host.next_step()
    graph, _ = bench.capture(launch)
    for i, step in enumerate(steps):
        bench.switch(step)
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        h, x, pools = eager[i]
        assert torch.equal(bench.host.h_out.view(torch.int16), h.view(torch.int16)), i
        assert torch.equal(bench.x_buf.view(torch.int16), x.view(torch.int16)), i
        for k, v in pools.items():
            same = torch.equal(*(t.contiguous().view(torch.uint8) for t in (bench.pools[k], v)))  # fmt: skip
            assert same, (i, k)


# A stage that reads what another wave of its CTA has overwritten, or a pair of the step
# before, shows only now and then and only when the inputs change between the replays: with
# the LDS barriers between the stages left out, 1.4 of 1000 replays of a QSA layer differed.
RACE_REPLAYS = 3000


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", ["r1", "r2", "r1_100k", "r3", "r4"])
def test_replays_on_changing_inputs_keep_their_bits(name, case):
    from qwen38_gfx1250.fixtures import _BATCH_TENSORS, _storages

    kind, layer, kv_fp8 = case
    steps = load_fixture(name, kv_fp8=kv_fp8).steps(kind)[:4]
    want, launch = [], None
    for step in steps:
        bench = StageBench(step, layer, **SERVED)
        launch = launch or _build(bench)
        bench.run(launch)
        want.append(bench.host.h_out.clone())
    bench = StageBench(steps[0], layer, **SERVED)
    bench.run(launch)
    bench.host.next_step()
    graph, _ = bench.capture(launch)

    def inputs():
        """Everything of a step the launch reads, where the graph reads it."""
        batch = [getattr(bench.batch, f) for f in _BATCH_TENSORS]
        own = [bench.host.h_in, bench.hin_ssq] + ([] if bench.draft else [bench.emb_buf])  # fmt: skip
        return [t for t in batch if t is not None] + own + list(_storages(bench.pools))

    saved = []
    for step in steps:
        bench.switch(step)
        saved.append([t.clone() for t in inputs()])
    bad = torch.zeros(len(steps), dtype=torch.int64, device="cuda")
    for i in range(RACE_REPLAYS):
        k = (i * 7 + i // 5) % len(steps)
        for t, v in zip(inputs(), saved[k]):
            t.copy_(v)
        graph.replay()
        same = (bench.host.h_out.view(torch.int16) == want[k].view(torch.int16)).all()
        bad[k] += ~same
    assert bench.host.error_words() == [0, 0, 0]
    assert not bool(bad.any()), f"replays with other bits, by step: {bad.tolist()} of {RACE_REPLAYS}"  # fmt: skip
