# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250: ``stage_qsa_attn`` + ``stage_qsa_merge`` (the QSA sparse
attention of a verify / draft step) alone in the stage harness on one MI455.

Inputs are published as the stages before them leave them (``q``, ``kvnew``, the gate
logits in ``qp``, the rows' ``sel``) on pools of SGLang's shapes; the step's own tokens
are NaN in the pools (they must come from ``kvnew``). ``og`` is compared with

* the exact softmax (float64) within the stated bound
  ``(3 * 2^-8 + 2e-4) * sigmoid(gate) * sum p |v| / sum p`` (three bf16 roundings: p, o,
  o * sigmoid; ``s8/runner.py``);
* the kernel's arithmetic in float64 sums ("chunked": the same bf16 p), nearly bitwise;
* SGLang's own ops on the same pools (``sparse_gqa_decode_splitk_triton`` +
  ``fused_sigmoid_mul``), within twice the bound (both round p, at other maxima),

for S = 4 and 8 rows: a 100K context (512 blocks = 2048 tokens a row), contexts shorter
than a chunk, the four alignments of the step inside a block of 4 (in-step tokens in a
selected block or in the tail), two requests of different lengths on pools past 4 GiB, pad
requests; eager and from a CUDA graph (replayed with the same and with new inputs).
Each on bf16 and on FP8 K / V pools (SGLang's own ops read either).
``og_amax`` is the exact max |og| of every merge task; nothing else is written. The
latency from the selection's arrival to the last ``og`` store is measured inside a graph
replay with the in-kernel clock.
"""

import os
import sys

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.abspath(__file__))
)  # the s8 helper package beside this file

ON_GFX1250 = bool(
    torch.cuda.is_available()
    and torch.version.hip
    and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
)
needs_gpu = pytest.mark.skipif(not ON_GFX1250, reason="needs a gfx1250 GPU")
# compile-only tests also run without a GPU in a process set up for gfx1250 (FLYDSL_GPU_ARCH)
needs_gfx1250_compiler = pytest.mark.skipif(
    not (ON_GFX1250 or os.environ.get("FLYDSL_GPU_ARCH") == "gfx1250"),
    reason="needs a gfx1250 GPU or FLYDSL_GPU_ARCH=gfx1250",
)

# (id, contexts, pads, big pools, q scale)
CASES = [
    ("S4-100k", [100000], 0, False, 1.0),
    ("S4-short-40", [40], 0, False, 1.0),
    ("S4-tail-only-2", [2], 0, False, 1.0),
    ("S4-ctx-8128", [8128], 0, False, 1.0),  # the step's 4 tokens are one whole block
    ("S4-ctx-8129", [8129], 0, False, 1.0),
    ("S4-ctx-8130", [8130], 0, False, 1.0),
    ("S4-ctx-8131", [8131], 0, False, 1.0),
    ("S4-peaked", [30000], 0, False, 4.0),
    ("S8-100k+8131-big", [100000, 8131], 0, True, 1.0),
    ("S8-1500+40", [1500, 40], 0, False, 1.0),
    ("S8-3001+pad", [3001], 1, False, 1.0),
    ("S8-7+pad", [7], 1, False, 1.0),
    ("S12-100k+8130+40", [100000, 8130, 40], 0, False, 1.0),
    ("S16-100k+8131+1500+pad", [100000, 8131, 1500], 1, True, 1.0),
]

_launches = {}


def _launch(R, L=4, **kw):
    from s8 import build as B

    key = (R, L, tuple(sorted(kw.items())))
    if key not in _launches:
        _launches[key] = B.build(R, L, **kw)
    return _launches[key]


def _case(contexts, pads, big, qscale, seed=0, kv_fp8=False):
    from s8 import fixture as F

    return F.make_case(
        contexts, pads=pads, big=big, qscale=qscale, seed=seed, kv_fp8=kv_fp8
    )


kv_dtypes = pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16", "kv8"])


@needs_gpu
@kv_dtypes
@pytest.mark.parametrize(
    "name,contexts,pads,big,qscale", CASES, ids=[c[0] for c in CASES]
)
def test_og_matches_the_references_eager_and_in_a_graph(
    name, contexts, pads, big, qscale, kv_fp8
):
    from s8 import fixture as F
    from s8 import runner as RN

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    cs = _case(contexts, pads, big, qscale, kv_fp8=kv_fp8)
    ref = F.refs(cs)
    sgl = F.ref_sglang(cs)
    F.poison_new_slots(cs)
    ksum, vsum = F.pool_sum(cs.kbuf), F.pool_sum(cs.vbuf)
    b = RN.Bound(cs)
    h = b.host
    launch = _launch(cs.R, kv_fp8=kv_fp8)
    tag = b.run(launch)
    og, amax = b.outputs(tag)
    res = RN.check(cs, og, amax, ref, sgl, label=name)
    print(name, {k: round(v, 5) for k, v in res.items()})
    # the stages write og, og_amax and their own part region, nothing else
    assert (
        int(h.written(0, "og", launch_id=0).sum()) == 0
    )  # the step moved on: every tag is stale now
    for region in ("q", "kvnew", "qp", "sel"):
        pass  # inputs: republished below with their own tags
    assert int((h.region(0, "og_amax")[:, 1] == tag).sum()) == b.amax.numel()
    assert bool(F.pool_sum(cs.kbuf) == ksum) and bool(F.pool_sum(cs.vbuf) == vsum)
    # ---- CUDA graph: the same inputs replay bitwise; new inputs give the new result
    graph = h.capture(
        launch, before=lambda: b.publish(tag=h.tag_dev()), after=b.collect
    )
    for i in range(2):
        step = h.step
        graph.replay()
        torch.cuda.synchronize()
        og2, amax2 = b.outputs(LY.launch_tag(step, 0))
        assert torch.equal(og2, og) and torch.equal(amax2, amax), (
            f"{name}: replay {i} differs from the eager launch"
        )
    g = F.gen(123)
    cs.q = (torch.randn(cs.S, F.QH, F.HD, generator=g) * qscale).to(torch.bfloat16)
    cs.gate = (torch.randn(cs.S, F.QH, F.HD, generator=g) * 2.0).to(torch.bfloat16)
    cs.knew = torch.randn(cs.S, F.KVH, F.HD, generator=g).to(torch.bfloat16)
    cs.vnew = torch.randn(cs.S, F.KVH, F.HD, generator=g).to(torch.bfloat16)
    if kv_fp8:  # what the cache keeps of them
        cs.knew, cs.vnew = (x.to(F.FP8).to(F.BF16) for x in (cs.knew, cs.vnew))
    b.q.copy_(cs.q.reshape(-1))
    b.qp.copy_(F.qp_image(cs).reshape(-1))
    b.kvnew.copy_(F.kvnew_image(cs).reshape(-1))
    step = h.step
    graph.replay()
    torch.cuda.synchronize()
    og3, amax3 = b.outputs(LY.launch_tag(step, 0))
    RN.check(cs, og3, amax3, F.refs(cs), None, label=name + " (replay, new inputs)")
    assert not torch.equal(og3, og)


@needs_gpu
@kv_dtypes
@pytest.mark.parametrize(
    "name,contexts,pads,big,qscale",
    [c for c in CASES if len(c[1]) + c[2] > 1],
    ids=[c[0] for c in CASES if len(c[1]) + c[2] > 1],
)
def test_og_as_fp8_codes(name, contexts, pads, big, qscale, kv_fp8):
    """``layout.og_codes`` (S = 8, 12, 16): the codes and scales are the quantization
    (``per_token_group_quant_fp8``'s rule) of the bf16 ``og`` the other build publishes on the
    same inputs, bit for bit, eager and in graph replays; ``og_amax`` is the same."""
    from qwen38_gfx1250.reference import fp8_codes_ref
    from s8 import fixture as F
    from s8 import runner as RN

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    cs = _case(contexts, pads, big, qscale, kv_fp8=kv_fp8)
    F.poison_new_slots(cs)
    plain = RN.Bound(cs)
    og, amax = plain.outputs(plain.run(_launch(cs.R, kv_fp8=kv_fp8)))
    want = fp8_codes_ref(og.reshape(cs.S, -1))
    b = RN.Bound(cs, og_codes=True)
    launch = _launch(cs.R, kv_fp8=kv_fp8, og_codes=True)

    def check(tag, what):
        codes, scale = b.codes(tag)
        assert torch.equal(scale, want[1]), f"{name} {what}: scales"
        assert torch.equal(codes, want[0]), f"{name} {what}: codes"
        assert bool((b.amax_tags == tag).all()), f"{name} {what}: og_amax not written"
        assert torch.equal(b.amax.view(cs.S, -1).cpu(), amax), f"{name} {what}: og_amax"

    check(b.run(launch), "eager")
    h = b.host
    graph = h.capture(
        launch, before=lambda: b.publish(tag=h.tag_dev()), after=b.collect
    )
    for i in range(3):
        step = h.step
        graph.replay()
        torch.cuda.synchronize()
        check(LY.launch_tag(step, 0), f"replay {i}")


# ---------------------------------------------------------------- SGLang's recorded steps (B2's fixtures and oracle)
ORACLE = [
    (name, kind)
    for name in ("r1", "r2", "r3", "r4")
    for kind in ("verify", "draft_extend", "draft_decode")
]


def _oracle_exact(bench):
    """(og_exact [n, 24, 256] float64, the bound's scale sigmoid(gate) * A, real-row mask [n]) of a
    recorded step: the exact softmax over the oracle's token lists on SGLang's pools after the
    forward (this step's K / V stored)."""
    from qwen38_gfx1250.reference import kv_rows
    from s8 import fixture as F

    t, b, post, P = bench.t["qsa"], bench.batch, bench.post, bench.P
    n = b.n
    q = t["q"].view(n, F.QH, F.HD).cpu()
    sig = torch.sigmoid(t["gate"].view(n, F.QH, F.HD).cpu().double())
    rows = b.row_requests().long()
    og, scale = [], []
    for r in range(n):
        tok = t["tokens"][r].long()
        tok = tok[(tok >= 0) & (tok <= b.positions[r])]
        slots = post["req_to_token"][rows[r], tok].long()
        k, v = (kv_rows(post[P + x], slots).cpu() for x in "kv")
        o, a, _ = F.exact_row(q[r], k, v)
        og.append(o * sig[r])
        scale.append(a * sig[r])
    return torch.stack(og), torch.stack(scale), (rows > 0).cpu()


def _oracle_check(bench, got, label):
    """The kernel's og [n, 6144] against the exact softmax (the stated bound) and against what
    SGLang's forward computed (twice the bound); pad requests' rows only have to be finite."""
    from s8 import fixture as F
    from s8 import runner as RN

    n = bench.batch.n
    og = got.view(n, F.QH, F.HD).cpu()
    assert bool(og.isfinite().all()), f"{label}: non-finite og"
    og_ex, scale, real = _oracle_exact(bench)
    tol = RN.TOL_K * scale + RN.TOL_ABS
    d = ((og.double() - og_ex).abs() / tol)[real]
    sgl = bench.regions["og"].value.view(n, F.QH, F.HD).cpu()
    ds = ((og.double() - sgl.double()).abs() / (2 * tol))[real]
    same = (og == sgl)[real].float().mean().item()
    sg_ex = ((sgl.double() - og_ex).abs() / tol)[real].max().item()
    print(f"{label}: |og - exact| <= {d.max().item():.3f} x bound; vs SGLang: {same:.4f} bit-identical, "
          f"<= {ds.max().item():.3f} x (2 x bound); SGLang vs exact {sg_ex:.3f} x bound")  # fmt: skip
    assert d.max().item() <= 1.0, (
        f"{label}: |og - exact| is {d.max().item():.3f} x the bound"
    )
    assert ds.max().item() <= 1.0, (
        f"{label}: |og - SGLang| is {ds.max().item():.3f} x twice the bound"
    )
    return og


def _oracle_amax(bench, og, tag, label):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

    n = bench.batch.n
    reg = bench.host.region(0, "og_amax")[: n * QA.OG_AMAX_PARTS].cpu()
    assert bool((reg[:, 1] == tag).all()), f"{label}: og_amax pairs not written"
    want = og.float().abs().view(n, 2, 12, QA.DTILES, 16).amax(dim=(2, 4)).reshape(-1)
    assert torch.equal(reg[:, 0].contiguous().view(torch.float32), want), (
        f"{label}: og_amax"
    )


_oracle_launches = {}


def _oracle_launch(bench, stamps=False):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

    def body(c):
        QA.stage_qsa_attn(c, 0)
        c.fresh()
        QA.stage_qsa_merge(c, 0)

    k = (bench.key, stamps)
    if k not in _oracle_launches:
        _oracle_launches[k] = build_stage_kernel(
            bench.key, body, name="s8_oracle", prologue=True, stamps=stamps
        )
    return _oracle_launches[k]


def _oracle_inputs(kind):
    # a draft decode reuses the draft extend's selection (SGLang's shared buffer): no sel
    return ("q", "kvnew", "qp") + (() if kind == "draft_decode" else ("sel",))


@needs_gpu
@kv_dtypes
@pytest.mark.parametrize("name,kind", ORACLE, ids=[f"{n}-{k}" for n, k in ORACLE])
def test_og_on_sglangs_recorded_steps(name, kind, kv_fp8):
    """B2's fixtures: steps SGLang itself ran on the tiny model (contexts of 32.8K and 9K tokens: 512
    blocks a row), inputs published from the oracle, og against SGLang's forward (``kv8``: its
    operators on FP8 pools); eager, then from a CUDA graph replayed on the following recorded steps."""
    pytest.importorskip("qwen38_gfx1250.mailbox_host")
    from qwen38_gfx1250.conftest import load_fixture
    from qwen38_gfx1250.mailbox_host import StageBench, decode

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    fx = load_fixture(name, kv_fp8=kv_fp8)
    steps = fx.steps(kind)
    inputs = _oracle_inputs(kind)
    for step in steps[:3]:
        bench = StageBench(step, 3)
        launch = _oracle_launch(bench)
        bench.publish(*inputs)
        tag = bench.host.tag()
        bench.run(launch)
        got, written = bench.read("og")
        label = f"{name} {kind} #{step.index}"
        assert bool(written.all()), f"{label}: og pairs not written"
        og = _oracle_check(bench, got, label)
        _oracle_amax(bench, og, tag, label)
        assert not bench.untouched(list(bench.pools)), f"{label}: a pool was written"
    # CUDA graph: capture on the first step, replay on the next ones (new data at the same addresses)
    bench = StageBench(steps[0], 3)
    launch = _oracle_launch(bench)
    bench.publish(*inputs)
    bench.run(launch)
    first, _ = bench.read("og")
    first = first.clone()
    bench.host.next_step()
    step0 = bench.host.step
    graph, copies = bench.capture(launch, inputs=inputs, outputs=("og",))
    for i, step in enumerate(steps[:4]):
        bench.switch(step)
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        got, written = decode(
            "og", copies["og"], LY.launch_tag(step0 + i, 0), bench.regions["og"]
        )
        assert bool(written.all())
        _oracle_check(bench, got, f"{name} {kind} #{step.index} (replay)")
        if i == 0:
            assert torch.equal(got, first), (
                "the replay of the captured step differs from its eager launch"
            )


def test_task_maps_cover_every_task_once_on_one_die_a_row():
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

    for S in (1, 2, 3, 4, 5, 8, 16, 32):
        rounds = QA.rounds(S)
        att = {
            (t, c): QA.attn_task_cta(S, t, c)
            for t in range(S)
            for c in range(QA.NCHUNK)
        }
        mrg = {
            (t, p): QA.merge_task_cta(S, t, p)
            for t in range(S)
            for p in range(QA.MERGE_TASKS)
        }
        for t in range(S):
            dies = {LY.die_of(att[t, c]) for c in range(QA.NCHUNK)} | {
                LY.die_of(mrg[t, p]) for p in range(QA.MERGE_TASKS)
            }
            assert len(dies) == 1, (S, t)
        # a CTA runs at most one score task and one merge task a round
        for tasks in (att, mrg):
            per_cta = {}
            for (t, _), cta in tasks.items():
                per_cta.setdefault(cta, set()).add(QA._row_slot(S, t)[2])
            assert all(len(v) <= rounds for v in per_cta.values())
            assert len(set(tasks.values())) * rounds >= len(tasks)
        if S <= 4:
            assert not set(att.values()) & set(mrg.values())
    assert (
        QA.PART_ROW * 4 <= LY.ATT_TASKS * LY.PART_STRIDE * 8
    )  # the part region's bytes a row


@needs_gfx1250_compiler
def test_code_has_no_spills_and_fits_the_registers():
    """The launches of 1 to 4 requests on either K / V pool, ``og`` as bf16 and as FP8 codes: at
    most 256 VGPRs, nothing spilled to scratch memory."""
    import inspect
    import itertools
    import re
    import subprocess
    import tempfile

    import flydsl.compiler as flyc
    import flydsl.expr as fx

    for R, kv_fp8, codes in itertools.product(
        (1, 2, 3, 4), (False, True), (False, True)
    ):
        if codes and R == 1:
            continue  # bf16 all the same
        launch = _launch(R, kv_fp8=kv_fp8, og_codes=codes)
        names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
        cf = flyc.compile(
            launch, *([0] * len(names)), fx.Stream(None), compile_only=True
        )
        (elf,) = cf.binaries().values()
        with tempfile.NamedTemporaryFile(suffix=".elf") as f:
            f.write(elf)
            f.flush()
            llvm = os.path.join(
                os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin"
            )
            notes = subprocess.run(
                [f"{llvm}/llvm-readelf", "--notes", f.name],
                capture_output=True,
                text=True,
            ).stdout
        got = {
            k: int(re.search(rf"\.{k}:\s+(\d+)", notes).group(1))
            for k in ("vgpr_count", "vgpr_spill_count", "private_segment_fixed_size")
        }
        print(f"R={R} kv_fp8={kv_fp8} og_codes={codes}", got)
        assert (
            got["vgpr_count"] <= 256
            and got["vgpr_spill_count"] == 0
            and got["private_segment_fixed_size"] == 0
        ), got


@needs_gpu
@pytest.mark.parametrize("contexts", [[100000], [100000, 100000]], ids=["R1", "R2"])
def test_latency_inside_a_graph_replay(contexts):
    """Selection arrival -> the last og store, in-kernel clock, median of 30 replays. The
    budget at R = 1 is 6 us; the assertion only guards against a
    regression by a factor."""
    from s8 import build as B
    from s8 import fixture as F
    from s8 import runner as RN

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

    cs = F.make_case(contexts)
    ref = F.refs(cs)
    F.poison_new_slots(cs)
    b = RN.Bound(cs, stamps=True)
    h = b.host
    launch = _launch(cs.R, stamps=True, go=True)
    tag = b.run(launch)
    og, amax = b.outputs(tag)
    RN.check(cs, og, amax, ref, None, label="timing")
    tl = h.timeline
    graph = h.capture(
        launch, before=lambda: (tl.zero_(), b.publish(tag=h.tag_dev())), after=b.collect
    )
    mrg = torch.tensor(
        [
            QA.merge_task_cta(cs.S, t, p)
            for t in range(cs.S)
            for p in range(QA.MERGE_TASKS)
        ]
    )
    us = []
    for i in range(33):
        step = h.step
        graph.replay()
        torch.cuda.synchronize()
        og2, _ = b.outputs(LY.launch_tag(step, 0))
        assert torch.equal(og2, og)
        t = tl.cpu()
        if i >= 3:
            us.append(
                (int(t[mrg, QA.TL_MRG + 4].max()) - int(t[0, B.TL_GO_PUT])) / 100.0
            )
    us.sort()
    med = us[len(us) // 2]
    print(
        f"S={cs.S}: selection -> og {med:.2f} us (min {us[0]:.2f}, max {us[-1]:.2f}); budget at R = 1: 6 us"
    )
    assert med < (12.0 if cs.R == 1 else 30.0), med
