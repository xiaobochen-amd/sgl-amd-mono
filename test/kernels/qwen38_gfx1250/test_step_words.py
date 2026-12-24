# SPDX-License-Identifier: Apache-2.0
"""The launches as serving builds them: each workgroup reads the step from its own word and
moves it on (``MonoBuild.steps``), an MTP launch takes the addresses of its hidden states and
token ids as arguments (``mtp_args``), and the hand-offs are FP8 codes
(``runner.CODES``). Against the same launch with the host's step, the table's
addresses and bf16 hand-offs, bit for bit: eager, replayed on changing inputs with nothing between two
replays, and with inputs that a graph makes itself; then the launches of a whole step on one
scratch and one set of step words, and the draft's two step kinds in turn.

Waits time out after ``DEADLINE_S``. One case runs only when asked for, in a process of its
own. ``QWEN38_TEST_TIMEOUT=1``: a workgroup whose step word is behind must stop the launch. The
guard stops it with a GPU page fault ON PURPOSE: the kernel log gets fault lines, and the driver
has to tear the queue down. Alone, last, on a card nobody else needs.
"""

import os
import random
import re
import subprocess
import sys

import pytest
import torch
from qwen38_gfx1250.conftest import load_fixture, needs_gpu
from qwen38_gfx1250.mailbox_host import StageBench
from qwen38_gfx1250.test_launch import KV_CASES, KV_IDS, _build

REPLAYS = 3000
DEADLINE_S = 5.0  # a wait of a launch that is well takes microseconds
STEP_REPLAYS = 500
NAMES = ["r1", "r2", "r3", "r4"]
DRAFTS = [c for c in KV_CASES if c[0] != "verify"]
DRAFT_IDS = [i for c, i in zip(KV_CASES, KV_IDS) if c[0] != "verify"]


def _own(step, layer, **changes):
    """A bench of ``step`` whose launch is built and called as the runner does."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.runner import CODES

    draft = step.kind != "verify"
    served = {"steps": "own_end", "mtp_args": draft, "deadline_s": DEADLINE_S}
    served |= CODES
    bench = StageBench(step, layer, **{**served, **changes})
    if draft:
        _read_at(bench, bench.batch.hidden_states, bench.batch.input_ids)
    return bench


def _read_at(bench, hidden, ids):
    """The bench's launches read these tensors."""
    host, b = bench.host, (hidden, ids)
    host.args = lambda launch_id=0: (
        b[0].data_ptr(), host.h_out.data_ptr(), host.ptab.data_ptr(),
        host.scratch.data_ptr(), host.epoch.data_ptr(), b[1].data_ptr(),
    )  # fmt: skip


def _out(bench):
    """Everything the launch writes for others, as bytes."""
    ts = [bench.host.h_out, bench.x_buf, *(bench.pools[k] for k in bench.writes)]
    return [t.contiguous().view(torch.uint8).clone() for t in ts]


def _inputs(bench):
    """Everything of a step the launch reads, where its graph reads it."""
    from qwen38_gfx1250.fixtures import _BATCH_TENSORS, _storages

    batch = [getattr(bench.batch, f) for f in _BATCH_TENSORS]
    own = [bench.host.h_in, bench.hin_ssq] + ([] if bench.draft else [bench.emb_buf])
    return [t for t in batch if t is not None] + own + list(_storages(bench.pools))


def _share(benches):
    """The benches' launches use one set of step words, as a runner's do."""
    for bench in benches[1:]:
        bench.host.epoch = benches[0].host.epoch


def _same(a, b):
    return [torch.equal(x, y) for x, y in zip(a, b, strict=True)]


def _words(bench):
    """The guard block's step, and each workgroup's (their distinct values)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    own = bench.host.epoch[LY.EPOCH_OWN : LY.EPOCH_WORDS]
    return int(bench.host.epoch[0]), own.unique().tolist()


def _capture(bench, launch, before=None):
    """A graph of the launch and nothing else (``before()`` in front)."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if before is not None:
            before()
        bench.host.run(launch, sync=False)
    return graph


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", NAMES)
def test_the_serving_build_keeps_the_bits(name, case):
    kind, layer, kv_fp8 = case
    step = load_fixture(name, kv_fp8=kv_fp8).step(kind)
    host = StageBench(step, layer, deadline_s=DEADLINE_S)
    host.run(_build(host))
    own = _own(step, layer)
    launch = _build(own)
    own.run(launch)
    assert all(_same(_out(own), _out(host)))
    assert _words(own) == (1, [1])


@needs_gpu
@pytest.mark.parametrize("name", NAMES)
def test_a_launch_inside_a_step_leaves_the_step(name):
    step = load_fixture(name).step("verify")
    host = StageBench(step, 0, deadline_s=DEADLINE_S)
    host.run(_build(host))
    bench = _own(step, 0, steps="own")
    bench.run(_build(bench))
    assert all(_same(_out(bench), _out(host)))
    assert _words(bench) == (0, [0])


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", NAMES)
def test_replays_with_nothing_between_them_keep_their_bits(name, case):
    """A workgroup that read another's step, or one moved on too early, would take a pair of
    the replay before for this one's: other bits, as the inputs change every time."""
    kind, layer, kv_fp8 = case
    steps = load_fixture(name, kv_fp8=kv_fp8).steps(kind)[:4]
    want, launch = [], None
    for step in steps:
        bench = StageBench(step, layer, deadline_s=DEADLINE_S)
        launch = launch or _build(bench)
        bench.run(launch)
        want.append(bench.host.h_out.clone())
    bench = _own(steps[0], layer)
    launch = _build(bench)
    bench.run(launch)
    graph = _capture(bench, launch)

    def inputs():
        return _inputs(bench)

    saved = []
    for step in steps:
        bench.switch(step)
        saved.append([t.clone() for t in inputs()])
    bad = torch.zeros(len(steps), dtype=torch.int64, device="cuda")
    for i in range(REPLAYS):
        k = (i * 7 + i // 5) % len(steps)
        for t, v in zip(inputs(), saved[k]):
            t.copy_(v)
        graph.replay()
        same = (bench.host.h_out.view(torch.int16) == want[k].view(torch.int16)).all()
        bad[k] += ~same
    # back to back on the same inputs: only the step differs
    k = (REPLAYS * 7 + REPLAYS // 5) % len(steps)
    for t, v in zip(inputs(), saved[k]):
        t.copy_(v)
    for _ in range(200):
        graph.replay()
    assert torch.equal(bench.host.h_out.view(torch.int16), want[k].view(torch.int16))
    assert bench.host.error_words() == [0, 0, 0]
    assert not bool(bad.any()), f"replays with other bits, by step: {bad.tolist()} of {REPLAYS}"  # fmt: skip
    n = 1 + REPLAYS + 200
    assert _words(bench) == (n, [n])


@needs_gpu
@pytest.mark.parametrize("case", DRAFTS, ids=DRAFT_IDS)
@pytest.mark.parametrize("name", NAMES)
def test_a_draft_launch_reads_inputs_its_graph_makes(name, case):
    """As in serving: the token ids and hidden states are outputs of operations captured in
    front of the launch, at addresses the warmup did not see."""
    kind, layer, kv_fp8 = case
    step = load_fixture(name, kv_fp8=kv_fp8).step(kind)
    host = StageBench(step, layer, deadline_s=DEADLINE_S)
    host.run(_build(host))
    bench = _own(step, layer)
    launch, b = _build(bench), bench.batch
    bench.run(launch)
    source = b.hidden_states.clone(), b.input_ids.clone()
    b.hidden_states.zero_(), b.input_ids.zero_()  # what the pointer table names
    made = []

    def before():
        made.extend((source[0] + 0, source[1] + 0))
        _read_at(bench, *made)

    graph = _capture(bench, launch, before)
    assert made[0].data_ptr() != b.hidden_states.data_ptr()
    for _ in range(3):
        bench.host.h_out.zero_(), bench.x_buf.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bench.host.h_out.view(torch.int16), host.host.h_out.view(torch.int16))  # fmt: skip
        assert torch.equal(bench.x_buf.view(torch.int16), host.x_buf.view(torch.int16))
    assert bench.host.error_words() == [0, 0, 0] and _words(bench) == (4, [4])


@needs_gpu
@pytest.mark.parametrize("name", NAMES)
def test_the_launches_of_a_step_share_scratch_and_step_words(name):
    """A verify step as the runner launches it: 13 launches with ids 0 .. 12 on ONE scratch,
    twelve that leave the step and one that moves it on. A launch's mailboxes hold the pairs
    of the launch before it, another layer's values, and those of the step before, another
    input's. The layers of the recorded forward take turns, each launch with its own output."""
    fx = load_fixture(name)
    steps = fx.steps("verify")[:3]
    layers = range(fx.n_layers)
    want = []  # [step][layer] -> h_out of the host-step build
    launches = {}
    for step in steps:
        row = []
        for layer in layers:
            bench = StageBench(step, layer, deadline_s=DEADLINE_S)
            if layer not in launches:
                launches[layer] = _build(bench)
            bench.run(launches[layer])
            row.append(bench.host.h_out.clone())
        want.append(row)

    ids = [i % len(layers) for i in range(13)]  # launch id -> layer
    inner = [_own(steps[0], layer, steps="own") for layer in layers]
    ender = _own(steps[0], ids[-1])
    benches = inner + [ender]
    _share(benches)
    for bench in benches[1:]:
        assert bench.host.scratch.shape == benches[0].host.scratch.shape
        bench.host.scratch = benches[0].host.scratch
    of = [benches[layer] for layer in ids[:-1]] + [ender]
    built = {id(b): _build(b) for b in benches}
    outs = [torch.zeros_like(b.host.h_out) for b in of]

    def step_():
        for i, (bench, out) in enumerate(zip(of, outs)):
            bench.host.h_out = out
            bench.host.run(built[id(bench)], launch_id=i, sync=False)

    saved = []
    for step in steps:
        for bench in benches:
            bench.switch(step)
        saved.append([t.clone() for bench in benches for t in _inputs(bench)])

    def load(k):
        now = [t for bench in benches for t in _inputs(bench)]
        for t, v in zip(now, saved[k], strict=True):
            t.copy_(v)

    bad = torch.zeros(len(steps), len(ids), dtype=torch.int64, device="cuda")

    def compare(k):
        for i, (layer, out) in enumerate(zip(ids, outs)):
            bad[k, i] += (out.view(torch.int16) != want[k][layer].view(torch.int16)).any()  # fmt: skip

    for k in range(len(steps)):  # eager: compiles, too
        load(k)
        step_()
        compare(k)
    torch.cuda.synchronize()
    assert not bool(bad.any()), f"eager, by step and launch: {bad.tolist()}"
    assert _words(ender) == (len(steps), [len(steps)])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step_()
    for i in range(STEP_REPLAYS):
        k = (i * 2 + i // 5) % len(steps)
        load(k)
        graph.replay()
        compare(k)
        if i % 10 == 0:  # an eager step between two replays
            step_()
            compare(k)
    torch.cuda.synchronize()
    assert ender.host.error_words() == [0, 0, 0]
    assert not bool(bad.any()), f"by step and launch: {bad.tolist()} of {STEP_REPLAYS}"
    n = len(steps) + STEP_REPLAYS + (STEP_REPLAYS + 9) // 10
    assert _words(ender) == (n, [n])


@needs_gpu
def test_draft_steps_of_every_size_share_the_step_words():
    """The draft runner's launches: an extend, then decodes, of batches of 1 to 4 requests in
    any order. One set of step words; a scratch for every number of rows and requests, so a
    scratch sees steps that others have moved on since its last launch."""
    benches, want = [], []
    for name in NAMES:
        fx = load_fixture(name, kv_fp8=True)
        for kind in ("draft_extend", "draft_decode"):
            step = fx.step(kind)
            host = StageBench(step, 0, deadline_s=DEADLINE_S)
            host.run(_build(host))
            want.append([t.clone() for t in (host.host.h_out, host.x_buf)])
            benches.append(_own(step, 0))
    _share(benches)
    graphs, launches = [], [_build(b) for b in benches]
    for bench, launch in zip(benches, launches):
        bench.run(launch)
        graphs.append(_capture(bench, launch))
    n, rng = len(benches), random.Random(0)
    bad = torch.zeros(len(benches), dtype=torch.int64, device="cuda")
    for _ in range(STEP_REPLAYS):
        extend = 2 * rng.randrange(len(NAMES))
        for i in (extend, extend + 1, extend + 1):
            bench = benches[i]
            bench.host.h_out.zero_(), bench.x_buf.zero_()
            if rng.random() < 0.1:
                bench.host.run(launches[i], sync=False)
            else:
                graphs[i].replay()
            n += 1
            for got, ref in zip((bench.host.h_out, bench.x_buf), want[i]):
                bad[i] += (got.view(torch.int16) != ref.view(torch.int16)).any()
    torch.cuda.synchronize()
    assert benches[0].host.error_words() == [0, 0, 0]
    assert not bool(bad.any()), f"by batch and step kind: {bad.tolist()}"
    assert _words(benches[0]) == (n, [n])


@needs_gpu
@pytest.mark.skipif(
    os.environ.get("QWEN38_TEST_TIMEOUT") != "1",
    reason="stops a launch with a GPU page fault on purpose: QWEN38_TEST_TIMEOUT=1",
)
def test_a_step_word_that_is_behind_stops_the_launch():
    """RISK: ends in a GPU page fault (``guard.stop_launch``), see the top of this file."""
    out = subprocess.run(
        ["timeout", "-k", "10", "240", sys.executable, "-m", __spec__.name],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",  # no core file of the VRAM
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(out.stdout)
    _check_stopped(out.returncode, out.stdout)


def _check_stopped(code, out):
    """The verdict on ``_behind``'s exit code and output: the guard's deadline stopped the
    launch, which shows as its error word or as its store to the null page. Any other end of
    the child, and a fault elsewhere, is a failure."""
    assert "READY" in out, "the child did not get to the launch"
    assert "RETURNED" not in out, "the launch took pairs of another step for its own"
    assert code not in (0, 124, 137), f"exit {code}: it hung or left as if well"
    faults = re.findall(r"fault by GPU .* on address \(?(0x[0-9a-fA-F]+|nil)", out)
    assert {int(a, 16) for a in faults if a != "nil"} <= {0}, faults
    stopped = re.search(r"^STOPPED \[(\d+), (\d+), (\d+)\]", out, re.M)
    if stopped:  # where HIP survives the fault: the words (deadline, peer, fault)
        deadline, *others = map(int, stopped.groups())
        assert deadline > 0 and others == [0, 0], stopped[0]
    else:
        assert faults, f"exit {code} without a sign of the guard"


def _behind():
    """The child of the test above."""
    from qwen38_gfx1250 import reference

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    reference.setup()  # what ``conftest.py`` does for a test process
    bench = _own(load_fixture("r1").step("draft_decode"), 0, deadline_s=2.0)
    launch = _build(bench)
    bench.run(launch)  # as it should be: step 0
    word = LY.EPOCH_OWN + 2 * 17
    bench.host.epoch[word : word + 2] -= 1  # workgroup 17 stays a step behind
    torch.cuda.synchronize()
    print("READY", flush=True)
    bench.host.run(launch)
    # HIP may let this return after a fault; no error word means that nothing stopped
    err = bench.host.error_words()
    print("STOPPED" if any(err) else "RETURNED", err, flush=True)
    sys.exit(3 if any(err) else 0)


if __name__ == "__main__":
    _behind()
