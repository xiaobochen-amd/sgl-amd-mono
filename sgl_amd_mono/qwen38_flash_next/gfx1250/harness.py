# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008
"""Launch one stage (or a few) of the Qwen3.8-Flash-Next gfx1250 monokernel alone.

``build_stage_kernel(key, body)`` wraps ``body(c)`` into a 256 x 512 launch with the
context, guard, step tag and pointer table a real launch has, so a stage runs
without the stages before it: the host publishes the stage's inputs into mailbox
regions / global buffers with the current tag, launches, and reads the outputs.

Host-side contract (``StageHost`` is its reference implementation; ``BASE_API.md``):

* launch arguments ``(h_in, h_out, ptab, scratch, epoch, launch_id)``, as a real
  launch: ``h_in`` / ``h_out`` bf16 [S, 10240] residual streams; ``ptab`` int64
  [(n_layers + 2) * N_PTR], row ``layer`` the layer's ``layout.P_*`` pointers, row
  ``n_layers`` the ``layout.G_*`` globals, row ``n_layers + 1`` the final mixer's;
  ``scratch`` the mailbox buffer of ``layout.scratch_layout(n_layers + 2, S, R)``;
  ``epoch`` int32 [``guard.GUARD_WORDS`` ..]: word 0 the step, words 1-2 the wait
  deadline in clock ticks (int64), words 3-5 the guard's error words;
* the tag of a launch is ``step * LAUNCH_SLOTS + launch_id + 1``
  (``layout.launch_tag``); pair i of region "L<layer>.<name>" is the two int32 at
  byte ``regions[name] + 8 * i``: the value word, then the tag word. A pair is
  current when its tag word equals the launch's tag. Inputs are published with that
  tag before the launch; outputs are read after it and each read pair's tag is
  checked (a stale tag means the stage never wrote it);
* value words: "bf16" regions hold two bf16 (element 2 i in the low half), "f32"
  one float, "i32" one int (``layout.region_kind``);
* after a step the host moves the step on with a device op (``epoch[:1].add_(1)``),
  which a captured CUDA graph replays: every replay gets fresh tags, so nothing is
  ever cleared.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.jit_function import JitFunction
from flydsl.expr import const_expr
from flydsl.expr.typing import Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import wait_stores
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple

from . import layout as LY
from .base import make_ctx
from .config import HC_DIM, MonoBuild

SOURCES = kernel_sources(__name__)

# timeline points the harness stamps (``stamps=True``); the GEMM drivers stamp
# base.TL_GEMM_* (8..11); a stage may use the others
TL_ENTER, TL_DONE, TL_STORED = 0, 1, 2


def _body_key(body) -> str:
    """The stage body's identity for the build key: its qualified name and, for a
    body defined in this package, the digest of the code it traces."""
    mod = getattr(body, "__module__", None) or ""
    func = getattr(body, "func", body)
    name = f"{mod}.{getattr(func, '__qualname__', repr(func))}"
    try:
        return f"{name}:{kernel_sources(mod)}"
    except (FileNotFoundError, AttributeError):
        return name


def build_stage_kernel(
    key: MonoBuild,
    body,
    name: str = "stage",
    prologue: bool = False,
    stop: bool = True,
    stamps: bool = False,
):
    """Return the ``@flyc.jit`` launcher ``launch(h_in, h_out, ptab, scratch, epoch,
    launch_id, stream=)`` of a 256 x 512 launch that runs ``body(c)``.

    ``key``: the launch's ``MonoBuild`` (rows, layer kinds: ``key.plan`` sizes the
    scratch and the pointer table as in a real launch). ``body(c)``: called once
    while the kernel is traced, with the context; it calls the stage(s) under test
    (``c.fresh()`` between stages). A plain function is made ``@flyc.jit``.
    ``name``: a symbol-safe tag of the kernel's name. ``prologue``: run
    ``c.load_tables()`` first (needs the global row's G_POS, G_REQ, G_MAMBA_MAP, and
    G_SEQ / G_INPUT_IDS where the key asks for them). ``stop=False``: a wait that
    times out sets the guard's error words and the launch runs on (read
    ``epoch[3:6]``) instead of stopping with a GPU fault. ``stamps``: thread 0 of
    every CTA stores the 100 MHz clock into row ``bid`` of the int64 [256][TL_POINTS]
    buffer at global slot G_TIMELINE: TL_ENTER before the body, TL_DONE after it
    (every wave done), TL_STORED once the CTA's stores are acknowledged; the body
    may add ``c.stamp(k)`` marks. (The 256 CTAs of a launch do not enter
    at the same moment; time a stage from its producers' stamp, not from TL_ENTER.)
    """
    keyed = (key_tuple(key, SOURCES), _body_key(body), name, prologue, stop, stamps)
    LY.check_target()
    if (
        not isinstance(body, JitFunction)
        and getattr(body, "__name__", "") != "<lambda>"
    ):
        body = flyc.jit(body)
    kernel_name = kernel_symbol(
        "qwen38_flash_next_stage",
        n=name,
        s=key.nreq * key.ntok,
        r=key.nreq,
        p="".join(k[0] for k in key.layers),
    )

    @flyc.kernel(name=kernel_name, known_block_size=[THREADS, 1, 1])
    def stage_kernel(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int64,  # an address with ``mtp_args``, as in the real launch
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
                stop=stop,
            )
        ):
            c = make_ctx(key, h_in, h_out, ptab, scratch, epoch, launch_id)
            if const_expr(stamps):
                c.timeline = c.gptr(LY.G_TIMELINE)
                c.stamp(TL_ENTER)
            if const_expr(prologue):
                c.load_tables()
                c.fresh()
            body(c)
            if const_expr(stamps):
                c.fresh()
                c.barrier()
                c.stamp(TL_DONE)
                wait_stores()
                c.barrier()
                c.stamp(TL_STORED)

    @flyc.jit
    def launch(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int64,  # an address with ``mtp_args``, as in the real launch
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        stage_kernel(h_in, h_out, ptab, scratch, epoch, launch_id).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


# ---------------------------------------------------------------- host side
def aiter_split_k(m: int, n: int, k: int) -> int:
    """The split_k of the kernel ``aiter.gemm_a8w8_bpreshuffle`` runs for an FP8
    [m, k] x [n, k] GEMM on this device: its tuned row for the shape, else its
    untuned gfx1250 fallback (the rule of ``aiter.ops.gemm_op_a8w8.
    _gemm_a8w8_bpreshuffle_into``). It is the ``ks`` that makes ``base.act_gemm8``
    bit-identical to aiter. Needs the device: aiter keys its rows on the GPU and its
    CU count."""
    import re

    import torch
    from aiter.ops import gemm_op_a8w8 as g

    cfg = g.get_GEMM_config_with_quant_type(
        m,
        n,
        k,
        torch.float8_e4m3fn,
        g.AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE,
    )
    if cfg is not None and str(cfg.get("libtype")) != "flydsl":
        raise RuntimeError(
            f"aiter runs a {cfg.get('libtype')} kernel for [{m}, {k}] x [{n}, {k}]"
        )
    if cfg is not None:
        name = str(cfg.get("kernelName", ""))
    else:
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_bpreshuffle_wmma_common import (
            kernel_fits_shape,
            kernels_list,
        )

        fits = [ki for ki in kernels_list.values() if kernel_fits_shape(ki, m, n, k)]
        if not fits:
            raise RuntimeError(
                f"aiter has no gfx1250 kernel for [{m}, {k}] x [{n}, {k}]"
            )
        want_tm = min(256, max(16, 1 << (m - 1).bit_length()))
        name = min(
            fits, key=lambda x: (abs(x.tile_m - want_tm), -x.tile_n, -x.tile_k)
        ).name
    found = re.search(r"_sk(\d+)_", name)
    if found is None:
        raise RuntimeError(f"aiter kernel {name!r}: no split_k in its name")
    return int(found.group(1))


class StageHost:
    """The host side of a stage launch: buffers, pointer table, tags, publish and
    read of mailbox regions, eager launch and CUDA graph capture. The reference
    implementation of the contract in this module's docstring (torch only).

    ``StageHost(key)`` allocates ``scratch`` (zeroed: every tag stale), ``epoch``
    (deadline ``deadline_s``), ``ptab`` (zeros), ``h_in`` / ``h_out`` and, with
    ``stamps``, the timeline buffer (its pointer at G_TIMELINE).
    """

    def __init__(self, key: MonoBuild, deadline_s: float = 20.0, stamps: bool = False):
        import torch

        self.torch = torch
        self.key = key
        self.S, self.R = key.nreq * key.ntok, key.nreq
        self.n_layers = len(key.layers)
        self.dev = torch.device("cuda")
        self.regions, self.scratch_bytes = LY.scratch_layout(
            self.n_layers + 2, self.S, self.R
        )
        self.pairs = dict(LY.region_pairs(self.S, self.R))
        self.scratch = torch.zeros(
            self.scratch_bytes // 4, dtype=torch.int32, device=self.dev
        )
        self.epoch = torch.zeros(LY.EPOCH_WORDS, dtype=torch.int32, device=self.dev)
        self.set_deadline(deadline_s)
        self.ptab = torch.zeros(
            (self.n_layers + 2) * LY.N_PTR, dtype=torch.int64, device=self.dev
        )
        self.h_in = torch.zeros(self.S, HC_DIM, dtype=torch.bfloat16, device=self.dev)
        self.h_out = torch.zeros_like(self.h_in)
        self.timeline = None
        self._keep = []
        if stamps:
            self.timeline = torch.zeros(
                BLOCKS, LY.TL_POINTS, dtype=torch.int64, device=self.dev
            )
            self.set_ptr(self.n_layers, LY.G_TIMELINE, self.timeline)

    # ---- epoch / tags
    def set_deadline(self, seconds: float) -> None:
        ticks = guard.deadline_ticks(seconds)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    @property
    def step(self) -> int:
        return int(self.epoch[0])

    def tag(self, launch_id: int = 0) -> int:
        """The current tag of launch ``launch_id`` (reads the step from the device)."""
        return LY.launch_tag(self.step, launch_id)

    def tag_dev(self, launch_id: int = 0):
        """The tag as a device tensor computed from the epoch word with device ops:
        use it for publishes captured in a CUDA graph."""
        return self.epoch[:1] * LY.LAUNCH_SLOTS + (launch_id + 1)

    def next_step(self) -> None:
        """Move the step on (a device op: a graph replays it)."""
        self.epoch[:1].add_(1)

    def error_words(self) -> list:
        """The guard's (deadline, peer, fault) words: all zero after a clean launch."""
        return [int(self.epoch[i]) for i in guard.ERROR_WORDS]

    # ---- pointer table
    def set_ptr(self, row: int, slot: int, tensor) -> None:
        """Pointer-table ``row`` (a layer, ``n_layers`` = globals), ``slot`` := the
        tensor's address; the tensor is kept alive."""
        self._keep.append(tensor)
        self.ptab[row * LY.N_PTR + slot] = tensor.data_ptr()

    # ---- mailbox regions
    def region(self, layer: int, name: str):
        """The int32 [pairs, 2] view (value word, tag word) of region ``name``."""
        off = self.regions[f"L{layer}.{name}"] // 4
        n = self.pairs[name]
        return self.scratch[off : off + 2 * n].view(n, 2)

    def publish(
        self,
        layer: int,
        name: str,
        values,
        launch_id: int = 0,
        pair0: int = 0,
        tag=None,
    ):
        """Pairs ``pair0`` .. of region ``name`` := ``values`` with the current tag.
        ``values``: bf16 (two elements a pair), float32 or int32 (one a pair), any
        shape (flattened). ``tag``: a device tensor from ``tag_dev`` inside a graph."""
        torch = self.torch
        kind = LY.region_kind(name)
        v = values.to(self.dev).contiguous().reshape(-1)
        if kind == "bf16":
            assert v.dtype == torch.bfloat16 and v.numel() % 2 == 0, (name, v.dtype)
        elif kind == "f32":
            assert v.dtype == torch.float32, (name, v.dtype)
        else:
            assert v.dtype == torch.int32, (name, v.dtype)
        words = v.view(torch.int32)
        reg = self.region(layer, name)[pair0 : pair0 + words.numel()]
        assert reg.shape[0] == words.numel(), (name, pair0, words.numel())
        reg[:, 0] = words
        reg[:, 1] = self.tag(launch_id) if tag is None else tag

    def read(
        self,
        layer: int,
        name: str,
        pairs: int = None,
        launch_id: int = 0,
        pair0: int = 0,
        check: bool = True,
    ):
        """The values of pairs ``pair0`` .. ``pair0 + pairs`` of region ``name`` after
        a launch, as a flat bf16 / float32 / int32 tensor; with ``check`` every tag
        must be the launch's (else AssertionError naming the first stale pair)."""
        torch = self.torch
        reg = self.region(layer, name)
        reg = reg[pair0 : reg.shape[0] if pairs is None else pair0 + pairs]
        if check:
            stale = (reg[:, 1] != self.tag(launch_id)).nonzero()
            assert stale.numel() == 0, (
                f"L{layer}.{name}: {stale.numel()} of {reg.shape[0]} pairs not written "
                f"(first: pair {pair0 + int(stale[0])})"
            )
        words = reg[:, 0].contiguous()
        kind = LY.region_kind(name)
        if kind == "bf16":
            return words.view(torch.bfloat16)
        return words.view(torch.float32) if kind == "f32" else words

    def written(self, layer: int, name: str, launch_id: int = 0):
        """Bool [pairs]: which pairs of region ``name`` carry the launch's tag."""
        return self.region(layer, name)[:, 1] == self.tag(launch_id)

    # ---- launching
    def args(self, launch_id: int = 0) -> tuple:
        return (
            self.h_in.data_ptr(),
            self.h_out.data_ptr(),
            self.ptab.data_ptr(),
            self.scratch.data_ptr(),
            self.epoch.data_ptr(),
            launch_id,
        )

    def run(self, launch, launch_id: int = 0, sync: bool = True) -> None:
        """Launch on the current stream through a ``CompiledFunction`` (the first
        call compiles; calling the ``@flyc.jit`` launcher directly would re-trace
        the kernel on every call)."""
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        _run_compiled(launch, *self.args(launch_id), self.torch.cuda.current_stream())
        if sync:
            self.torch.cuda.synchronize()

    def capture(self, launch, launch_ids=(0,), before=None, after=None):
        """A CUDA graph of [``before()``; the launch once per id; ``after()``; the step
        moved on]. Run the launch eagerly once before capturing (nothing may compile
        inside a capture). ``before`` / ``after``: device-op callables (e.g. publish
        with ``tag_dev``, copy a region out)."""
        torch = self.torch
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if before is not None:
                before()
            for lid in launch_ids:
                self.run(launch, lid, sync=False)
            if after is not None:
                after()
            self.next_step()
        return graph

    def stage_ticks(self, point0: int = TL_ENTER, point1: int = TL_DONE) -> int:
        """Clock ticks (10 ns nominal) from the first CTA's ``point0`` stamp to the
        last CTA's ``point1`` stamp of the last launch (a stamping build)."""
        tl = self.timeline
        return int(tl[:, point1].max() - tl[:, point0].min())
