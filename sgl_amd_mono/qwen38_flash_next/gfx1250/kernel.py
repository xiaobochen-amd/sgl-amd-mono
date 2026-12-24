# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008
"""Qwen3.8-Flash-Next (SGLang's Qwen4-Exp) monokernel on gfx1250: the decoder stack of
a speculative verify (and the MTP draft) of R requests x L tokens.

One persistent launch of 256 CTAs x 512 threads runs whole decoder layers (3 GDN +
1 QSA per launch, 13 launches a verify; ``runner.launch_plans``)::

    [prelude: embedding + n-gram history]  [PLE of layer 1]  [MTP input fusion]
    per layer: mix a -> GDN (in_proj -> conv + gated delta rule) | QSA (proj -> prep
      -> scores -> select -> merge select -> attention -> merge) -> out_proj + combine
      -> mix m -> router -> gate / up -> down (+ the shared expert) + combine
    [final mix: the model-level hyper-connection mixer]

R requests x L tokens = S rows (compile-time; row t = request t // L, step t % L).
The stages are ``stages/*.py``, one contract each in its module docstring; this
module is their order, their residual-stream sources and their placement.

Every stage is a list of tasks and every CTA walks the stages in order. There is no
grid-wide barrier: a dependency only points to an earlier stage and all CTAs are
co-resident, so every wait makes progress. Stages hand values over through tagged
pairs (``layout.launch_tag``) in a global scratch buffer; every wait runs under the
guard (``common/guard.py``): past its deadline it stops the launch, so no step runs
on with words that never arrived.
"""

from typing import NamedTuple, Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr.typing import Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import uniform
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple

from . import layout as LY
from .base import make_ctx
from .config import MonoBuild
from .stages.gdn_core import stage_core, units_per_cta
from .stages.mix import (
    UP_TASKS,
    MixPlace,
    down_tasks,
    down_tiles,
    mix_ahead,
    stage_mix,
)
from .stages.moe_down import stage_down
from .stages.moe_gu import stage_gate_up
from .stages.moe_route import stage_router
from .stages.mtp import stage_mtp_fusion
from .stages.ple import stage_ple_apply, stage_ple_proj
from .stages.prelude import stage_prelude
from .stages.proj import out_proj_base, stage_in_proj, stage_out_proj, stage_qsa_proj
from .stages.qsa_attn import stage_qsa_attn, stage_qsa_merge
from .stages.qsa_index import (
    stage_qsa_capture_mtp,
    stage_qsa_merge_select,
    stage_qsa_scores,
    stage_qsa_select,
)
from .stages.qsa_prep import PLACE as PREP_PLACE
from .stages.qsa_prep import PrepPlace, stage_qsa_prep

SOURCES = kernel_sources(__name__)


class LaunchPlace(NamedTuple):
    """Where the stages of a layer run (results do not depend on it)."""

    mix_a: MixPlace  # the attention site's mixer tasks (die-ordered slots)
    mix_m: MixPlace  # the MoE site's
    in_proj: str  # the in_proj tiles a die computes (``stage_in_proj(place=)``)
    core: int  # base of the GDN core's tasks, and its placement mode
    core_mode: str
    out: int  # die slot base of the 160 out_proj tiles ("spread")
    router: int  # die slot of the first of the 33 router tiles ("die")
    prep: PrepPlace
    ip_late: Optional[tuple] = None  # in_proj's late CTAs (``stage_in_proj(late=)``)


# ``over`` entries that are no placement: ("code", KB) for ``prefetch_code`` (0: none),
# ("inner", mark) for the stage whose own marks (points 3 ..) a stamping build takes
# instead of the launch's marks from ``stamps + 3`` on
MEASURES = ("code", "inner")
# KB of code a stage asks for when it starts (``prefetch_code``): the stages have 5 .. 35 KB,
# the instruction cache 64
CODE_AHEAD = 32


def launch_place(kind: str, S: int, R: int, over: tuple = ()) -> LaunchPlace:
    """The placement of a layer of ``kind`` in a launch of S rows of R requests.
    ``over``: ((field, value), ..), or ((kind, field, value), ..) for the layers of one
    kind: a measurement's changes to it.

    The GDN core's units alternate between the dies as in_proj's "hv" places their inputs, and
    out_proj takes the top slots of the dies, past the core's CTAs where a die has room for
    both. The MoE mixer's down tasks sit on the CTAs of die 0 that out_proj leaves idle, with
    as many row tiles each as that takes: their weights are there when the streams arrive
    (the default placement if they do not fit). At 9 .. 16 rows die 1 does the same for half
    of the rows: out_proj leaves as many of its CTAs idle. The attention mixer stays on one
    die: in_proj's late CTAs, below, are of one die, and with twice as many it would not fit.
    The router's tiles follow the MoE mixer's up tasks: CTAs without a mixer task ask for
    their router weights while the mixer runs, one with an up task would ask only after it.
    The attention mixer keeps the default. Its up tasks publish the last of in_proj's input:
    their CTAs enter it late, with no weights in flight, and take one tile each. The QSA
    prep's index tasks and q / k / v tasks sit on the top slots of the dies, which take no
    index-scoring item (``qsa_index.IndexPlace``), below
    its select tasks."""
    out_die = LY.OUT_RG // LY.DIES  # out_proj tiles a die
    idle = LY.DIE_CTAS - out_die
    out = out_proj_base(kind)
    tiles = down_tiles(S, idle)
    past = (out + out_die) % LY.DIE_CTAS  # the first CTA behind the out_proj tiles
    mix_m, router = MixPlace(0), 0
    if tiles:
        # (up to 8 rows a second read of the weights was not measured)
        dies = LY.DIES if 8 < S <= 16 and S % LY.DIES == 0 else 1
        mix_m, router = MixPlace(past, out, tiles, dies), out + UP_TASKS
    # the attention mixer's up tasks, behind its down tasks: one in_proj tile each
    late = (down_tasks(), UP_TASKS, 1)
    place = LaunchPlace(
        mix_a=MixPlace(0),
        mix_m=mix_m,
        in_proj="hv",
        core=0,
        core_mode="spread" if units_per_cta(R) == 1 else "bid",
        out=out,
        router=router,
        prep=PrepPlace(idx_base=224, qkv_base=104) if S <= 4 else PREP_PLACE,
        ip_late=(0, (late,)),
    )
    own = [o for o in over if o[0] not in MEASURES and (len(o) == 2 or o[0] == kind)]
    return place._replace(**{o[-2]: o[-1] for o in own})


def enable_scalar_prefetch() -> None:
    """MODE.SCALAR_PREFETCH_EN := 1 for the wave: without it ``s_prefetch_*`` are no-ops
    (ISA manual, 8.5), and nothing sets it for a compute kernel."""
    llvm.inline_asm(
        None, [], "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1", "", has_side_effects=True
    )  # fmt: skip


def pad_code(kb: int) -> None:
    """``kb`` KB of ``s_code_end`` words, jumped over: emitted last in the kernel, they keep a
    code prefetch of the last stages inside the code object (one past it faults)."""
    # an instruction a line: LLVM sizes the branches that cross it by its lines
    words = "s_code_end\n" * (kb * 256)
    llvm.inline_asm(None, [], f"s_branch 77f\n{words}77:", "", has_side_effects=True)


def prefetch_code(c, kb: int) -> None:
    """Ask for the next ``kb`` KB of the launch's code (at most 64, the WGP's instruction
    cache): wave w requests the 4 KB from 4 w KB past here on. The layers are unrolled (about
    100 KB of code each) and a stage's code runs once a launch, so without this every CTA pays
    its instruction misses one after another."""
    off = uniform(fx.min(c.wave, fx.Int32(kb // 4 - 1))) * 4096
    llvm.inline_asm(
        None,
        [fx.Int32(off).ir_value()],
        "s_wait_xcnt 0\n\ts_getpc_b64 vcc\n\ts_add_co_u32 vcc_lo, vcc_lo, $0\n\t"
        "s_add_co_ci_u32 vcc_hi, vcc_hi, 0\n\ts_prefetch_inst vcc, 0, null, 31",
        "s,~{vcc},~{scc}",
        has_side_effects=True,
    )


def reuses_mtp_indices(key: MonoBuild) -> bool:
    """An MTP draft decode attends the draft extend's captured selection: no indexer."""
    return key.mtp_index_stride != 0 and key.ntok == 1


def _streams(c, layer: int, h: str, ssq: str, parts: int = LY.NPART) -> tuple:
    """A residual-stream source of this launch's mailboxes."""
    return ("mb", c.mb(layer, h), "mb", c.mb(layer, ssq), parts)


def launch_steps(c, key: MonoBuild, over: tuple = ()):
    """The stages of the launch in order: (name, stage, args, keywords), each run as
    ``stage(c, *args, **keywords)`` with a ``c.fresh()`` after it. (A step's pointers
    are taken when the step is drawn, right before it runs.) A fifth entry (function,
    args, keywords), if any, runs in front of the stage: the CTAs of a coming mixer site
    ask for its weights (``mix_ahead``)."""
    S, R = c.S, c.R
    layers = key.layers
    n = len(layers)
    reuse = reuses_mtp_indices(key)

    yield "tables", type(c).load_tables, (), {}

    # ---- the residual streams that enter layer 0 of the launch
    if key.first_src == "global":
        src = ("global", c.h_in, "global", c.gptr(LY.G_HIN_SSQ), LY.NPART)
    elif key.first_src == "mtp":
        yield "mtp_fusion", stage_mtp_fusion, (), {}
        src = _streams(c, 0, "mtp_h", "mtp_ssq")
    else:
        src = ("embed", c.gptr(LY.G_EMBED_W))
    if key.prelude:
        yield "prelude", stage_prelude, (), {}
    if key.ple_first:
        yield "ple_proj", stage_ple_proj, (0,), {}
        yield "ple_apply", stage_ple_apply, (0, src), {}
        src = _streams(c, 0, "ple_h", "ple_ssq", LY.PLE_PARTS)

    for li, kind in enumerate(layers):
        at = launch_place(kind, S, R, over)
        site = (LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, LY.P_HCA_INJ)
        yield f"{li}.mix_a", stage_mix, (li, "a", src, *site), at.mix_a._asdict()
        weights = (LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ)
        ask_m = (mix_ahead, (li, "up", *weights), at.mix_m._asdict())
        if kind == "gdn":
            yield (
                f"{li}.in_proj",
                stage_in_proj,
                (li,),
                {"place": at.in_proj, "late": at.ip_late},
            )
            core = {"base": at.core, "mode": at.core_mode}
            yield f"{li}.core", stage_core, (li,), core, ask_m
        else:
            index = {"index": not reuse}
            yield f"{li}.qsa_proj", stage_qsa_proj, (li,), index
            yield f"{li}.prep", stage_qsa_prep, (li,), {"place": at.prep, **index}
            if not reuse:
                yield f"{li}.scores", stage_qsa_scores, (li,), {}
                yield f"{li}.select", stage_qsa_select, (li,), {}
                yield f"{li}.merge_select", stage_qsa_merge_select, (li,), {}
                if key.mtp_index_stride:
                    yield f"{li}.capture", stage_qsa_capture_mtp, (li,), {}
            yield f"{li}.attn", stage_qsa_attn, (li,), {}
            yield f"{li}.merge", stage_qsa_merge, (li,), {}, ask_m
        yield f"{li}.out_proj", stage_out_proj, (li, src, kind), {"base": at.out}
        h1 = _streams(c, li, "h1", "h1ssq")
        site = (LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ)
        yield f"{li}.mix_m", stage_mix, (li, "m", h1, *site), at.mix_m._asdict()
        yield f"{li}.router", stage_router, (li, at.router), {}
        ask_a = ()  # the site after this layer: the next layer's, or the final mixer
        weights = (LY.P_HCA_DOWN, LY.P_HCA_UP)
        if li + 1 < n:
            place = launch_place(layers[li + 1], S, R, over).mix_a._asdict()
            ask_a = ((mix_ahead, (li + 1, "down", *weights, LY.P_HCA_INJ), place),)
        elif key.final_mix:
            ask_a = ((mix_ahead, (n + 1, "down", *weights), at.mix_a._asdict()),)
        yield f"{li}.gate_up", stage_gate_up, (li,), {}, *ask_a
        yield f"{li}.down", stage_down, (li, h1, li == n - 1), {}
        src = _streams(c, li, "h2", "h2ssq")

    if key.final_mix:
        # the model-level mixer (no combine): its weights are pointer row n + 1
        site = (LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, None)
        place = launch_place(layers[-1], S, R, over).mix_a._asdict()
        x_out = {"x_out": c.gptr(LY.G_FIN_OUT), **place}
        yield "final", stage_mix, (n + 1, "a", src, *site), x_out


def launch_marks(key: MonoBuild) -> list:
    """The names of a build's timeline marks, in order: the steps' names (a mark is
    taken before its step) and "end"."""

    class _Names:  # the context's calls the program makes, without a kernel
        S, R, h_in = key.rows, key.nreq, 0
        load_tables = mb = gptr = staticmethod(lambda *_: 0)

    return [name for name, *_ in launch_steps(_Names(), key)] + ["end"]


def build_qwen38_flash_next_kernel(
    key: MonoBuild, stamps: Optional[int] = None, over: tuple = ()
):
    """Return the ``@flyc.jit`` launcher of one launch (``MonoBuild``): the layers of
    ``key.plan`` for R = ``key.nreq`` requests x L = ``key.ntok`` tokens. The pointer
    table has one row per layer plus a global row (and the final mixer's row after it
    in a ``final_mix`` launch).

    The launcher takes (h_in, h_out, ptab, scratch, epoch, launch_id). With
    ``key.mtp_args`` h_in is the address of the hidden states and launch_id that of the
    token ids.

    ``stamps`` (measurements; None in serving): thread 0 of every CTA stores the 100 MHz
    clock at marks ``stamps .. stamps + TL_POINTS - 1`` of ``launch_marks(key)`` into
    row ``bid`` of the G_TIMELINE buffer. ``over`` (measurements): changes to the
    placement (``launch_place``)."""
    assert not key.block_fp8, "the gfx1250 launches read the Quark MXFP4 checkpoint"
    keyed = (key_tuple(key, SOURCES), stamps, over)
    LY.check_target()
    name = kernel_symbol(
        "qwen38_flash_next",
        s=key.rows,
        r=key.nreq,
        p="".join(k[0] for k in key.layers),
        k={"global": "g", "embed": "e", "mtp": "m"}[key.first_src]
        + ("p" if key.ple_first else "")
        + ("f" if key.final_mix else ""),
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def qwen38_flash_next_kernel(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int64,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
                stop=True,
            )
        ):
            c = make_ctx(key, h_in, h_out, ptab, scratch, epoch, launch_id)
            measure = dict(o for o in over if o[0] in MEASURES)
            mark = _marker(c, stamps, 3 if "inner" in measure else LY.TL_POINTS)
            code_kb = measure.get("code", CODE_AHEAD)
            if const_expr(code_kb):
                enable_scalar_prefetch()
            for step, stage, args, kw, *ahead in launch_steps(c, key, over):
                mark(step)
                if const_expr(code_kb):
                    prefetch_code(c, code_kb)
                for ask, ask_args, ask_kw in ahead:
                    ask(c, *ask_args, **ask_kw)
                inner = step == measure.get("inner")
                c.timeline = c.gptr(LY.G_TIMELINE) if inner else None
                stage(c, *args, **kw)
                # the stages alias one LDS work area: no wave enters a stage while another
                # wave of its CTA still reads the area for the stage before. (It costs no
                # time: idle waves that ran ahead polled against the ones at work.)
                c.barrier()
                c.timeline = None
                c.fresh()
            if const_expr(key.steps == "own_end"):
                c.end_step()  # behind the last stage's barrier
            mark("end")
        if const_expr(code_kb):
            pad_code(code_kb + 4)

    @flyc.jit
    def launch(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        qwen38_flash_next_kernel(h_in, h_out, ptab, scratch, epoch, launch_id).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


def _marker(c, first: Optional[int], points: int = LY.TL_POINTS):
    """``mark(name)`` of a build: nothing, or a clock stamp at the program's marks from
    ``first`` on (the stages' own inner marks stay off: they cost what they measure)."""
    if first is None:
        return lambda name: None
    at = {"i": 0, "tl": c.gptr(LY.G_TIMELINE)}

    def mark(name):
        k = at["i"] - first
        at["i"] += 1
        if 0 <= k < points:
            c.timeline = at["tl"]
            c.stamp(k)
            c.timeline = None

    return mark
