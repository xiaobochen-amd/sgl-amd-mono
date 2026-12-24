# SPDX-License-Identifier: Apache-2.0
"""S8 stage launches for the kernel tests: ``stage_qsa_attn`` + ``stage_qsa_merge`` in the
stage harness, with optional timeline stamps and a "go" gate that holds every CTA after
its pre-staging until CTA 0 publishes a pair (so a timing run sees the stages as a launch
does: the q / kvnew inputs long there, the selection arriving last)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from sgl_amd_mono.common.ops import clock
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

RTT_STRIDE = (
    262144 + 64
)  # req_to_token row (int32 elements): SGLang's max context + a page
GO_PAIR = 0  # pair of the (otherwise unused) "ilog" region the go gate polls
GO_DELAY_TICKS = 3000  # 30 us after entry: every CTA has staged q / kvnew by then
MTP_STRIDE = 2055  # SGLang's shared draft selection row: 2051 frozen entries + 4 drafted positions
TL_GO_PUT = 7  # CTA 0's stamp when it publishes the go pair
# who polls the go pair: one thread a CTA ("cta"), one lane a wave ("wave") or every lane ("all"). Every
# wave that polls one cache line slows its release
GO_POLLERS = "cta"


def key(R: int, L: int = 4, **kw) -> MonoBuild:
    return MonoBuild(
        plan="qsa",
        nreq=R,
        ntok=L,
        rtt_stride=RTT_STRIDE,
        seq_p0=True,
        map_i64=True,
        **kw,
    )


@flyc.jit
def _go(c):
    """CTA 0 publishes the go pair GO_DELAY_TICKS after its own pre-staging; every CTA
    waits for it (a hand-off as the selection's)."""
    ilog = c.mb(0, "ilog")
    if c.bid == 0:
        if c.tid == 0:
            t0 = clock()
            now = clock()
            while fx.Int32(now - t0) < GO_DELAY_TICKS:
                now = clock()
            c.stamp(TL_GO_PUT)
            c.put(ilog, GO_PAIR, fx.Int32(1), split=False)
    if const_expr(GO_POLLERS == "cta"):
        if c.tid == 0:
            c.poll([(ilog, GO_PAIR, 1)])
    elif const_expr(GO_POLLERS == "wave"):
        if c.lane == 0:
            c.poll([(ilog, GO_PAIR, 1)])
    else:
        c.poll([(ilog, GO_PAIR, 1)])
    c.barrier()


TL_W2 = 24  # the second stamping thread's points: TL_ATT / TL_MRG + TL_W2 + k (wave 7 / wave 15, lane 0)


@flyc.jit
def _stamp2(c, point, tid_sel):
    """``c.stamp`` from another thread (a wave that is not wave 0)."""
    if c.tid == tid_sel:
        at = c.timeline + fx.Int64(c.bid * (LY.TL_POINTS * 8) + point * 8)
        ptr = fx.inttoptr(fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at)
        fx.generic_store(ptr, clock())


def build(
    R: int,
    L: int = 4,
    stamps: bool = False,
    go: bool = False,
    which: str = "both",
    stop: bool = True,
    reuse: bool = False,
    detail: bool = False,
    fused=None,
    kv_fp8: bool = False,
    og_codes: bool = False,
):
    """The launcher of [attn][merge] (``which``: "both" | "attn" | "merge") on layer 0. ``reuse``: a
    draft decode launch (L = 1) that reuses SGLang's shared MTP selection instead of ``sel``.
    ``kv_fp8``: on an FP8 K / V pool. ``og_codes``: ``og`` as FP8 codes (``layout.og_codes``). ``fused``: force the fused tasks (S > 4's default) on or off; one stage alone is never fused.
    ``stamps``: the stages' end points only (a clock read costs time when every CTA reads at
    once, and a barrier waits for the stamping wave); ``detail``: every hook point, from two waves."""
    kw = dict(mtp_index_stride=MTP_STRIDE, first_src="mtp") if reuse else {}
    kw["kv_fp8"], kw["og_codes"] = kv_fp8, og_codes
    fz = which == "both" and (R * L > 4 if fused is None else bool(fused))

    @flyc.jit
    def hook_attn(c, k):
        if const_expr(go and k == 0):
            _go(c)
        if const_expr(stamps and (detail or k == 1)):
            c.stamp(QA.TL_ATT + k)
            if const_expr(detail):
                _stamp2(c, QA.TL_ATT + TL_W2 + k, 7 * 32)

    @flyc.jit
    def hook_merge(c, k):
        # S > 4 or fused: every CTA has passed the gate in its score task
        if const_expr(go and k == 0 and not fz and (R * L <= 4 or which == "merge")):
            _go(c)
        if const_expr(stamps and (detail or k == 4)):
            c.stamp(QA.TL_MRG + k)
            if const_expr(detail and k <= 6):
                _stamp2(c, QA.TL_MRG + TL_W2 + k, 15 * 32)

    use_hook = go or stamps

    @flyc.jit
    def body(c):
        if const_expr(which in ("both", "attn")):
            QA.stage_qsa_attn(
                c,
                0,
                hook_attn if use_hook else None,
                hook_merge if use_hook else None,
                fused=fz,
            )
            c.fresh()
        if const_expr(which in ("both", "merge")):
            QA.stage_qsa_merge(c, 0, hook_merge if use_hook else None, fused=fz)

    name = (
        f"s8_{which}"
        + (f"_go{GO_POLLERS}" if go else "")
        + ("_st" if stamps else "")
        + ("d" if detail else "")
        + ("" if fused is None else f"_fz{int(fz)}")
    )
    return build_stage_kernel(
        key(R, L, **kw),
        body,
        name=name + ("_re" if reuse else ""),
        prologue=True,
        stop=stop,
        stamps=stamps,
    )
