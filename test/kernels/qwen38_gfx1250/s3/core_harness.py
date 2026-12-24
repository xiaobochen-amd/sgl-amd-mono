# SPDX-License-Identifier: Apache-2.0
"""Single-stage harness of the GDN core (``stages/gdn_core.py``) on B1's ``harness.py``: the build
key, the launch (optionally with producer CTAs that store the inputs during the launch), the pools
in SGLang's layouts, publishing ``ip`` and reading the stage's outputs and state writes."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import global_ptr
from sgl_amd_mono.qwen38_flash_next.gfx1250 import harness
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
    CM_DEV,
    THREADS,
    clock,
    rsrc,
    uniform,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import ConvStrides, MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import gdn_core

L = 4
HV, DV, DK = gdn_core.GDN_HV, gdn_core.GDN_DV, gdn_core.GDN_DK
CONV_DIM = gdn_core.GDN_CONV_DIM
BF16 = torch.bfloat16
GRID = 256
HZ = 99_850_197  # the in-kernel clock
PROD0 = 192  # producer CTAs of a delayed-input launch: [192, 256) (the core's are below for R <= 2)
# timeline points of the stand-in CTAs: a producer CTA issued its last ip store (TL_PROD) and its
# stores were acknowledged (TL_PACK); a consumer CTA's lanes have all seen their og pairs /
# og_amax partials (TL_SEEN)
TL_PROD, TL_SEEN, TL_PACK = 20, 21, 22
# the stage's marks in timeline order, for reports (gdn_core.TL_*; enter / done / stored are the
# harness's: the CTA's first thread started, every wave finished, its stores were acknowledged)
MARKS = [
    ("enter", harness.TL_ENTER),
    ("state", gdn_core.TL_STATE),
    ("polled", gdn_core.TL_POLLED),
    ("conv", gdn_core.TL_CONV),
    ("kq", gdn_core.TL_KQ),
    ("gate", gdn_core.TL_GATE),
    ("B0", gdn_core.TL_B0),
    ("tok0", gdn_core.TL_TOKEN),
    ("tok1", gdn_core.TL_TOKEN + 1),
    ("tok2", gdn_core.TL_TOKEN + 2),
    ("tok3", gdn_core.TL_TOKEN + 3),
    ("B1", gdn_core.TL_B1),
    ("ocomp", gdn_core.TL_OCOMP),
    ("out", gdn_core.TL_OUT),
    ("done", harness.TL_DONE),
    ("stored", harness.TL_STORED),
]


def make_key(R, dedup=True, map_i64=True, og_codes=True):
    """The launch build key of R requests x 4 tokens with the verify scratch strides of SGLang's
    pools: the deduplicated conv window [rows, C, L + 2] (or the dense [rows, L, C, 3]).
    ``og_codes``: ``og`` as FP8 codes where the launch's rows allow it, as the runner builds."""
    if dedup:
        iconv = ConvStrides(step=1, channel=L + 2, window=1, row=CONV_DIM * (L + 2))
    else:
        iconv = ConvStrides(
            step=CONV_DIM * 3, channel=3, window=1, row=L * CONV_DIM * 3
        )
    return MonoBuild(
        plan="gdn",
        nreq=R,
        ntok=L,
        map_i64=map_i64,
        iconv=iconv,
        issm_row=L * HV * DV * DK,
        ssm_bf16=True,
        og_codes=og_codes,
    )


@flyc.jit
def _producer(c, mode):
    """The stand-in for the input projection: the CTAs of the tasks >= PROD0 (placed as the stage) wait ``G_TEST0[0]`` x ``s_sleep 8`` and then
    store the staged ``ip`` value words (``G_TEST1``, int32 [pairs]) into the ``ip`` mailbox as tagged
    pairs, half a wave an instruction (128 B), as the real producer does. The core's CTAs then see
    the pairs arrive while they wait (their state loads overlap the wait, and re-polls happen)."""
    task = c.placed(0, mode)
    if task >= PROD0:
        npairs = c.S * gdn_core.IP_PAIRS
        nthr = (GRID - PROD0) * THREADS
        delay = uniform(
            bo.buffer_load(rsrc(c.gptr(LY.G_TEST0)), 0, vec_width=1, dtype=T.i32)
        )
        i = fx.Int32(0)
        while i < delay:
            rocdl.s_sleep(8)
            i = i + 1
        src = rsrc(c.gptr(LY.G_TEST1), fx.Int64(npairs * 4))
        dst = rsrc(c.mb(0, "ip"), fx.Int64(npairs * 8))
        me = (task - PROD0) * THREADS + c.tid
        for rnd in range_constexpr(-(-npairs // nthr)):
            p = me + rnd * nthr
            w = fx.Int32(bo.buffer_load(src, p, vec_width=1, dtype=T.i32))
            data = fx.Vector.from_elements([w, c.tag], fx.Int32)
            for half in range_constexpr(2):
                live = ((c.lane >> 4) == half) & (p < npairs)
                bo.buffer_store(
                    data,
                    dst,
                    live.select(p * 2, fx.Int32(gdn_core.OOB // 4)),
                    cache_modifier=CM_DEV,
                )
        if const_expr(c.timeline is not None):
            c.barrier()  # every wave of the CTA has issued its stores
            if c.tid == 0:
                at = c.timeline + fx.Int64(c.bid * (LY.TL_POINTS * 8) + TL_PROD * 8)
                fx.generic_store(global_ptr(at, 2), clock())
            harness.wait_stores()
            c.barrier()  # ... and they were acknowledged
            if c.tid == 0:
                at = c.timeline + fx.Int64(c.bid * (LY.TL_POINTS * 8) + TL_PACK * 8)
                fx.generic_store(global_ptr(at, 2), clock())


@flyc.jit
def _consumer(c, mode):
    """The stand-in for the stage's consumers: the lanes of the tasks >= PROD0 poll the og pairs
    (2 a lane) and the og_amax partials (1 a lane) of the whole batch, one lane each, as the out
    projection will; TL_SEEN once every lane of the CTA has seen its pairs."""
    task = c.placed(0, mode)
    if task >= PROD0:
        g = (task - PROD0) * THREADS + c.tid
        n_og, n_am = c.S * gdn_core.OG_PAIRS, c.S * gdn_core.CORE_TASKS
        if const_expr(LY.og_codes(c.key)):  # the codes and the scales behind them
            n_og, n_am = c.S * LY.OG_CODES + c.S, c.S * HV
        assert n_og <= 2 * (GRID - PROD0) * THREADS, c.S
        c.poll(
            [
                (c.mb(0, "og"), 2 * g, 2, 2 * g < n_og),  # (n_og is even)
                (c.mb(0, "og_amax"), g, 1, g < n_am),
            ]
        )
        c.barrier()
        if const_expr(c.timeline is not None):
            if c.tid == 0:
                at = c.timeline + fx.Int64(c.bid * (LY.TL_POINTS * 8) + TL_SEEN * 8)
                fx.generic_store(global_ptr(at, 2), clock())


def _body(producer, mode):
    def body(c):
        if producer:
            _producer(c, mode)
            c.fresh()
        gdn_core.stage_core(c, 0, 0, mode)
        if producer:
            c.fresh()
            _consumer(c, mode)

    # the harness traces a "<lambda>" as it is (a named function would be made @flyc.jit, and
    # the Python ``if`` above is not a traced one)
    body.__name__ = "<lambda>"
    return body


_launches = {}


def core_launch(key, stamps=False, producer=False, variant="", mode="bid"):
    """The (cached) single-stage launch of ``stage_core`` for ``key``. ``producer``: the inputs
    arrive during the launch (``_producer``) instead of being published before it, and the
    outputs are polled during it (``_consumer``). ``variant``: a name for a build with other
    module options of the stage (measurements). ``mode``: the stage's placement (``c.placed``)."""
    k = (key, stamps, producer, variant, mode)
    if k not in _launches:
        assert not producer or gdn_core.core_ctas(key.nreq) <= PROD0, key.nreq
        _launches[k] = harness.build_stage_kernel(
            key,
            _body(producer, mode),
            name=f"s3core_d{key.iconv.channel}m{int(key.map_i64)}p{int(producer)}{mode}{variant}",
            prologue=True,
            stop=False,
            stamps=stamps,
        )
    return _launches[k]


class CoreCase:
    """One stage launch's buffers: the weights and pools (SGLang's layouts), the host, and the
    request -> mamba slot tables."""

    def __init__(self, key, c, spec_rows=9, stamps=False, deadline_s=5.0, mode="bid"):
        """``c``: a case of ``prove_ref.make_case`` (ip, weights, pools, cache_indices); ``mode``:
        the launch's placement (which timeline rows are the stage's)."""
        self.key, self.c, self.mode = key, c, mode
        R, dev = key.nreq, c["ip"].device
        self.host = h = harness.StageHost(key, deadline_s=deadline_s, stamps=stamps)
        self.S = h.S
        self.conv_pool = c["conv_pool"].clone()
        self.ssm_pool = c["ssm_pool"].clone()
        self.issm = torch.full((spec_rows, L, HV, DV, DK), 7.0, dtype=BF16, device=dev)
        dedup = key.iconv.channel == L + 2
        self.icw = torch.full(
            (spec_rows, CONV_DIM, L + 2) if dedup else (spec_rows, L, CONV_DIM, 3),
            7.0,
            dtype=BF16,
            device=dev,
        )
        # request pool index of batch row r, the request -> mamba slot map, the rows' positions
        self.req = torch.arange(3, 3 + R, dtype=torch.int64, device=dev)
        mtype = torch.int64 if key.map_i64 else torch.int32
        self.mamba_map = torch.zeros(64, dtype=mtype, device=dev)
        self.mamba_map[self.req] = c["cache_indices"].to(mtype)
        self.pos = torch.zeros(3 * self.S + 8, dtype=torch.int64, device=dev)
        g = h.n_layers
        h.set_ptr(0, LY.P_CONV_W, c["conv_w"])
        h.set_ptr(0, LY.P_NEG_A, c["a_log"])
        h.set_ptr(0, LY.P_DT_BIAS, c["dt_bias"])
        h.set_ptr(0, LY.P_NORM_W, c["norm_w"])
        h.set_ptr(0, LY.P_CONV_STATE, self.conv_pool)
        h.set_ptr(0, LY.P_SSM_STATE, self.ssm_pool)
        h.set_ptr(0, LY.P_ISSM, self.issm)
        h.set_ptr(0, LY.P_ICONV, self.icw)
        h.set_ptr(g, LY.G_POS, self.pos)
        h.set_ptr(g, LY.G_REQ, self.req)
        h.set_ptr(g, LY.G_MAMBA_MAP, self.mamba_map)

    # ---- inputs
    def publish(self):
        self.host.publish(0, "ip", self.c["ip"])

    def stage_inputs(self, delay=40):
        """Delayed-input launches: stage ``ip`` for the producer CTAs (``delay`` x
        ``s_sleep 8``) and clear the mailbox, so nothing is current before they store."""
        h = self.host
        self._staged = self.c["ip"].contiguous().view(torch.int32).reshape(-1).clone()
        self._delay = torch.tensor(
            [delay], dtype=torch.int32, device=self._staged.device
        )
        h.set_ptr(h.n_layers, LY.G_TEST0, self._delay)
        h.set_ptr(h.n_layers, LY.G_TEST1, self._staged)
        h.region(0, "ip").zero_()

    def set_inputs(self, c, delayed=False):
        """New inputs (same weights and pools) for the next launch / replay, in place."""
        self.c = dict(self.c, ip=c["ip"])
        if delayed:
            self._staged.copy_(c["ip"].contiguous().view(torch.int32).reshape(-1))
        else:
            self.publish()

    def reset_outputs(self):
        """Forget the previous launch's outputs and scratch writes."""
        for name in ("og", "og_amax"):
            self.host.region(0, name).zero_()
        self.issm.fill_(7.0)
        self.icw.fill_(7.0)

    # ---- outputs
    def outputs(self, step=None):
        """The stage's outputs as tensors; ``tags``: every pair carries the tag of ``step`` (default:
        the current step). With FP8 codes (``layout.og_codes``) ``og`` is the code words int32
        [S, 1536], ``og_scale`` the rows' scales and ``og_amax`` the heads' maxima [S, 48]."""
        h, S, R = self.host, self.S, self.key.nreq
        tag = LY.launch_tag(h.step if step is None else step, 0)
        n = S * gdn_core.CORE_TASKS
        og, am = h.region(0, "og"), h.region(0, "og_amax")[:n]
        assert og.shape[0] == S * gdn_core.OG_PAIRS, og.shape
        codes, scale = LY.og_codes(self.key), {}
        if codes:
            at = S * LY.OG_CODES
            assert bool((og[at + S :, 1] != tag).all()), "a pair past the scales"
            og, am = og[: at + S], am[: S * HV]
            scale["og_scale"] = og[at:, 0].contiguous().view(torch.float32)
        win = self.icw[:R]
        if win.dim() == 4:  # dense [R, L, C, 3] -> the deduplicated row [R, C, L + 2]
            win = torch.cat([win[:, 0], win[:, 1:, :, 2].permute(0, 2, 1)], dim=-1)
        return {
            "og": og[:at, 0].contiguous().reshape(S, -1)
            if codes
            else og[:, 0].contiguous().view(BF16).reshape(S, -1),
            **scale,
            "og_amax": am[:, 0].contiguous().view(torch.float32).reshape(S, -1),
            "snap": self.issm[:R],
            "win": win,
            "tags": all(bool((x[:, 1] == tag).all()) for x in (og, am)),
        }

    def untouched(self):
        """The committed pools and the scratch rows past the batch are as before the launch."""
        R = self.key.nreq
        return (
            torch.equal(self.conv_pool, self.c["conv_pool"])
            and torch.equal(self.ssm_pool, self.c["ssm_pool"])
            and bool((self.issm[R:].float() == 7.0).all())
            and bool((self.icw[R:].float() == 7.0).all())
        )

    # ---- timeline
    def timeline_us(self, producer):
        """{mark: us [core CTAs]} after the last input store (``producer``) or the first entry;
        with ``producer`` also ``seen`` [consumer CTAs]: every lane saw its outputs, and ``ipack``
        [producer CTAs]: the input stores were acknowledged."""
        n = gdn_core.core_ctas(self.key.nreq)
        tl = self.host.timeline.cpu().double()
        core = [LY.task_cta(k, 0, self.mode) for k in range(n)]
        prod = [LY.task_cta(k, 0, self.mode) for k in range(PROD0, GRID)]
        ref = tl[prod, TL_PROD].max() if producer else tl[:, harness.TL_ENTER].min()
        out = {nm: (tl[core, p] - ref) * (1e6 / HZ) for nm, p in MARKS}
        if producer:
            out["seen"] = (tl[prod, TL_SEEN] - ref) * (1e6 / HZ)
            out["ipack"] = (tl[prod, TL_PACK] - ref) * (1e6 / HZ)
        return out
