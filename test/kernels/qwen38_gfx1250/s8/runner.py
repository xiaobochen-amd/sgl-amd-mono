# SPDX-License-Identifier: Apache-2.0
"""S8 host glue for the kernel tests: bind a fixture to the stage harness, publish the
stages' inputs, launch (eager or from a CUDA graph), read and check ``og`` / ``og_amax``."""

import torch
from s8 import build as B
from s8 import fixture as F

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

# The stated tolerance. A bf16 rounding is off by at most half an ulp = 2^-8 relative. With
# A = sum p |v| / sum p (the softmax-weighted mean of |v|, >= |o|):
#   p rounded to bf16 before P V (as SGLang does)        |d o|  <= 2^-8 A
#   o rounded to bf16 (SGLang's attention output)        |d o|  <= 2^-8 |o| <= 2^-8 A
#   bf16(o) * sigmoid(gate) rounded to bf16 (the gate)   |d og| <= 2^-8 |og|
# and the fp32 sums (WMMA scores, exp2, the merge, the division) add < 2e-4 relative, so
#   |og - og_exact| <= TOL_K * sigmoid(gate) * A,  TOL_K = 3 * 2^-8 + 2e-4.
# SGLang's own output obeys the same bound (it rounds at the same three places, with its
# tile's running max instead of the chunk max): kernel and SGLang differ by at most twice it.
TOL_K = 3 * 2.0**-8 * 1.01 + 2e-4
TOL_ABS = 1e-30
# against the chunked reference (the same p rounding): fp32 sum order can move o across a
# bf16 rounding boundary (a whole ulp, 2^-7), and then the product across another
TIGHT_K = 2 * 2.0**-7 * 1.01 + 2e-4
TIGHT_BITWISE = 0.97  # of the outputs are the chunked reference's bits


class Bound:
    """A fixture on the stage harness: the pointer table, the device images of the
    mailbox inputs (rewritten in place between launches) and the publish / read steps."""

    def __init__(self, cs, stamps=False, deadline_s=20.0, og_codes=False):
        self.cs, dev = cs, cs.dev
        self.reuse = cs.mode == "list"
        kw = dict(mtp_index_stride=B.MTP_STRIDE, first_src="mtp") if self.reuse else {}
        kw["kv_fp8"], kw["og_codes"] = cs.kv_fp8, og_codes
        self.host = host = StageHost(
            B.key(cs.R, cs.L, **kw), deadline_s=deadline_s, stamps=stamps
        )
        g = host.n_layers
        host.set_ptr(0, LY.P_KBUF, cs.kbuf)
        host.set_ptr(0, LY.P_VBUF, cs.vbuf)
        host.set_ptr(g, LY.G_RTT, cs.rtt)
        self.pos = torch.zeros(3 * cs.S + 8, dtype=torch.int64, device=dev)
        self.pos[: cs.S] = cs.pos.to(dev)
        host.set_ptr(g, LY.G_POS, self.pos)
        host.set_ptr(g, LY.G_REQ, cs.reqs.to(torch.int64).to(dev))
        host.set_ptr(g, LY.G_SEQ, cs.p0.to(torch.int64).to(dev))
        host.set_ptr(g, LY.G_MAMBA_MAP, torch.zeros(64, dtype=torch.int64, device=dev))
        self.q = cs.q.reshape(-1).to(dev)
        self.kvnew = F.kvnew_image(cs).reshape(-1).to(dev)
        self.qp = F.qp_image(cs).reshape(-1).to(dev)
        if self.reuse:
            host.set_ptr(g, LY.G_MTP_INDICES, cs.mtp_idx)
            host.set_ptr(g, LY.G_MTP_CAPTURED_LEN, cs.mtp_cap)
            host.set_ptr(
                g, LY.G_INPUT_IDS, torch.zeros(cs.S + 8, dtype=torch.int64, device=dev)
            )
        else:
            img, wr = F.sel_image(cs)
            self.sel = img.reshape(-1).to(dev)
            self.sel_stale = (~wr.reshape(-1)).nonzero().reshape(-1).to(dev)
        self.og = torch.zeros(cs.S * QA.QH * QA.HD, dtype=torch.bfloat16, device=dev)
        self.og_tags = torch.zeros(
            cs.S * QA.QH * QA.HD // 2, dtype=torch.int32, device=dev
        )
        self.amax = torch.zeros(cs.S * QA.OG_AMAX_PARTS, device=dev)
        self.amax_tags = torch.zeros(
            cs.S * QA.OG_AMAX_PARTS, dtype=torch.int32, device=dev
        )

    def publish(self, tag=None):
        """The inputs with the current tag (``tag``: ``host.tag_dev()`` inside a graph). The
        selection pairs the select stage does not write (slots past the count) stay stale."""
        h = self.host
        h.publish(0, "q", self.q, tag=tag)
        h.publish(0, "kvnew", self.kvnew, tag=tag)
        h.publish(0, "qp", self.qp, tag=tag)
        if not self.reuse:
            h.publish(0, "sel", self.sel, tag=tag)
            h.region(0, "sel")[:, 1].index_fill_(0, self.sel_stale, 0)

    def collect(self):
        """Copy og / og_amax and their tags out (device ops: a graph replays them)."""
        h, n = self.host, self.amax.numel()
        og = h.region(0, "og")
        self.og.view(torch.int32).copy_(og[:, 0])
        self.og_tags.copy_(og[:, 1])
        am = h.region(0, "og_amax")
        self.amax.view(torch.int32).copy_(am[:n, 0])
        self.amax_tags.copy_(am[:n, 1])

    def run(self, launch):
        """One eager step: publish, launch, collect; the step moves on."""
        self.publish()
        tag = self.host.tag()
        self.host.run(launch)
        self.collect()
        self.host.next_step()
        return tag

    def codes(self, tag):
        """What a launch with ``layout.og_codes`` left in ``og``: (code words int32 [S, 1536],
        scales [S]) on the CPU; exactly those pairs must carry ``tag``."""
        S, n = self.cs.S, self.cs.S * LY.OG_CODES
        assert LY.og_codes(self.host.key), self.host.key
        assert self.host.error_words() == [0, 0, 0], self.host.error_words()
        fresh = self.og_tags == tag
        assert bool(fresh[: n + S].all()), "og: codes or scales not written"
        assert not bool(fresh[n + S :].any()), "og: a pair past the scales"
        w = self.og.view(torch.int32)[: n + S].cpu()
        return w[:n].view(S, -1), w[n:].contiguous().view(torch.float32)

    def outputs(self, tag):
        """(og [S, 24, 256] bf16, amax [S, 32]) on the CPU; every pair must carry ``tag``."""
        cs = self.cs
        assert self.host.error_words() == [0, 0, 0], self.host.error_words()
        bad = (self.og_tags != tag).nonzero()
        assert bad.numel() == 0, (
            f"og: {bad.numel()} pairs not written (first {int(bad[0])})"
        )
        assert bool((self.amax_tags == tag).all()), "og_amax pairs not written"
        return self.og.view(cs.S, QA.QH, QA.HD).cpu(), self.amax.view(
            cs.S, QA.OG_AMAX_PARTS
        ).cpu()


def check(cs, og, amax, ref, sgl=None, label=""):
    """Assert the tolerances; returns a dict of measured deviations."""
    og_ex, scale, og_ch, _ = ref
    res = {}
    assert bool(og.isfinite().all()), f"{label}: non-finite og"
    d = (og.double() - og_ex).abs()
    tol = TOL_K * scale + TOL_ABS
    worst = (d / tol).max().item()
    res["vs_exact_max_over_tol"] = worst
    res["vs_exact_rel_rms"] = (
        d.pow(2).mean().sqrt() / og_ex.pow(2).mean().sqrt()
    ).item()
    assert worst <= 1.0, f"{label}: |og - exact| is {worst:.3f} x the bound"
    # the chunked reference: nearly always the same bf16
    dc = (og.double() - og_ch.double()).abs()
    res["vs_chunked_bitwise"] = (og == og_ch).float().mean().item()
    res["vs_chunked_max_over_scale"] = (dc / (scale + TOL_ABS)).max().item()
    tight = dc <= TIGHT_K * scale + TOL_ABS
    assert bool(tight.all()), (
        f"{label}: {int((~tight).sum())} outputs off the chunked reference"
    )
    assert res["vs_chunked_bitwise"] > TIGHT_BITWISE, (
        f"{label}: only {res['vs_chunked_bitwise']:.3f} bitwise the chunked reference"
    )
    # og_amax: the max |og| of every (row, KV head, 16 dims)
    want = (
        og.float()
        .abs()
        .view(cs.S, F.KVH, F.HPK, QA.DTILES, 16)
        .amax(dim=(2, 4))
        .reshape(cs.S, -1)
    )
    assert torch.equal(amax, want), f"{label}: og_amax"
    if sgl is not None:
        n = cs.real_rows
        ds = (og[:n].double() - sgl.double()).abs()
        res["vs_sglang_max_over_tol"] = (ds / (2 * tol[:n])).max().item()
        res["vs_sglang_bitwise"] = (og[:n] == sgl).float().mean().item()
        res["vs_sglang_rel_rms"] = (
            ds.pow(2).mean().sqrt() / sgl.double().pow(2).mean().sqrt()
        ).item()
        assert res["vs_sglang_max_over_tol"] <= 1.0, (
            f"{label}: |og - SGLang| past twice the bound"
        )
        # SGLang's own deviation from the exact softmax, for scale
        res["sglang_vs_exact_max_over_tol"] = (
            ((sgl.double() - og_ex[:n]).abs() / tol[:n]).max().item()
        )
    return res
