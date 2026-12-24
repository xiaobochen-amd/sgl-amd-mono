# SPDX-License-Identifier: Apache-2.0
"""Host side of the S1 stage tests: a ``StageHost`` with the HC weights of the test
sites in the pointer table, publishers for the three residual-source kinds, and the
comparison of a launch's mailbox outputs with the reference (``ref.py``)."""

import torch

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mix import (
    GATE_SLOT,
    KS,
    TT_SLOT,
    mix_geom,
)

from . import kernels as K
from . import ref as R

VOCAB = 96  # rows of the test embedding table


class MixHost(StageHost):
    """``StageHost`` of the S1 test launches (plan "gdn,gdn": rows 0, 1 layers, 2
    globals, 3 the final mixer). ``sites``: {"a" | "m" | "final": weights dict of
    ``ref.random_site``}."""

    def __init__(
        self,
        S: int,
        sites: dict,
        kind: str = "mb",
        stamps: bool = False,
        deadline_s: float = 20.0,
    ):
        key = K.key(S, "embed" if kind == "embed" else "global", kind == "embed")
        super().__init__(key, deadline_s=deadline_s, stamps=stamps)
        self.kind = kind
        # steps back from the current one of the launch whose outputs are read: a
        # captured graph moves the step on after its launch (set to 1 after a replay)
        self.back = 0
        self.sites = {
            k: {n: t.to(self.dev).contiguous() for n, t in w.items()}
            for k, w in sites.items()
        }
        slots = {
            "a": (K.LAYER, LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, LY.P_HCA_INJ),
            "m": (K.LAYER, LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ),
            "final": (
                K.FINAL_ROW,
                LY.P_HCA_NORM,
                LY.P_HCA_DOWN,
                LY.P_HCA_UP,
                LY.P_HCA_INJ,
            ),
        }
        for name, w in self.sites.items():
            row, pn, pd, pu, pi = slots[name]
            self.set_ptr(row, pn, w["norm"])
            self.set_ptr(row, pd, w["down"])
            self.set_ptr(row, pu, w["up"])
            if "inj" in w:
                self.set_ptr(row, pi, w["inj"])
        S = self.S
        G = self.n_layers
        # globals: h_in's partials, the final mixer's x, h_out's partials, the block output
        self.hin_ssq = torch.zeros(S, 4, LY.NPART, dtype=torch.float32, device=self.dev)
        self.hout_ssq = torch.zeros_like(self.hin_ssq)
        self.x_out = torch.zeros(S, R.HIDDEN, dtype=torch.bfloat16, device=self.dev)
        self.y = torch.zeros(S, R.HIDDEN, dtype=torch.float32, device=self.dev)
        self.set_ptr(G, LY.G_HIN_SSQ, self.hin_ssq)
        self.set_ptr(G, LY.G_HOUT_SSQ, self.hout_ssq)
        self.set_ptr(G, LY.G_FIN_OUT, self.x_out)
        self.set_ptr(G, LY.G_TEST0, self.y)
        if kind == "embed":
            g = torch.Generator().manual_seed(1234)
            self.embed_w = (
                (torch.randn(VOCAB, R.HIDDEN, generator=g) * 0.8)
                .to(torch.bfloat16)
                .to(self.dev)
            )
            self.tokens = torch.zeros(S, dtype=torch.int64, device=self.dev)
            self.pos = torch.zeros(3 * S + 8, dtype=torch.int64, device=self.dev)
            self.req = torch.arange(self.R, dtype=torch.int64, device=self.dev)
            self.mamba = torch.zeros(64, dtype=torch.int32, device=self.dev)
            self.set_ptr(G, LY.G_EMBED_W, self.embed_w)
            self.set_ptr(G, LY.G_INPUT_IDS, self.tokens)
            self.set_ptr(G, LY.G_POS, self.pos)
            self.set_ptr(G, LY.G_REQ, self.req)
            self.set_ptr(G, LY.G_MAMBA_MAP, self.mamba)

    def tag(self, launch_id: int = 0) -> int:
        return LY.launch_tag(self.step - self.back, launch_id)

    # ---- inputs
    def streams(self, seed: int):
        """The residual streams H (bf16 [S, 10240]) and a block output y of this
        source kind for ``seed`` (embed: 4 identical branches of random tokens)."""
        h, y = R.random_streams(seed, self.S, self.dev)
        if self.kind == "embed":
            g = torch.Generator().manual_seed(seed)
            tok = torch.randint(0, VOCAB, (self.S,), generator=g).to(self.dev)
            h = self.embed_w[tok].repeat(1, 4).contiguous()
            return h, y, tok
        return h, y, None

    def publish_streams(self, h, tok=None, site: str = "a", tag=None, nparts=None):
        """Publish H and its sum-of-squares partials the way this source kind
        delivers them (device ops only: usable inside a graph capture)."""
        kind = self.kind
        if kind == "embed":
            self.tokens.copy_(tok)
            return None
        ssq = R.ssq_partials(h, LY.PLE_PARTS if kind == "ple" else LY.NPART)
        if site == "m":
            self.publish(K.LAYER, "h1", h, tag=tag)
            self.publish(K.LAYER, "h1ssq", ssq, tag=tag)
        elif kind == "mb":
            self.publish(K.LAYER - 1, "h2", h, tag=tag)
            self.publish(K.LAYER - 1, "h2ssq", ssq, tag=tag)
        elif kind == "ple":
            self.publish(K.LAYER - 1, "ple_h", h, tag=tag)
            self.publish(K.LAYER - 1, "ple_ssq", ssq, tag=tag)
        else:
            assert kind == "global", kind
            self.h_in.copy_(h)
            self.hin_ssq.copy_(ssq)
        return ssq

    # ---- outputs
    def read_mix(self, site: str, dies: int = 1, codes: bool = False):
        """The site's mailbox outputs after a launch (``read_site``)."""
        row, hc = (K.FINAL_ROW, "a") if site == "final" else (K.LAYER, site)
        return read_site(self, row, hc, site != "final", dies=dies, codes=codes)

    def written_counts(self, site: str):
        """Pairs carrying the launch's tag in the site's three regions."""
        row, hc = (K.FINAL_ROW, "a") if site == "final" else (K.LAYER, site)
        return {
            n: int(self.written(row, f"{hc}.{n}").sum())
            for n in ("mixd", "mixx", "injp")
        }


def read_site(
    host,
    row: int,
    hc: str,
    inject: bool = True,
    tag: int = None,
    dies: int = 1,
    codes: bool = False,
) -> dict:
    """The mailbox outputs of mixer site ``hc`` of pointer-table row ``row`` after a
    launch of ``host`` (a ``StageHost``; every tag checked against ``tag``, default
    the host's current one): dict of the fp32 down partials [4, S, 320] (where the down
    side sums them, ``mix_geom.SUMS`` of the ``S / dies`` rows a die takes: branches
    0..2, and tt [S, 320] bf16), rstd [S, 4],
    x [S, 2560] bf16 and, with a combine, the inject partials of branches 0..2
    [3, S, 4] and the gate [S, 4]. ``codes``: x is the code words int32 [S, 640]
    (``layout.mixx_codes``), and there are x_scale [S] and x_amax [S, 40]."""
    S = host.S
    tag = host.tag() if tag is None else tag

    def read(name, pairs=None, pair0=0):
        reg = host.region(row, f"{hc}.{name}")
        reg = reg[pair0 : reg.shape[0] if pairs is None else pair0 + pairs]
        stale = int((reg[:, 1] != tag).sum())
        assert stale == 0, f"{hc}.{name}: {stale} of {reg.shape[0]} pairs not written"
        words = reg[:, 0].contiguous()
        return words.view(torch.bfloat16 if name == "mixx" else torch.float32)

    # pair 4 (t 320 + i) + b: the partial of branch b of value (t, i)
    if mix_geom(S // dies).SUMS:
        reg = host.region(row, hc + ".mixd")[: KS * S * R.LOWRANK]
        reg = reg.view(S, R.LOWRANK, KS, 2)[:, :, : KS - 1]
        assert bool((reg[..., 1] == tag).all()), "down partials not written"
        part = reg[..., 0].contiguous().view(torch.float32)
        tt = host.region(row, hc + ".mixd")[TT_SLOT * S * R.LOWRANK :][: S * R.LOWRANK]
        tt = tt.view(S, R.LOWRANK, 2)[:, : R.LOWRANK // 2]
        assert bool((tt[..., 1] == tag).all()), "tt pairs not written"
        tt = tt[..., 0].contiguous().view(torch.bfloat16).view(S, R.LOWRANK)
        out = {"part": part.permute(2, 0, 1).contiguous(), "tt": tt}
    else:
        part = read("mixd", KS * S * R.LOWRANK).view(S, R.LOWRANK, KS)
        out = {"part": part.permute(2, 0, 1).contiguous()}
    # slot 9: pairs (9 S + t) * 320 + 160 + b hold rstd[t, b]
    reg = host.region(row, hc + ".mixd")[GATE_SLOT * S * R.LOWRANK :][: S * R.LOWRANK]
    reg = reg.view(S, R.LOWRANK, 2)[:, R.LOWRANK // 2 : R.LOWRANK // 2 + 4]
    assert bool((reg[..., 1] == tag).all()), "rstd pairs not written"
    out["rstd"] = reg[..., 0].contiguous().view(torch.float32).view(S, 4)
    if codes:
        words = lambda n, at: read("mixx", n, at).view(torch.int32)  # noqa: E731
        out["x"] = words(S * LY.MIXX_CODES, 0).view(S, LY.MIXX_CODES)
        out["x_scale"] = words(S, LY.mixx_scale(S, 0)).view(torch.float32)
        amax = words(S * LY.MIX_UPS, LY.mixx_amax(S, 0, 0)).view(torch.float32)
        out["x_amax"] = amax.view(S, LY.MIX_UPS)
    else:
        out["x"] = read("mixx").view(S, R.HIDDEN)
    if inject:
        out["inj_part"] = read("injp", (KS - 1) * S * 4).view(KS - 1, S, 4)
        out["gate"] = read("injp", S * 4, GATE_SLOT * S * 4).view(S, 4)
    return out


def check_mix(got: dict, ref: R.MixRef, inject: bool = True):
    """Every output of a mixer launch against the reference envelope -> (ok, lines)."""
    lines, ok = [], True
    nb = got["part"].shape[0]
    checks = [
        R.check_f32("rstd", got["rstd"], ref.rstd),
        R.check_f32(
            "down partials", got["part"], R.Val(ref.part.v[:nb], ref.part.e[:nb])
        ),
        R.check_bf16("mixx", got["x"], ref.x_pre),
    ]
    if "tt" in got:
        checks.append(R.check_bf16("tt", got["tt"], ref.tt_pre))
    if inject:
        n = KS - 1
        checks += [
            R.check_f32(
                "inject partials",
                got["inj_part"],
                R.Val(ref.inj_part.v[:n], ref.inj_part.e[:n]),
            ),
            R.check_f32("gate", got["gate"], ref.gate),
        ]
    for good, msg in checks:
        ok &= good
        lines.append(("ok   " if good else "FAIL ") + msg)
    return ok, lines


def expected_written(S: int, inject: bool = True, dies: int = 1):
    """Pairs a mixer launch must write (and no more) in mixd / mixx / injp."""
    return {
        # the 4 branch partials, or 3 and tt [S][160 pairs]; slot 9: rstd [S][4]
        "mixd": (
            (KS - 1) * S * R.LOWRANK + S * R.LOWRANK // 2
            if mix_geom(S // dies).SUMS
            else KS * S * R.LOWRANK
        )
        + 4 * S,
        "mixx": S * R.HIDDEN // 2,
        # the inject partials of branches 0..2 and the gate
        "injp": ((KS - 1) * S * 4 + S * 4) if inject else 0,
    }
