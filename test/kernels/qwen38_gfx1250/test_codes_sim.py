# SPDX-License-Identifier: Apache-2.0
"""The hand-offs as FP8 codes (``layout.og_codes``, ``layout.mixx_codes``) on the CPU: the
kernel's own producer and consumer code on ``lane_sim``'s 32-lane model, every wave that takes
part in one launch.

Whatever order the waves run in: each pair has one writer, every pair a consumer waits for (its
gate's sample too) gets written, nobody deadlocks, and what lands in a consumer CTA's LDS is
SGLang's quantization of the bf16 rows, byte for byte in element order, with its scale."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from qwen38_gfx1250 import lane_sim as LS
from qwen38_gfx1250.reference import fp8_codes_ref

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import gdn_core as GC
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mix as MX
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import proj as PJ
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

N = LS.N
# a CPU process targets gfx950 (wave64) unless told otherwise
pytestmark = pytest.mark.skipif(
    WAVE != N, reason="the stages' wave32 code: FLYDSL_GPU_ARCH=gfx1250"
)
POISON = 0x7FC0DEAD  # LDS nobody wrote


def _rows(S, K, seed, peak="any"):
    """bf16 rows of very different magnitude: an all-zero one, one of subnormals and tiny
    values, negative maxima. ``peak``: where the rows' maxima are ("first", "last": that
    element of every row, so a partial that is left out of a row's max shows)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(S, K, generator=g) * torch.logspace(-6, 4, S).view(-1, 1)
    x[1] = 0.0
    x[2] *= 1e-36
    x[S - 1, K // 2 + 5] = -1.5 * x[S - 1].abs().max()
    if peak != "any":
        x[:, 0 if peak == "first" else -1] = -1.7 * x.abs().amax(-1)
    return x.to(torch.bfloat16)


def _lds(M):
    return np.full(M.WORDS, POISON, np.int64).astype(np.int32)


def _regions(key, *names):
    pairs = dict(LY.region_pairs(key.nreq * key.ntok, key.nreq))
    return {n: LS.Region(pairs[n]) for n in names}


def _staging(key, regions, M, name, args, want, stride, bids, nsw, five=None):
    """The staging waves of the CTAs ``bids`` (+ the check of what they left in LDS).
    ``five``: they are in_proj's, 6 or 8."""
    names = ["_code_rounds", "_stage_codes"]
    P = LS.load(PJ, names, _poll_wave=LS.poll_wave, **LS.kernel_math())
    deal = (nsw,) if five is None else (None,)
    five = five if five is None else LS.V(five)
    S = key.nreq * key.ntok
    waves, checks = [], []
    for bid in bids:
        lds = _lds(M)
        for sw in range(nsw):
            c = LS.Ctx(key, M, regions, lds, bid, 16 - nsw + sw)

            def run(c=c, sw=sw):
                c.barriers = 0
                P._stage_codes(
                    c, c.mb(0, name), *args, sw, *deal, (M.ACT, stride), five
                )
                assert c.barriers == 1

            waves.append(run)

        def check(lds=lds, bid=bid):
            codes, scale = want
            for t in range(S):
                got = lds[M.ACT + t * stride :][: codes.shape[1]]
                assert np.array_equal(got, codes[t].numpy()), (bid, t)
            got = torch.from_numpy(lds[M.ASC : M.ASC + S].copy()).view(torch.float32)
            assert torch.equal(got, scale), bid
            used = np.zeros(M.WORDS, bool)
            used[M.ASC : M.ASC + S] = True
            for t in range(S):
                used[M.ACT + t * stride :][: codes.shape[1]] = True
            assert (lds[~used] == _lds(M)[0]).all(), "a store past the rows"

        checks.append(check)
    return waves, checks


def _out_staging(key, regions, M, og, bids=(0, 1, 38, 255), nsw=12):
    S = key.nreq * key.ntok
    args = (LY.OG_CODES, LY.og_code, lambda t: LY.og_scale(S, t))
    stride = LY.act_stride8(6144)
    return _staging(key, regions, M, "og", args, fp8_codes_ref(og), stride, bids, nsw)


def _gdn_waves(key, regions, M, og):
    """The output waves of the 48 R units: a wave holds L / 2 tokens of its (request, head)."""
    G = LS.load(GC, ["_out_codes"], _mstore=LS.mstore, **LS.kernel_math())
    words = og.view(torch.int32).numpy()  # the bf16 pair words [S][3072]
    L, nt, waves = key.ntok, key.ntok // 2, []
    for unit in range(GC.GDN_HV * key.nreq):
        r, hv = divmod(unit, GC.GDN_HV)
        for w in range(2):
            rows = []
            for t in range(r * L + w * nt, r * L + (w + 1) * nt):
                # where ``_out_wave`` puts the bf16 pairs
                at = (hv * 128 + 4 * LS.LANE) // 2
                rows.append((t, [LS.V(words[t, at]), LS.V(words[t, at + 1])]))
            c = LS.Ctx(key, M, regions, None, unit, 14 + w)
            u = SimpleNamespace(hv=hv)
            waves.append(
                lambda c=c, u=u, rows=rows: G._out_codes(
                    c, u, c.mb(0, "og"), c.mb(0, "og_amax"), rows
                )
            )
    return waves


def _qsa_waves(key, regions, M, og):
    """Waves 0 .. 7 of a row's 32 merge tasks, their maxima in LDS as ``_merge_close``."""
    ld8 = lambda p: [LS.ptr_load(p + i) for i in range(8)]
    Q = LS.load(QA, ["_merge_codes"], _ld8=ld8, **LS.kernel_math())
    lm = QA._merge_lds(True)
    v, waves = og.float().numpy(), []
    for t in range(og.shape[0]):
        for pk in range(QA.MERGE_TASKS):
            lds = _lds(M)
            for wave in range(8):
                hq = 8 * (LS.LANE // 16) + wave
                head = (pk // QA.DTILES) * QA.HPK + np.minimum(hq, QA.HPK - 1)
                y = v[t, head * QA.HD + (pk % QA.DTILES) * 16 + LS.LANE % 16]
                y = np.where(hq < QA.HPK, y, np.float32(1e30))  # the tile's unused rows
                top = np.abs(y[hq < QA.HPK]).max()
                lds[M.W0 + lm.AMX + wave] = np.float32(top).view(np.int32)
                c = LS.Ctx(key, M, regions, lds, t * QA.MERGE_TASKS + pk, wave)
                waves.append(
                    lambda c=c, a=(t, pk, lm, LS.V(hq), LS.V(y)): Q._merge_codes(
                        c, 0, *a
                    )
                )
    return waves


def _mixx_staging(key, regions, M, x, bids=(0, 1, 38, 255)):
    """in_proj's / qsa_proj's staging waves: 8, or 6 on a CTA with a fifth tile."""
    S = key.nreq * key.ntok
    args = (LY.MIXX_CODES, LY.mixx_code, lambda t: LY.mixx_scale(S, t))
    stride, waves, checks = LY.act_stride8(2560), [], []
    for five in (False, True):
        cta = [b + 1000 * five for b in bids]  # (distinct writers)
        w, k = _staging(
            key, regions, M, "a.mixx", args, fp8_codes_ref(x), stride, cta, 6 if five else 8, five
        )  # fmt: skip
        waves, checks = waves + w, checks + k
    return waves, checks


def _up_waves(key, regions, M, x, dies=1):
    """The 16 waves of the 40 up tasks (of either die, each for half of the rows) from their
    columns' fp32 values on; + their CTAs' barriers, + the check of the LDS they used."""
    names = ["_up_codes"]
    X = LS.load(MX, names, **{**LS.kernel_math(), "bf16_pair": LS.bf16_pair})
    S, waves, ctas, checks = x.shape[0], [], [], []
    v = x.numpy()
    for die in range(dies):
        g = MX.mix_geom(S // dies)
        g.ROWS, g.T0 = S, die * g.S
        for u in range(MX.UP_TASKS):
            lds, cta = _lds(M), LS.Cta()
            for wave in range(16):
                cg = u * 16 + wave
                n = LS.LANE % 16
                row = v[g.T0 + np.minimum(n, g.S - 1), 4 * cg : 4 * cg + 4]
                row = np.where(
                    (n < g.S)[:, None], row, np.float32(1e30)
                )  # no such rows
                c = LS.Ctx(key, M, regions, lds, die * 128 + u, wave, cta=cta)
                y = [LS.V(row[:, e]) for e in range(4)]

                def run(c=c, g=g, u=u, cg=cg, y=y):
                    c.barriers = 0
                    X._up_codes(c, g, c.mb(0, "a.mixx"), u, cg, LS.V(True), y)
                    assert c.barriers == 2

                waves.append(run)
            ctas.append(cta)

            def check(lds=lds):
                # nothing that the next stage writes ahead of its first barrier
                used = np.nonzero(lds != _lds(M)[0])[0]
                assert used.min() >= M.OUTS and used.max() < M.ACT

            checks.append(check)
    return waves, ctas, checks


@pytest.mark.parametrize("peak", ["any", "first", "last"])
@pytest.mark.parametrize("R,L,dies", [(2, 4, 1), (3, 4, 1), (4, 4, 1), (4, 4, 2), (5, 1, 1), (3, 3, 1)])  # fmt: skip
def test_mixx_codes(R, L, dies, peak):
    key = MonoBuild(plan="gdn", nreq=R, ntok=L, mixx_codes=True)
    S, M = R * L, LY.lds_map(R * L)
    assert LY.mixx_codes(key) and not LY.og_codes(key)
    # fp32 values: the codes are those of their bf16 roundings
    g = torch.Generator().manual_seed(S)
    x32 = _rows(S, 2560, seed=S, peak=peak).float()
    x32 = x32 * (1 + 2**-9 * torch.rand(x32.shape, generator=g))
    x = x32.to(torch.bfloat16)
    regions = _regions(key, "a.mixx")
    readers, checks = _mixx_staging(key, regions, M, x)
    ups, ctas, more = _up_waves(key, regions, M, x32, dies)
    waves = readers + ups
    if S > 8:
        random.Random(S).shuffle(waves)
    LS.run_waves(waves, [*regions.values(), *ctas])
    r = regions["a.mixx"]
    top = x.float().abs().view(S, 40, 64).amax(-1).reshape(-1)
    at = S * 642
    assert torch.equal(
        torch.from_numpy(r.val[at : at + 40 * S].copy()).view(torch.float32), top
    )
    for p in range(at, at + 40 * S):
        r.by.pop(p)
    _check_region(r, *fp8_codes_ref(x))
    for check in checks + more:
        check()


@pytest.mark.parametrize("S", range(5, 17))
def test_in_proj_staging_deals_the_loads_evenly(S):
    """Every two-pair load of the rows on one thread, at most one more on some than on others,
    and nothing but whole rounds ahead of the rounds of ``five`` CTAs only."""
    P = LS.load(PJ, ["_code_rounds"])
    for five, nthr in ((False, 256), (True, 192)):
        rounds, more, at = P._code_rounds(S, LY.MIXX_CODES, None, LS.V(five))
        seen, held = [], np.zeros(nthr, int)
        for w in range(nthr // 32):
            pc = LS.V(w * 32 + LS.LANE)
            for js in (rounds, more if five else []):
                for ok, t, i in at(pc, js) if js else []:
                    on = np.ones(32, bool) if ok is None else ok.a
                    seen += list(zip(t.a[on], i.a[on]))
                    held[w * 32 + np.nonzero(on)[0]] += 1
        assert sorted(seen) == [(t, 2 * i) for t in range(S) for i in range(320)]
        assert held.max() - held.min() <= 1 and held.sum() == 320 * S


def _check_region(region, codes, scale, tag=77):
    """The region holds the reference's codes and scales, each written once, and no more."""
    S, n = codes.shape
    want = torch.cat([codes.reshape(-1), scale.view(torch.int32)])
    assert sorted(region.by) == list(range(S * n + S))
    assert torch.equal(torch.from_numpy(region.val[: S * n + S].copy()), want)
    assert (region.tag[: S * n + S] == tag).all()


@pytest.mark.parametrize("peak", ["any", "first", "last"])
@pytest.mark.parametrize("kind", ["gdn", "qsa"])
@pytest.mark.parametrize("R,L", [(2, 4), (3, 4), (4, 4)])
def test_og_codes(kind, R, L, peak):
    key = MonoBuild(plan=kind, nreq=R, ntok=L, og_codes=True)
    S, M = R * L, LY.lds_map(R * L)
    assert LY.og_codes(key)
    og = _rows(S, 6144, seed=S, peak=peak)
    regions = _regions(key, "og", "og_amax")
    make = _gdn_waves if kind == "gdn" else _qsa_waves
    readers, checks = _out_staging(key, regions, M, og)
    waves = readers + make(key, regions, M, og)
    if S > 8:
        random.Random(S).shuffle(waves)
    LS.run_waves(waves, regions.values())
    _check_region(regions["og"], *fp8_codes_ref(og))
    for check in checks:
        check()
    if kind == "gdn":  # the heads' maxima
        am = torch.from_numpy(regions["og_amax"].val[: S * 48].copy())
        want = og.float().abs().view(S, 48, 128).amax(-1).reshape(-1)
        assert torch.equal(am.view(torch.float32), want)


@pytest.mark.parametrize("nsw", [4, 8, 12])
def test_out_proj_staging_reads_every_code_once(nsw):
    """Any CTA of the grid (its gate's sample pair differs), any split of the 16 waves."""
    key = MonoBuild(plan="gdn", nreq=4, ntok=4, og_codes=True)
    M, og = LY.lds_map(16), _rows(16, 6144, seed=1)
    regions = _regions(key, "og")
    codes, scale = fp8_codes_ref(og)
    r = regions["og"]
    words = torch.cat([codes.reshape(-1), scale.view(torch.int32)]).numpy()
    r.val[: len(words)], r.tag[: len(words)] = words, 77
    waves, checks = _out_staging(key, regions, M, og, range(0, 256, 5), nsw)
    assert LS.run_waves(waves, regions.values()) == 1
    for check in checks:
        check()


@pytest.mark.parametrize("name", ["og", "a.mixx"])
@pytest.mark.parametrize("R", [2, 3, 4])
def test_what_a_staging_wave_waits_for_first(R, name):
    """Before a wave reads its codes it waits for one of every request, and of either round of
    the QSA merge (rows 0 .. 7, 8 ..); the scales, one cache line, only the first wave reads."""
    S, og = 4 * R, name == "og"
    key = MonoBuild(plan="gdn", nreq=R, ntok=4, og_codes=True, mixx_codes=True)
    M, regions = LY.lds_map(S), _regions(key, name)
    P = LS.load(PJ, ["_code_rounds", "_stage_codes"], _poll_wave=LS.poll_wave, **LS.kernel_math())  # fmt: skip
    n = LY.OG_CODES if og else LY.MIXX_CODES
    code = LY.og_code if og else LY.mixx_code
    scale = (lambda t: LY.og_scale(S, t)) if og else (lambda t: LY.mixx_scale(S, t))
    row_of = {int(code(t, i)): t for t in range(S) for i in range(n)}
    row_of |= {int(scale(t)): ("scale", t) for t in range(S)}
    # (staging waves, the stage's ``nsw``, ``five``)
    deals = [(8, None, False), (6, None, True), (5, 5, None), (10, 10, None)]
    if og:
        deals = [(4, 4, None), (8, 8, None), (12, 12, None)]
    for (nsw, *deal), bid in [(d, b) for d in deals for b in (0, 1, 77, 255)]:
        five = deal[1] if deal[1] is None else LS.V(deal[1])
        for sw in range(nsw):
            c = LS.Ctx(key, M, regions, _lds(M), bid, sw)
            first = []

            def poll(specs, c=c, first=first):
                ((_, i, words, on),) = specs
                assert words == 1
                first += [row_of[int(p)] for p in LS.vec(i).a[LS.vec(on).a]]
                raise LS.Pending

            c.poll = poll
            with pytest.raises(LS.Pending):
                P._stage_codes(c, c.mb(0, name), n, code, scale, sw, deal[0], (M.ACT, LY.act_stride8(4 * n)), five)  # fmt: skip
            rows = [t for t in first if not isinstance(t, tuple)]
            assert {t // 4 for t in rows} == set(range(R)) and len(rows) == 4
            assert {t // 8 for t in rows} == {t // 8 for t in range(S)}
            scales = sorted(t[1] for t in first if isinstance(t, tuple))
            assert scales == (list(range(S)) if sw == 0 else [])


def test_the_model_sees_a_deadlock_and_a_second_writer():
    key = MonoBuild(plan="gdn", nreq=2, ntok=4, og_codes=True)
    M, og = LY.lds_map(8), _rows(8, 6144, seed=2)
    regions = _regions(key, "og", "og_amax")
    waves = _gdn_waves(key, regions, M, og)
    with pytest.raises(AssertionError, match="deadlock"):
        LS.run_waves(waves[:-1], regions.values())
    regions = _regions(key, "og", "og_amax")
    waves = _gdn_waves(key, regions, M, og)
    waves[0].__defaults__[0].bid = 999  # unit 0 a second time, on another CTA
    again = _gdn_waves(key, regions, M, og)[0]
    with pytest.raises(AssertionError, match="second writer"):
        LS.run_waves(waves + [again], regions.values())
    # one up task of the mixer is missing; one of its waves is
    key = MonoBuild(plan="gdn", nreq=2, ntok=4, mixx_codes=True)
    x = _rows(8, 2560, seed=3).float()
    for drop in (16, 1):
        regions = _regions(key, "a.mixx")
        ups, ctas, _ = _up_waves(key, regions, M, x)
        with pytest.raises(AssertionError, match="deadlock"):
            LS.run_waves(ups[:-drop], [*regions.values(), *ctas])


@pytest.mark.parametrize("R,L,on", [(1, 4, False), (2, 4, True), (3, 4, True), (4, 4, True), (5, 4, False),
                                    (4, 1, False), (5, 1, True), (4, 2, True), (8, 4, False)])  # fmt: skip
def test_the_options_take_5_to_16_rows(R, L, on):
    kw = {"plan": "qsa", "nreq": R, "ntok": L}
    for name in ("og_codes", "mixx_codes"):
        assert getattr(LY, name)(MonoBuild(**kw, **{name: True})) == on
        assert not getattr(LY, name)(MonoBuild(**kw))
