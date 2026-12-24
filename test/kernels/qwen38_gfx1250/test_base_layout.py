# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 layout on CPU: the frozen mailbox contract, the die
placement maps and the LDS map (no GPU, no FlyDSL)."""

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

pytestmark = pytest.mark.skipif(BLOCKS != LY.GRID, reason="needs the 256-CTA grid")

SHAPES = [(1, 4, 1), (3, 4, 1), (4, 8, 2), (6, 16, 4), (3, 32, 8), (3, 1, 1), (3, 8, 8)]


@pytest.mark.parametrize("n_layers,T,R", SHAPES)
def test_scratch_layout_is_the_gfx950_contract(n_layers, T, R):
    # byte-identical to gfx950's layout: host code written against it keeps working
    try:
        from sgl_amd_mono.qwen38_flash_next.gfx950 import layout as L9
    except AssertionError:
        pytest.skip("gfx950's layout imports only in a gfx950 process")
    (ours, end), (theirs, end9) = (m.scratch_layout(n_layers, T, R) for m in (LY, L9))
    # but for the claim counters, which end every layer of 5 to 16 rows
    claims = [n for n in ours if n.endswith(LY.CLAIMS)]
    extra = LY.DIES * LY.CLAIM_STRIDE if claims else 0
    assert bool(claims) == LY.down_ranked(T) and end == end9 + extra * len(claims)
    assert {
        n: o - extra * int(n[1:].split(".")[0]) for n, o in ours.items() if n not in claims
    } == theirs  # fmt: skip
    for name in ("N_PTR", "LAUNCH_SLOTS", "IP_ROWS", "QP_ROWS", "NPART", "SEL_STRIDE"):
        assert getattr(LY, name) == getattr(L9, name), name
    same = [n for n in dir(L9) if n.startswith(("P_", "G_")) and n.isupper()]
    assert same and all(getattr(LY, n) == getattr(L9, n) for n in same)


@pytest.mark.parametrize("n_layers,T,R", SHAPES)
def test_scratch_regions_are_named_ordered_and_disjoint(n_layers, T, R):
    regions, total = LY.scratch_layout(n_layers, T, R)
    regions = {n: o for n, o in regions.items() if not n.endswith(f".{LY.CLAIMS}")}
    pairs = dict(LY.region_pairs(T, R))
    assert total % 256 == 0 and len(regions) == n_layers * len(pairs)
    spans = sorted(
        (off, off + 8 * pairs[name.split(".", 1)[1]]) for name, off in regions.items()
    )
    assert spans[0][0] == 0 and spans[-1][1] <= total
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    for name in pairs:
        assert LY.region_kind(name) in ("bf16", "f32", "i32")
    want = ["mixd", "injp", "mixx", "ip", "ssq", "og", "og_amax", "h1", "h1ssq", "logit", "mid", "dpart",
            "h2", "h2ssq", "qp", "q", "kvnew", "qi", "cnew", "ilog", "sel", "cand_k", "cand_bl", "part",
            "ple_kv", "ple_h", "ple_ssq", "mtp_h", "mtp_ssq"]  # fmt: skip
    have = {n.rsplit(".", 1)[-1] for n in pairs}
    assert set(want) <= have and ("gupart" in have) == (T > 28)


@pytest.mark.parametrize("T,R", [(8, 2), (12, 3), (16, 4)])
def test_the_claim_counters_have_cache_lines_of_their_own(T, R):
    """Two counters a layer, a die's on lines nothing else of the layer uses, at the same place in every launch of the
    width (launches of 3 and 4 layers share a buffer: a counter is no tagged pair)."""
    size = {n: 8 * p for n, p in LY.region_pairs(T, R)} | {
        LY.CLAIMS: LY.DIES * LY.CLAIM_STRIDE
    }
    longest, total = LY.scratch_layout(6, T, R)
    spans = sorted((o, o + size[n.split(".", 1)[1]]) for n, o in longest.items())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and spans[-1][1] <= total
    for i in range(6):
        assert longest[f"L{i}.{LY.CLAIMS}"] % 256 == 0 and LY.CLAIM_STRIDE % 128 == 0
    for n_layers in (3, 5):
        regions = LY.scratch_layout(n_layers, T, R)[0]
        assert all(longest[n] == o for n, o in regions.items())


def test_die_slots_and_placement_modes():
    slots = [LY.die_slot(b) for b in range(LY.GRID)]
    assert sorted(slots) == list(range(LY.GRID))
    for b in range(LY.GRID):
        assert LY.slot_cta(LY.die_slot(b)) == b
        assert LY.die_of(b) == LY.die_slot(b) // LY.DIE_CTAS
        assert LY.xcd_of(b) in LY.DIE_XCDS[LY.die_of(b)]
    # four consecutive slots of a die are its four XCDs
    for s in range(0, LY.GRID, 4):
        assert sorted(LY.xcd_of(LY.slot_cta(s + j)) for j in range(4)) == sorted(
            LY.DIE_XCDS[s // LY.DIE_CTAS]
        )
    for mode in LY.PLACE_MODES:
        for base in (0, 1, 37, 160, 255):
            ctas = [LY.task_cta(k, base, mode) for k in range(LY.GRID)]
            assert sorted(ctas) == list(range(LY.GRID)), (mode, base)
            assert all(LY.cta_task(c, base, mode) == k for k, c in enumerate(ctas))
    # "die": the first 128 tasks share a die; "spread": tasks alternate dies
    assert len({LY.die_of(LY.task_cta(k, 0, "die")) for k in range(LY.DIE_CTAS)}) == 1
    assert all(LY.die_of(LY.task_cta(k, 5, "spread")) == k % 2 for k in range(LY.GRID))


@pytest.mark.parametrize("T", [1, 4, 8, 12, 16, 20, 28, 32])
def test_lds_map_fits_and_does_not_overlap(T):
    m = LY.lds_map(T)
    assert m.WORDS * 4 <= 320 * 1024 and m.W0 == LY.RED_SLOTS * LY.RED_SLOT
    # tail tables, top down
    tail = [("EMB_TOK", 32), ("POS3", 96), ("RQ_REQ", 8), ("RQ_MS", 8), ("RQ_P0", 8), ("SC_PFX", 16),
            ("SL_PFX", 48), ("ASC", 32), ("AINV", 32), ("TAIL_SPARE", 64), ("BSUM", LY.BSUM_WORDS)]  # fmt: skip
    top = m.WORDS
    for name, words in tail:
        assert getattr(m, name) + words == top, name
        top = getattr(m, name)
    assert m.TAIL == top
    pers = [("PERS_X", 1024), ("SWG", m.SG * T), ("RNK", m.SG * T), ("NSV", 32), ("SHG", T),
            ("TOPW", 16 * T), ("TOPI", 16 * T), ("SLOT_OF", 512)]  # fmt: skip
    for name, words in pers:
        assert getattr(m, name) + words == top, name
        top = getattr(m, name)
    assert (
        m.SLOT_E + m.NS_MAX <= m.SLOT_OF
        and m.PERS <= m.SLOT_E
        and m.WTOT + 16 <= m.NSV + 32
    )
    # the work area holds the biggest staged activations
    assert m.ACT + T * LY.act_stride(2560) <= m.PERS
    assert m.ACT + T * LY.act_stride8(6144) <= m.PERS
    assert LY.nct(T) == (T + 15) // 16


def test_activation_strides_spread_rows_over_the_lds_banks():
    for n in (320, 1024, 2560, 6144):
        assert (LY.act_stride(n) // 4) % 2 == 1 and LY.act_stride(n) >= n // 2
    for n in (768, 2560, 3072, 6144):
        assert (LY.act_stride8(n) // 4) % 2 == 1 and LY.act_stride8(n) >= n // 4


def test_launch_tag():
    assert LY.launch_tag(0, 0) == 1 and LY.launch_tag(3, 15) == 3 * 64 + 16
    assert (
        len({LY.launch_tag(s, i) for s in range(4) for i in range(LY.LAUNCH_SLOTS)})
        == 4 * 64
    )
