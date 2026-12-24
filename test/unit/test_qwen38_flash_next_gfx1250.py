"""The Qwen3.8-Flash-Next gfx1250 (MI455) host side on CPU: the registration of the
target and the MTP draft for the gfx1250 ISA, what the spec refuses before load
(native FP8, an F32 SSM state) and what it takes (the ``agentic`` recipe), the
layer views of SGLang's gfx1250 load layouts (accepted in place, every other
layout refused), the pool contract (an 8-slot index-key ring, BF16 SSM states,
the per-draft-token snapshots), the pointer rows, the launch keys, and the
inverses of AITER's gfx1250 layouts that check mode compares through.

A process builds for one ISA (``common/arch.py``): this module runs in a gfx1250
process (``FLYDSL_GPU_ARCH=gfx1250``), ``test_qwen38_flash_next_spec.py`` and
``_layout.py`` in a gfx950 one."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sgl_amd_mono.common.arch import GFX1250

if not GFX1250:
    pytest.skip("the gfx1250 host code: FLYDSL_GPU_ARCH=gfx1250", allow_module_level=True)  # fmt: skip

from sglang.srt.model_executor.forward_batch_info import ForwardMode

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.common.plan import BLOCKS, key_tuple
from sgl_amd_mono.qwen4_exp import spec as family
from sgl_amd_mono.qwen38_flash_next import HF_CONFIG, INDEXER_CONFIG, LAYER_PATTERN
from sgl_amd_mono.qwen38_flash_next import draft as mtp
from sgl_amd_mono.qwen38_flash_next import spec as q38
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250 import packing, runner, weights
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import HC_DIM, MonoBuild

TARGET, DRAFT = "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"
# amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8, served with the agentic recipe
TEXT = SimpleNamespace(
    **HF_CONFIG,
    **INDEXER_CONFIG,
    layer_types=list(LAYER_PATTERN) * 12,
    mamba_ssm_dtype="bfloat16",  # --mamba-ssm-dtype bfloat16
    max_position_embeddings=262144,
    eos_token_id=248044,
)
VL = SimpleNamespace(
    text_config=TEXT,
    architectures=[TARGET],
    quantization_config={"quant_method": "quark"},
)
FP8_QUANT = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}
CFG = SimpleNamespace(context_length=None)


def _replace(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


def _config_reasons(hf_config=VL):
    with mock.patch.object(q38, "_has_flydsl", return_value=True):
        return q38._config_disable_reasons(CFG, hf_config)


# ---------------------------------------------------------------- registration
def test_the_isa_directory_is_chosen_once():
    assert q38.ISA == family.ISA == "gfx1250"
    for name in ("weights", "runner", "packing", "layout", "config"):
        assert q38.isa_module(name).__name__.endswith(f".gfx1250.{name}")


def test_the_plugin_registers_the_target_and_the_draft_for_gfx1250():
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=[TARGET], isa="gfx1250"
    )
    assert found is family.SPEC and family.model_spec(VL) is q38, why
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=[DRAFT], isa="gfx1250"
    )
    assert found is mtp.SPEC, why
    # a process builds for one ISA: this one does not offer gfx950's launches
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=[TARGET], isa="gfx950"
    )
    assert found is None and "gfx950" in why


def test_the_widths_are_one_to_four_requests():
    assert q38.GFX1250_MAX_R == q38.MAX_R == 4
    assert q38.SPEC.devices["gfx1250"].widths == (4, 8, 12, 16)
    # the draft: a draft extend of R x 4 rows or a draft decode of R x 1
    assert mtp.SPEC.devices["gfx1250"].widths == tuple(range(1, 17))
    assert q38.WIDTHS == tuple(
        range(q38.TOKENS, q38.MAX_R * q38.TOKENS + 1, q38.TOKENS)
    )
    for R in range(1, 9):
        key = MonoBuild(plan="gdn,gdn,gdn,qsa", nreq=R, ntok=4)
        assert key.rows == 4 * R
        regions, total = LY.scratch_layout(6, 4 * R, R)
        offs = sorted(regions.values())
        assert offs == sorted(set(offs)) and total > offs[-1]


def test_the_family_refuses_the_other_checkpoint_on_gfx1250():
    # Qwen4-35B-A3B has gfx950 launches only
    a3b = SimpleNamespace(SPEC=SimpleNamespace(name="qwen4_35b_a3b_hip", devices={"gfx950": None}))  # fmt: skip
    with mock.patch.object(family, "model_spec", return_value=a3b):
        reasons = family._config_disable_reasons(CFG, VL)
        assert len(reasons) == 1 and "gfx1250" in reasons[0]
        assert len(family._model_disable_reasons(None, VL, {})) == 1


# ---------------------------------------------------------------- configuration
def test_the_agentic_recipe_is_taken():
    assert _config_reasons() == []


def test_an_f32_ssm_state_is_refused():
    reasons = _config_reasons(_replace(VL, text_config=_replace(TEXT, mamba_ssm_dtype="float32")))  # fmt: skip
    assert len(reasons) == 1 and "--mamba-ssm-dtype bfloat16" in reasons[0]
    assert q38.SSM_DTYPES == (torch.bfloat16,)


def test_the_kv_cache_is_bf16_or_fp8_e4m3_for_the_target_and_the_draft():
    args = q38.SPEC.requires.server_args
    # what --kv-cache-dtype / --speculative-draft-kv-cache-dtype may name; None: the
    # draft's cache follows the target's
    assert args["kv_cache_dtype"] == {"auto", "bfloat16", "fp8_e4m3"}
    assert args["speculative_draft_kv_cache_dtype"] == {
        None,
        "auto",
        "bf16",
        "bfloat16",
        "fp8_e4m3",
    }
    for name in ("fp8_e5m2", "mxfp8", "int8", "fp4_e4m3_block16"):
        assert name not in args["kv_cache_dtype"]
        assert name not in args["speculative_draft_kv_cache_dtype"]


# (--kv-cache-dtype, --speculative-draft-kv-cache-dtype) -> (target, draft) in FP8
KV_MIXES = [
    ("auto", None, (False, False)),
    ("fp8_e4m3", "bf16", (True, False)),
    ("bfloat16", "fp8_e4m3", (False, True)),
    ("fp8_e4m3", "fp8_e4m3", (True, True)),
]


@pytest.mark.parametrize("kv,draft_kv,fp8", KV_MIXES)
def test_the_targets_and_the_drafts_kv_dtype_are_chosen_apart(kv, draft_kv, fp8):
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

    args = q38.SPEC.requires.server_args
    assert kv in args["kv_cache_dtype"]
    assert draft_kv in args["speculative_draft_kv_cache_dtype"]
    # the dtypes SGLang gives the two pools, then the build each pool gets
    for is_draft, want in enumerate(fp8):
        _, dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=kv, quant_config=None, model_dtype=torch.bfloat16,
            is_draft_worker=bool(is_draft), is_dflash=False,
            speculative_draft_attention_backend="aiter",
            speculative_draft_kv_cache_dtype=draft_kv,
        )  # fmt: skip
        assert dtype in runner.KV_DTYPES
        kvp = _qsa_pool(kv_dtype=dtype)
        assert runner.qsa_cache_reasons(kvp, 3) == []
        assert runner.kv_is_fp8(kvp, 3) is want


def test_native_fp8_is_refused():
    fp8 = _replace(VL, quantization_config=FP8_QUANT)
    assert q38._block_fp8(fp8) is True and q38._supported_format(fp8) is None
    assert _config_reasons(fp8) == ["needs the Quark MXFP4 checkpoint"]
    with pytest.raises(ValueError, match="MXFP4"):
        runner._Base("cpu", 0, None, block_fp8=True)


def test_the_rope_table_is_sglangs_f32_one():
    table = torch.zeros(128, 64)
    rope = SimpleNamespace(cos_sin_cache=table)
    assert q38._rope_reasons(rope) == [] and q38._cos_sin(rope)() is table
    assert len(q38._rope_reasons(SimpleNamespace(cos_sin_cache=table.to(torch.bfloat16)))) == 1  # fmt: skip
    assert len(q38._rope_reasons(SimpleNamespace())) == 1
    with pytest.raises(AssertionError):
        packing.global_ptr_row(*[table.to(torch.bfloat16)] * 8)


# ---------------------------------------------------------------- layer views
def _meta(*shape, dtype=torch.bfloat16, **attrs):
    t = torch.empty(*shape, dtype=dtype, device="meta")
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


def _fp8(n, k, scale=True):
    """A Quark W8A8 linear as SGLang keeps it on gfx1250: the (16, 16)-shuffled
    [N, K] weight behind a transposed view, F32 per-channel scales."""
    return SimpleNamespace(
        weight=_meta(n, k, dtype=torch.float8_e4m3fn).t(),
        weight_scale=_meta(n, dtype=torch.float32) if scale else None,
    )


def _w(*shape, dtype=torch.bfloat16):
    return SimpleNamespace(weight=_meta(*shape, dtype=dtype))


def _hc():
    return SimpleNamespace(
        hc_norm=_w(10240),
        input_mix_weight_down=_w(320, 10240),
        input_mix_weight_up=_w(10240, 320),
        block_inject_weight=_w(4, 10240),
    )


def _experts():
    """AITER's gfx1250 A8W4 layout: GUGU rows, tile shuffle, n32k4 scales."""
    E = 513
    return SimpleNamespace(
        num_fused_shared_experts=1,
        moe_runner_config=SimpleNamespace(activation="silu"),
        w13_weight=_meta(E, 1536, 1280, dtype=torch.uint8, is_shuffled=True),
        w2_weight=_meta(E, 2560, 384, dtype=torch.uint8, is_shuffled=True),
        w13_weight_scale=_meta(E, 48, 2560, dtype=torch.uint8),
        w2_weight_scale=_meta(E, 80, 768, dtype=torch.uint8),
    )


def _layer(kind, ple=False, **changes):
    layer = SimpleNamespace(
        attn_hyper_connection=_hc(),
        mlp_hyper_connection=_hc(),
        mlp=SimpleNamespace(
            experts=_experts(), gate=_w(512, 2560), shared_expert_gate=_w(1, 2560)
        ),
        ple=None,
    )
    if kind == "gdn":
        layer.linear_attn = SimpleNamespace(
            in_proj_qkvz=_fp8(16384, 2560),
            in_proj_ba=_fp8(96, 2560),
            _fused_in_proj_weight=_meta(16512, 2560, dtype=torch.float8_e4m3fn),
            _fused_in_proj_scale=_meta(16512, 1, dtype=torch.float32),
            _fused_in_proj_qkvz_width=16384,
            _fused_in_proj_ba_width=96,
            out_proj=_fp8(2560, 6144),
            A_log=_meta(48, dtype=torch.float32),
            dt_bias=_meta(48),
            conv1d=_w(10240, 1, 4),
            norm=_w(128),
        )
    else:
        layer.is_qsa = True
        layer.qkv_proj = _fp8(13312, 2560)
        layer.o_proj = _fp8(2560, 6144)
        layer.q_norm, layer.k_norm = _w(256), _w(256)
        layer.indexer = SimpleNamespace(
            index_qk_proj=_fp8(640, 2560), q_layernorm=_w(128), k_layernorm=_w(128)
        )
        layer.rotary_emb = SimpleNamespace(cos_sin_cache=_meta(262528, 64, dtype=torch.float32))  # fmt: skip
    if ple:
        layer.ple = SimpleNamespace(
            key_proj=_w(10240, 2560),
            value_proj=_w(2560, 2560),
            norm_key=_w(10240),
            norm_query=_w(10240),
            norm_conv=_w(10240),
            conv1d=_w(10240, 1, 4),
            ple_embedding=SimpleNamespace(
                ngram_embedding=SimpleNamespace(
                    weight=_meta(1000, 160, dtype=torch.float8_e4m3fn),
                    weight_scale=_meta(1),
                )
            ),
        )
    for path, value in changes.items():
        owner, name = layer, path
        while "." in name:
            head, name = name.split(".", 1)
            owner = getattr(owner, head)
        setattr(owner, name, value)
    return layer


@pytest.fixture(autouse=True)
def _sglang_preshuffles(monkeypatch):
    """On gfx1250 SGLang pre-shuffles every FP8 linear of these widths for AITER's
    bpreshuffle GEMM (the probe reads the device, so a CPU process says no)."""
    from sglang.srt.layers.quantization import fp8_utils

    monkeypatch.setattr(
        fp8_utils, "use_aiter_bpreshuffle_gemm", lambda n: n % 64 == 0 or n % 96 == 0
    )


def test_the_views_accept_sglangs_gfx1250_layouts():
    assert weights.layer_reasons(_layer("gdn"), 0, "gdn") == []
    assert weights.layer_reasons(_layer("gdn", ple=True), 1, "gdn") == []
    assert weights.layer_reasons(_layer("qsa"), 3, "qsa") == []
    assert weights.ngram_reasons(_layer("gdn", ple=True).ple) == []
    assert weights.mixer_reasons(_hc()) == []


@pytest.mark.parametrize(
    "kind, changes",
    [
        ("gdn", {"mlp.experts.num_fused_shared_experts": 0}),
        (
            "gdn",
            {
                "mlp.experts.w13_weight": _meta(
                    513, 1536, 1280, dtype=torch.uint8, is_shuffled=False
                )
            },
        ),  # fmt: skip
        ("gdn", {"mlp.experts.moe_runner_config": SimpleNamespace(activation="situ")}),
        # gfx950's e8m0_shuffle scale layout: not the n32k4 of the A8W4 branch
        (
            "gdn",
            {"mlp.experts.w13_weight_scale": _meta(513, 1536, 80, dtype=torch.uint8)},
        ),  # fmt: skip
        (
            "gdn",
            {"mlp.experts.w2_weight_scale": _meta(513, 2560, 24, dtype=torch.uint8)},
        ),  # fmt: skip
        ("gdn", {"linear_attn._fused_in_proj_weight": None}),
        (
            "gdn",
            {
                "linear_attn._fused_in_proj_weight": _meta(
                    16480, 2560, dtype=torch.float8_e4m3fn
                )
            },
        ),  # fmt: skip
        ("gdn", {"linear_attn._fused_in_proj_ba_width": 128}),
        ("gdn", {"linear_attn.out_proj": _fp8(2560, 6144, scale=False)}),
        ("gdn", {"linear_attn.out_proj": _w(2560, 6144)}),
        ("gdn", {"linear_attn.A_log": _meta(48)}),
        ("gdn", {"linear_attn.dt_bias": _meta(48, dtype=torch.float32)}),
        ("gdn", {"linear_attn.conv1d": _w(10240, 4)}),
        ("gdn", {"attn_hyper_connection.hc_norm": _w(10240, dtype=torch.float32)}),
        ("qsa", {"indexer.index_qk_proj": _fp8(640, 1280)}),
        ("qsa", {"q_norm": _w(128)}),
        ("qsa", {"mlp.gate": _w(256, 2560)}),
        ("qsa", {"mlp.shared_expert_gate": _w(2560)}),
    ],
    ids=[
        "no fused shared expert",
        "unshuffled experts",
        "another activation",
        "gfx950 gate/up scale layout",
        "gfx950 down scale layout",
        "no packed in_proj",
        "unpadded packed in_proj",
        "padded b / a rows",
        "dequantized projection",
        "bf16 projection",
        "bf16 A_log",
        "f32 dt_bias",
        "conv weight",
        "f32 norm",
        "index projection",
        "q norm",
        "router",
        "shared gate",
    ],
)
def test_each_other_layout_is_refused(kind, changes):
    assert len(weights.layer_reasons(_layer(kind, **changes), 3, kind)) == 1


def test_a_linear_sglang_does_not_preshuffle_is_refused(monkeypatch):
    from sglang.srt.layers.quantization import fp8_utils

    monkeypatch.setattr(fp8_utils, "use_aiter_bpreshuffle_gemm", lambda n: False)
    reasons = weights.layer_reasons(_layer("qsa"), 3, "qsa")
    assert len(reasons) == 3 and all("pre-shuffle" in r for r in reasons)


def test_block_fp8_views_are_refused():
    assert len(weights.layer_reasons(_layer("gdn"), 0, "gdn", block_fp8=True)) == 1
    with pytest.raises(AssertionError):
        weights.layer_views(_layer("gdn"), 0, "gdn", {}, set(), block_fp8=True)


def _real(t):
    """A meta tensor as a CPU one of its shape (zeros): a view has an address."""
    out = torch.zeros(t.shape, dtype=t.dtype)
    for k in ("is_shuffled",):
        if hasattr(t, k):
            setattr(out, k, getattr(t, k))
    return out


def _small_layer(kind, ple=False):
    """``_layer`` with CPU tensors, the experts cut to 2 (the views are aliases)."""
    layer = _layer(kind, ple)
    ex = layer.mlp.experts
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        setattr(ex, name, _real(getattr(ex, name)[:2]))

    def walk(obj):
        for k, v in list(vars(obj).items()):
            if isinstance(v, torch.Tensor) and v.device.type == "meta":
                real = _real(v.t()).t() if v.dtype == torch.float8_e4m3fn and v.dim() == 2 and not v.is_contiguous() else _real(v)  # fmt: skip
                setattr(obj, k, real)
            elif isinstance(v, SimpleNamespace):
                walk(v)

    walk(layer)
    return layer


@pytest.mark.parametrize("kind, ple", [("gdn", False), ("gdn", True), ("qsa", False)])
def test_every_view_is_sglangs_own_storage(kind, ple):
    layer = _small_layer(kind, ple)
    params = set()

    def collect(obj):
        for v in vars(obj).values():
            if isinstance(v, torch.Tensor):
                params.add(v.untyped_storage().data_ptr())
            elif isinstance(v, SimpleNamespace):
                collect(v)

    collect(layer)
    copies = {}
    views = weights.layer_views(layer, 1 if ple else 0, kind, copies, params)
    assert copies == {}  # nothing is packed or copied on gfx1250
    la = getattr(layer, "linear_attn", None)
    if kind == "gdn":
        assert views["ip"] is la._fused_in_proj_weight and views["ip_s"].shape == (
            16512,
        )
        # SGLang's F32 A_log itself (the kernel evaluates exp, as SGLang's does)
        assert views["a_log"].data_ptr() == la.A_log.data_ptr()
        assert views["a_log"].dtype == torch.float32
        assert views["conv_w"].shape == (10240, 4)
        assert views["out"].shape == (2560, 6144) and views["out"].is_contiguous()
        row = packing.gdn_ptr_row(views, torch.zeros(4, 10240, 3), torch.zeros(4, 48, 128, 128))  # fmt: skip
        assert row[LY.P_IP] == la._fused_in_proj_weight.data_ptr()
        assert row[LY.P_NEG_A] == la.A_log.data_ptr()
        assert row[LY.P_CONV_W] == la.conv1d.weight.data_ptr()
        assert row[LY.P_OUT] == la.out_proj.weight.data_ptr()
        if ple:
            packing.add_ple_ptrs(row, views["ple"], torch.zeros(4, 10240, 9, dtype=torch.bfloat16))  # fmt: skip
            assert row[LY.P_PLE_W] == layer.ple.key_proj.weight.data_ptr()
            assert row[packing.P_PLE_WV] == layer.ple.value_proj.weight.data_ptr()
    else:
        bf = dict(dtype=torch.bfloat16)
        row = packing.qsa_ptr_row(
            views, torch.zeros(8, 2, 256, **bf), torch.zeros(8, 2, 256, **bf),
            torch.zeros(16, 1, 128, **bf), torch.zeros(2, 1, 128, **bf), rp_store=True,
        )  # fmt: skip
        assert row[LY.P_IP] == layer.qkv_proj.weight.data_ptr()
        assert row[LY.P_IP2] == layer.indexer.index_qk_proj.weight.data_ptr()
        assert row[LY.P_RP_STORE] == 1
    assert row[LY.P_ROUTER] == layer.mlp.gate.weight.data_ptr()
    assert row[packing.P_SGATE] == layer.mlp.shared_expert_gate.weight.data_ptr()
    assert row[LY.P_GU] == layer.mlp.experts.w13_weight.data_ptr()
    assert row[LY.P_HCA_DOWN] == layer.attn_hyper_connection.input_mix_weight_down.weight.data_ptr()  # fmt: skip
    assert len(row) == LY.N_PTR and max(packing.P_SGATE, packing.P_PLE_WV) < LY.N_PTR


def test_the_mtp_draft_views_are_checked():
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[_layer("qsa")], hyper_connection_mixer=_hc()),
        pre_fc_norm_embedding=_w(2560),
        pre_fc_norm_hidden=_w(10240),
        fc_embedding=_w(2560, 2560),
        fc_hidden=_w(2560, 2560),
    )
    assert weights.mtp_reasons(lm) == []
    lm.fc_hidden = None
    assert len(weights.mtp_reasons(lm)) == 1
    assert len(weights.mtp_reasons(lm, block_fp8=True)) >= 1


# ---------------------------------------------------------------- AITER's layouts
def _aiter():
    try:
        from aiter.ops.shuffle import (
            moe_shuffle_scale,
            moe_shuffle_weight,
            shuffle_weight,
        )
    except Exception as e:  # noqa: BLE001 - no AITER, or no ROCm to import it on
        pytest.skip(f"AITER does not import: {type(e).__name__}: {e}")
    return shuffle_weight, moe_shuffle_weight, moe_shuffle_scale


def _bytes(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)


@pytest.mark.parametrize("rows, kbytes", [(2560, 6144), (16512, 2560), (13312, 2560), (640, 2560)])  # fmt: skip
def test_unshuffle16_inverts_aiters_fp8_shuffle(rows, kbytes):
    shuffle_weight, _, _ = _aiter()
    w = _bytes(rows, kbytes, seed=rows)
    shuffled = shuffle_weight(w.clone(), (16, 16))
    assert not torch.equal(shuffled.view(torch.uint8), w)
    assert torch.equal(packing.unshuffle16(shuffled), w)


def test_the_expert_views_invert_sglangs_gfx1250_load():
    # what quark_w4a4_mxfp4_moe.py does on gfx1250 to the checkpoint's padded
    # [E, 2 x 768, 1280] / [E, 2560, 384] FP4 bytes and their E8M0 scales
    _, moe_shuffle_weight, moe_shuffle_scale = _aiter()
    E, I, IP = 2, LY.MOE_INTER_PAD - 128, LY.MOE_INTER_PAD
    assert I == 640
    w13, w2 = _bytes(E, 2 * IP, 1280, seed=1), _bytes(E, 2560, IP // 2, seed=2)
    s13, s2 = _bytes(E, 2 * IP, 80, seed=3), _bytes(E, 2560, IP // 32, seed=4)
    # the pad: gate / up rows 640..767 and the down K 640..767 are zero
    w13[:, I:IP] = 0
    w13[:, IP + I :] = 0
    w2[:, :, I // 2 :] = 0
    m = {
        "gu": moe_shuffle_weight(w13.clone(), is_guinterleave=True, gate_up=True).view(
            torch.uint8
        ),  # fmt: skip
        "dn": moe_shuffle_weight(w2.clone()).view(torch.uint8),
        "gu_s": moe_shuffle_scale(
            s13.clone(), experts_cnt=E, is_guinterleave=True, gate_up=True
        ).view(torch.uint8),  # fmt: skip
        "dn_s": moe_shuffle_scale(s2.clone(), experts_cnt=E).view(torch.uint8),
    }
    assert tuple(m["gu"].shape[1:]) == (LY.GU_ROWS, 1280)
    assert tuple(m["gu_s"].shape[1:]) == (LY.GU_SR, 2560)
    assert tuple(m["dn_s"].shape[1:]) == (LY.DN_SR, LY.DN_K)
    for e in range(E):
        gate, up, down, gs, us, ds = packing.unshuffle_moe_expert(m, e)
        assert torch.equal(gate, w13[e, :I]) and torch.equal(up, w13[e, IP : IP + I])
        assert torch.equal(down, w2[e, :, : I // 2])
        assert torch.equal(gs, s13[e, :I]) and torch.equal(us, s13[e, IP : IP + I])
        assert torch.equal(ds, s2[e, :, : I // 32])
        assert packing.moe_padding_is_zero(m, e)


# ---------------------------------------------------------------- pools
FP8_KV = torch.float8_e4m3fn


def _qsa_pool(ring=8, reqs=4, kv_dtype=torch.bfloat16, v_dtype=None, comp=torch.bfloat16):  # fmt: skip
    bf = dict(dtype=torch.bfloat16)
    return SimpleNamespace(
        qsa_rope_position_buffer=torch.zeros(reqs * ring, 3, dtype=torch.int64),
        qsa_num_request_slots=reqs,
        get_key_buffer=lambda i: torch.zeros(64, 2, 256, dtype=kv_dtype),
        get_value_buffer=lambda i: torch.zeros(64, 2, 256, dtype=v_dtype or kv_dtype),
        get_qsa_key_state_buffer=lambda i: torch.zeros(reqs * ring, 1, 128, **bf),
        get_qsa_compressed_k_buffer=lambda i: torch.zeros(16, 1, 128, dtype=comp),
    )


def test_the_index_key_ring_must_hold_eight_slots():
    assert runner.RING == 8 and MonoBuild(plan="qsa", nreq=1, ntok=4).ring == 8
    assert runner.qsa_cache_reasons(_qsa_pool(), 3) == []
    reasons = runner.qsa_cache_reasons(_qsa_pool(ring=4), 3)
    assert len(reasons) == 1 and "ring of 4 slots" in reasons[0]
    assert len(runner.qsa_cache_reasons(_qsa_pool(kv_dtype=torch.float32), 3)) == 2


def test_the_live_pool_chooses_the_kv_dtype():
    assert not MonoBuild(plan="qsa", nreq=1, ntok=4).kv_fp8
    for dtype, fp8 in ((torch.bfloat16, False), (FP8_KV, True)):
        kvp = _qsa_pool(kv_dtype=dtype)
        assert runner.qsa_cache_reasons(kvp, 3) == []
        assert runner.kv_is_fp8(kvp, 3) is fp8
        key = MonoBuild(plan="qsa", nreq=1, ntok=4, kv_fp8=fp8)
        assert LY.kv_bytes(key) == dtype.itemsize
        # its own launcher: the dtype is a field of the kernel cache key
        assert dict(key_tuple(key, "digest"))["kv_fp8"] is fp8


def test_other_kv_caches_are_refused():
    # MI300's E4M3 (another bias), another FP8, K and V that differ
    for dtype in (torch.float8_e4m3fnuz, torch.float8_e5m2):
        assert len(runner.qsa_cache_reasons(_qsa_pool(kv_dtype=dtype), 3)) == 2
    mixed = _qsa_pool(kv_dtype=FP8_KV, v_dtype=torch.bfloat16)
    reasons = runner.qsa_cache_reasons(mixed, 3)
    assert len(reasons) == 1 and "K is" in reasons[0]
    # the index keys stay bf16 (--qsa-indexer-dtype)
    reasons = runner.qsa_cache_reasons(_qsa_pool(kv_dtype=FP8_KV, comp=FP8_KV), 3)
    assert len(reasons) == 1 and "compressed index keys" in reasons[0]


def _gdn_cache(ssm_dtype=torch.bfloat16, snapshots=True, rows=2):
    bf = dict(dtype=torch.bfloat16)
    return SimpleNamespace(
        conv=[torch.zeros(4, 10240, 3, **bf)],
        temporal=torch.zeros(4, 48, 128, 128, dtype=ssm_dtype),
        # the verify scratch: a state and a conv window per (request row, draft token)
        intermediate_ssm=torch.zeros(rows, 4, 48, 128, 128, dtype=ssm_dtype)
        if snapshots
        else None,  # fmt: skip
        intermediate_conv_window=[torch.zeros(rows, 4, 10240, 3, **bf)]
        if snapshots
        else None,  # fmt: skip
    )


def _verify_runner(kinds):
    r = runner.VerifyRunner.__new__(runner.VerifyRunner)
    r.kinds, r.L = kinds, 4
    return r


def _pools(cache, reqs=4):
    kvp = _qsa_pool(reqs=reqs)
    bf = dict(dtype=torch.bfloat16)
    ple = SimpleNamespace(
        layer_cache=lambda i: torch.zeros(4, 10240, 9, **bf),
        layer_intermediate_cache=lambda i: torch.zeros(2, 4, 10240, 9, **bf),
    )
    state = SimpleNamespace(mamba2_layer_cache=lambda i: cache)
    kvp.layer_router = SimpleNamespace(
        read=lambda i, what="kv": SimpleNamespace(
            view=state if what == "state" else ple, view_layer_id=i
        )
    )
    rtp = SimpleNamespace(
        req_index_to_mamba_index_mapping=torch.zeros(reqs, dtype=torch.int32),
        req_to_token=torch.zeros(reqs, 64, dtype=torch.int32),
        ngram_pool=SimpleNamespace(
            context=torch.zeros(4, 2, dtype=torch.int64),
            intermediate_context=torch.zeros(2, 4, 2, dtype=torch.int64),
        ),
    )
    return rtp, kvp


def test_the_pools_of_the_monokernel_flag_are_taken():
    r = _verify_runner(["gdn", "gdn", "gdn", "qsa"])
    rtp, kvp = _pools(_gdn_cache())
    assert r.cache_reasons(rtp, kvp, 2) == []


def test_every_qsa_layer_has_one_kv_dtype():
    r = _verify_runner(["gdn", "qsa", "qsa"])
    rtp, kvp = _pools(_gdn_cache())
    kvp.get_key_buffer = kvp.get_value_buffer = lambda i: torch.zeros(
        64, 2, 256, dtype=FP8_KV if i == 1 else torch.bfloat16
    )
    reasons = r.cache_reasons(rtp, kvp, 2)
    assert len(reasons) == 1 and "differ in dtype" in reasons[0]


def test_an_f32_ssm_pool_is_refused():
    r = _verify_runner(["gdn"])
    rtp, kvp = _pools(_gdn_cache(ssm_dtype=torch.float32))
    reasons = r.cache_reasons(rtp, kvp, 1)
    assert len(reasons) == 1 and "--mamba-ssm-dtype bfloat16" in reasons[0]


def test_a_pool_without_the_per_token_snapshots_is_refused():
    # SGLang's default here (the lossless (u, k, g) tuple verify) keeps none
    r = _verify_runner(["gdn"])
    rtp, kvp = _pools(_gdn_cache(snapshots=False))
    reasons = r.cache_reasons(rtp, kvp, 1)
    assert len(reasons) == 1 and "--enable-amd-monokernel" in reasons[0]


def test_more_requests_than_scratch_rows_are_refused():
    r = _verify_runner(["gdn"])
    rtp, kvp = _pools(_gdn_cache(rows=2))
    assert len(r.cache_reasons(rtp, kvp, 3)) >= 1


# ---------------------------------------------------------------- launches
def test_a_verify_is_thirteen_launches_of_the_48_layers():
    kinds = ["qsa" if t == "full_attention" else "gdn" for t in TEXT.layer_types]
    plans = runner.launch_plans(kinds)
    assert len(plans) == 13
    assert plans[0] == ("gdn", [0]) and plans[1] == ("gdn,gdn,qsa", [1, 2, 3])
    assert all(p == "gdn,gdn,gdn,qsa" for p, _ in plans[2:])
    assert [i for _, ids in plans for i in ids] == list(range(48))


def test_the_verify_keys_carry_the_gfx1250_pool_contract():
    r = _verify_runner(["gdn", "gdn", "gdn", "qsa"])
    r.plans = runner.launch_plans(r.kinds)
    r.eos_token_id, r.fault_site, r.fault_after = 248044, 0, 0
    keys = r.keys(2, dict(ring=8, ssm_bf16=True, rtt_stride=262208))
    assert [k.plan for k in keys] == ["gdn", "gdn,gdn,qsa"]
    assert keys[0].prelude and keys[0].first_src == "embed" and not keys[0].ple_first
    assert keys[1].ple_first and keys[1].final_mix and keys[1].first_src == "global"
    assert all(
        k.seq_p0 and k.ring == 8 and k.ssm_bf16 and not k.block_fp8 for k in keys
    )
    assert all(k.nreq == 2 and k.ntok == 4 for k in keys)
    pairs = dict(key_tuple(keys[1], "digest"))
    assert pairs["ring"] == 8 and pairs["ssm_bf16"] is True


def test_the_hand_offs_of_5_to_16_rows_are_codes():
    names = ("og_codes", "mixx_codes")
    assert runner.CODES == dict.fromkeys(names, True)
    for name in names:
        # 5 .. 16 rows only: a launch of 4 rows keeps bf16
        for r, coded in ((1, False), (2, True), (3, True), (4, True)):
            key = MonoBuild(plan="gdn", nreq=r, ntok=4, **{name: True})
            assert getattr(LY, name)(key) is coded
            assert not getattr(LY, name)(MonoBuild(plan="gdn", nreq=r, ntok=4))


def test_the_tables_are_layer_rows_then_globals_then_the_final_mixer():
    # B1's contract (harness.py): row n_layers the G_* globals, row n_layers + 1
    # the final mixer's (zeros in a launch that does not end with it)
    final = {k: torch.zeros(4) for k in ("norm", "down", "up")}
    frow = packing.mixer_ptr_row(final)
    assert len(frow) == LY.N_PTR and frow[LY.P_HCA_NORM] == final["norm"].data_ptr()
    assert frow[LY.P_HCA_INJ] == 0  # the model-level mixer has no combine


# ---------------------------------------------------------------- the draft
class _DraftRunner:
    L_ext, max_reqs = q38.TOKENS, q38.MAX_R
    block_fp8 = False

    def __init__(self):
        self.launched, self.mtp_state = [], "unset"

    def launch(self, fb, hidden_states, mtp_state):
        self.launched.append((fb.forward_mode.name, int(fb.batch_size)))
        self.mtp_state = mtp_state
        return "x", "hc"


class _MtpLm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ran, self.lm_head = [], "lm_head"

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        self.ran.append(forward_batch.forward_mode.name)
        return "the model's forward"

    def logits_processor(self, input_ids, x, lm_head, fb):
        return SimpleNamespace(x=x)

    def _set_hc_logits_hidden_states(self, out, hc, fb):
        out.hidden_states = hc


def _step(mode, R, rows):
    return SimpleNamespace(
        forward_mode=ForwardMode[mode],
        batch_size=R,
        input_ids=torch.zeros(rows, dtype=torch.int64),
        spec_info=SimpleNamespace(
            hidden_states=torch.zeros(rows, HC_DIM, dtype=torch.bfloat16)
        ),  # fmt: skip
    )


@pytest.mark.parametrize("shared", [True, False])
def test_the_draft_keeps_sglangs_index_sharing(monkeypatch, shared):
    # gfx1250: the draft extend launch publishes each request's selection into
    # SGLang's buffer and the draft decode launches read it, as SGLang's own
    # draft does (gfx950's MXFP4 draft turns the sharing off instead)
    lm, dr = _MtpLm(), _DraftRunner()
    draft = mtp._Draft(lm, dr)
    assert draft.shares_indices
    mtp._route_draft_steps(lm, draft)
    state = SimpleNamespace(indices=object(), captured_len=object())
    monkeypatch.setattr(mtp, "_step_backend", lambda: "qsa")
    monkeypatch.setattr(mtp, "_mtp_sparse_indices", lambda: state if shared else None)
    for mode, tokens in (("DRAFT_EXTEND_V2", q38.TOKENS), ("DECODE", 1)):
        for R in range(1, q38.MAX_R + 1):
            fb = _step(mode, R, R * tokens)
            lm.forward(fb.input_ids, "p", fb)
            want = (state.indices, state.captured_len) if shared else None
            assert dr.mtp_state == want
    assert lm.ran == [] and len(dr.launched) == 2 * q38.MAX_R
    # a step past the launch's requests is SGLang's
    fb = _step("DECODE", q38.MAX_R + 1, q38.MAX_R + 1)
    assert lm.forward(fb.input_ids, "p", fb) == "the model's forward"


def _real_draft(monkeypatch, dtype=torch.bfloat16, reqs=1):
    """(a gfx1250 draft runner on CPU tensors, a step maker) over a small pool."""
    from sglang.srt.model_executor import forward_context

    rtp = SimpleNamespace(req_to_token=torch.zeros(4, 64, dtype=torch.int32))
    kvp = _qsa_pool(kv_dtype=dtype)
    monkeypatch.setattr(forward_context, "get_req_to_token_pool", lambda: rtp)
    monkeypatch.setattr(forward_context, "get_token_to_kv_pool", lambda: kvp)
    monkeypatch.setattr(packing, "mtp_rows", lambda views, *a: [a[-1]] * 3)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    cos = torch.zeros(8, 64)
    dr = runner.DraftRunner(
        views={}, embed_w=torch.zeros(4, 4), cos_sin=lambda: cos,
        layer_id=0, ntok_extend=4, max_reqs=reqs, eos_token_id=0, device="cpu",
    )  # fmt: skip

    def step(mode, R, rows):
        fb = _step(mode, R, rows)
        i64 = dict(dtype=torch.int64)
        fb.positions, fb.out_cache_loc = torch.arange(rows), torch.arange(rows)
        fb.req_pool_indices, fb.seq_lens = torch.ones(R, **i64), torch.ones(R, **i64)
        return fb

    return dr, step


@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8_KV], ids=["bf16", "fp8"])
def test_a_draft_step_is_built_for_the_drafts_own_kv_cache(monkeypatch, dtype):
    dr, step = _real_draft(monkeypatch, dtype)
    _, key = dr.prepare_step(step("DRAFT_EXTEND_V2", 1, 4))
    assert key.first_src == "mtp" and key.kv_fp8 is (dtype == FP8_KV)


class _Ops(TorchDispatchMode):
    """The tensor operations but views: each is a launch of its own on the device."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not func.is_view:
            self.names.append(func.name())
        return func(*args, **(kwargs or {}))


def _recorded(monkeypatch, r):
    """The arguments of ``r``'s launches, as they are issued."""
    got = []
    monkeypatch.setattr(r, "_launch", lambda key, *args: got.append((key, *args)))
    return got


def test_a_draft_step_reads_new_inputs_in_place_and_captured(monkeypatch):
    """A chain step's token ids and hidden states are new tensors in every step, and a
    capture allocates them elsewhere than its warmup: the launch takes the addresses as
    arguments, runs on the warmup's table, and is the step's only operation."""
    dr, step = _real_draft(monkeypatch, reqs=3)
    got = _recorded(monkeypatch, dr)
    fb = step("DECODE", 3, 3)
    dr.launch(fb, fb.spec_info.hidden_states)  # the warmup
    table = got[0][3]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    kept = []
    for _ in range(3):
        fb.input_ids = torch.arange(3).view(3, 1)
        hidden = torch.ones(3, HC_DIM, dtype=torch.bfloat16)
        kept.append((fb.input_ids, hidden))  # alive: every step has other addresses
        with _Ops() as ops:
            dr.launch(fb, hidden)
        assert ops.names == []
        key, h_in, h_out, ptab, scratch, epoch, ids = got[-1]
        assert (h_in, ids) == (hidden.data_ptr(), fb.input_ids.data_ptr())
        assert ptab == table and h_out == dr.hc_bufs[0].data_ptr()
        assert key.mtp_args and key.steps == "own_end"
        assert scratch == dr.scratch[3, 3].data_ptr() and epoch == dr.epoch.data_ptr()
    assert len(dr._tables) == 1


def test_a_draft_step_writes_the_buffer_it_does_not_read(monkeypatch):
    dr, step = _real_draft(monkeypatch, reqs=2)
    got = _recorded(monkeypatch, dr)
    fb = step("DECODE", 2, 2)
    _, hc = dr.launch(fb, fb.spec_info.hidden_states)
    for i in (1, 0, 1):  # each step on the output of the one before
        read = hc.data_ptr()
        _, hc = dr.launch(fb, hc)
        assert got[-1][1] == read and hc.data_ptr() == dr.hc_bufs[i].data_ptr() != read
    _, hc = dr.launch(fb, dr.hc_bufs[0][2:4])  # rows in the middle of a buffer
    assert hc.data_ptr() == dr.hc_bufs[1].data_ptr()


def test_a_draft_step_copies_an_input_it_cannot_read_in_place(monkeypatch):
    dr, step = _real_draft(monkeypatch, reqs=3)
    got = _recorded(monkeypatch, dr)
    fb = step("DECODE", 3, 3)
    fb.input_ids = torch.arange(6).view(3, 2)[:, 0]  # every other element
    hidden = torch.ones(6, HC_DIM, dtype=torch.bfloat16)[::2]
    dr.launch(fb, hidden)
    assert got[-1][1] == dr.hin_buf.data_ptr() and got[-1][-1] == dr.ids_buf.data_ptr()
    assert dr.ids_buf[:3].tolist() == [0, 2, 4] and bool((dr.hin_buf[:3] == 1).all())


def test_only_the_last_launch_of_a_step_moves_the_step_on(monkeypatch):
    """Each workgroup's step moves on once a step: in the verify's last launch, in every
    draft launch (``_issued`` steps through both); no operation of the host does it."""
    with _Ops() as ops:
        issued, _keep = _issued(q38.MAX_R)
    assert not [n for n in ops.names if "add" in n or "copy" in n]
    for R in range(1, q38.MAX_R + 1):
        verify = [k.steps for who, k, _ in issued if who == "verify" and k.nreq == R]
        assert verify == ["own"] * (len(verify) - 1) + ["own_end"]
        draft = [k.steps for who, k, _ in issued if who == "draft" and k.nreq == R]
        assert draft == ["own_end"] * 2
    assert LY.EPOCH_OWN >= 8 and LY.EPOCH_WORDS >= LY.EPOCH_OWN + 2 * BLOCKS


def test_a_build_refuses_an_unknown_step_source():
    kw = dict(plan="qsa", nreq=1, ntok=1)
    assert MonoBuild(**kw).steps == "host" and not MonoBuild(**kw).mtp_args
    with pytest.raises(ValueError, match="steps"):
        MonoBuild(**kw, steps="gpu")
    with pytest.raises(ValueError, match="MTP launch"):
        MonoBuild(**kw, mtp_args=True)


def test_building_the_draft_leaves_the_sharing_flag_alone():
    import inspect

    src = inspect.getsource(mtp._build)
    assert (
        "if not block_fp8 and not GFX1250:" in src
        and "_turn_off_mtp_index_share" in src
    )


# ---------------------------------------------------------------- the scratch
def _issued(max_reqs):
    """(runner, build key, scratch address) of every launch that steps of 1 .. ``max_reqs``
    requests issue: a verify, a draft extend and a draft decode each."""
    got = []
    kw = dict(
        embed_w=None, cos_sin=None, eos_token_id=0, device="cpu", max_reqs=max_reqs
    )
    kinds = ["gdn", "gdn", "gdn", "qsa"] * 12
    verify = runner.VerifyRunner(
        kinds=kinds, layers={}, final={}, ngram={}, ntok=q38.TOKENS, **kw
    )
    draft = runner.DraftRunner(views={}, layer_id=0, ntok_extend=q38.TOKENS, **kw)
    table = SimpleNamespace(data_ptr=lambda: 0)

    def draft_key(fb, *_):
        R = fb.batch_size
        return table, draft._build_key(
            plan="qsa", nreq=R, ntok=fb.input_ids.numel() // R, final_mix=True,
            first_src="mtp", mtp_index_stride=1, steps="own_end",
        )  # fmt: skip

    n = len(verify.plans)
    verify.prepare_step = lambda fb, pos: ([table] * n, verify.keys(fb.batch_size, {}))
    draft.prepare_step = draft_key
    for who, r in (("verify", verify), ("draft", draft)):
        r._launch = lambda key, h, out, tab, scratch, *_, who=who: got.append(
            (who, key, scratch)
        )
    for R in range(1, max_reqs + 1):
        rows = R * q38.TOKENS
        verify.launch(SimpleNamespace(batch_size=R, input_ids=torch.zeros(rows)), None)
        for S in (rows, R):
            ids = torch.zeros(S, dtype=torch.int64)
            hidden = torch.zeros(S, HC_DIM, dtype=torch.bfloat16)
            draft.launch(SimpleNamespace(batch_size=R, input_ids=ids), hidden)
    return got, (verify, draft)  # (the runners own the buffers)


def _regions(key, scratch):
    """Name -> (first, end) byte address of the launch's mailbox regions."""
    at = LY.scratch_layout(len(key.layers) + 2, key.rows, key.nreq)[0]
    size = {n: 8 * p for n, p in LY.region_pairs(key.rows, key.nreq)}
    size[LY.CLAIMS] = LY.DIES * LY.CLAIM_STRIDE
    return {k: (scratch + o, scratch + o + size[k.split(".", 1)[1]]) for k, o in at.items()}  # fmt: skip


def _polled(key):
    """The regions whose tags a launch waits for."""
    names = []
    for i, kind in enumerate(key.layers):
        own = "a.mixd a.injp a.mixx m.mixd m.injp m.mixx og og_amax h1 h1ssq mid dpart h2 h2ssq"  # fmt: skip
        own += " qp q kvnew" if kind == "qsa" else " ip"
        if kind == "qsa" and not (key.mtp_index_stride and key.ntok == 1):
            own += " qi cnew ilog sel cand_bl"  # (a draft decode takes the extend's selection)
        names += [f"L{i}.{n}" for n in own.split()]
    names += ["L0.ple_kv", "L0.ple_h", "L0.ple_ssq"] if key.ple_first else []
    names += ["L0.mtp_h", "L0.mtp_ssq"] if key.first_src == "mtp" else []
    return names + ([f"L{len(key.layers) + 1}.a.mixd"] if key.final_mix else [])


@pytest.mark.parametrize("max_reqs", [2, 4])
def test_no_untagged_word_lies_where_another_launch_waits_for_a_tag(max_reqs):
    # the attention hands P over as plain words (stages/qsa_attn.py): on the tags of a launch
    # of another width, whose regions lie elsewhere, one of them passes for a tag at the step
    # that has its value
    pytest.importorskip("flydsl")
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.qsa_attn import P_WORDS, PART_ROW

    issued, _keep = _issued(max_reqs)
    assert len(issued) == max_reqs * (13 + 2)
    words, tags = {}, {}
    counters = set()  # (of the down tasks: untagged words, too)
    for who, key, scratch in issued:
        width = (who, key.nreq, key.ntok)
        at = _regions(key, scratch)
        for i in (i for i, kind in enumerate(key.layers) if kind == "qsa"):
            p0 = at[f"L{i}.part"][0]
            words.setdefault(width, set()).update(
                (p0 + 4 * t * PART_ROW, p0 + 4 * (t * PART_ROW + P_WORDS))
                for t in range(key.rows)
            )
        tags.setdefault(width, set()).update((n, *at[n]) for n in _polled(key))
        counters.update(at[n] for n in at if n.endswith(LY.CLAIMS))
    assert counters
    bad = [
        (a, "on", name, "of", b)
        for a in words
        for b in tags
        if a != b
        for name, lo, hi in tags[b]
        if any(p < hi and lo < q for p, q in words[a])
    ]
    assert not bad, bad
    # a counter is in no launch's polled regions, its own width's included
    for name, lo, hi in (r for v in tags.values() for r in v):
        assert not any(p < hi and lo < q for p, q in counters), name
