# SPDX-License-Identifier: Apache-2.0
"""The producers of FP8 codes round to bf16 as those of bf16 pairs do (compiled, not run).

SGLang rounds a gated output twice: the product to fp32, that to bf16. LLVM makes one
``v_fma_mixlo_bf16`` of a multiply and a cast when the cast is the product's only use, and that
rounds once: other bits in rare values, which neither the tests on the CPU model nor most GPU
inputs show. Whether it can depends on who else reads the product, i.e. on the hand-off's
format. So the assembly of both formats has to hold as many of the fused roundings that are
not exact. (bf16 x bf16 and x 0.25 are exact in fp32: rounded once either way.)

    FLYDSL_GPU_ARCH=gfx1250 python3 -m pytest -q test_codes_rounding.py
"""

import os
import re
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [d for d in (HERE, os.path.join(HERE, "s3")) if d not in sys.path]

ON_GFX1250 = (
    torch.cuda.is_available()
    and bool(torch.version.hip)
    and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
)
needs_gfx1250_compiler = pytest.mark.skipif(
    not (ON_GFX1250 or os.environ.get("FLYDSL_GPU_ARCH") == "gfx1250"),
    reason="needs a gfx1250 GPU or FLYDSL_GPU_ARCH=gfx1250",
)


def inexact_fused(asm):
    """The ``v_fma_mixlo/hi_bf16`` of a disassembly that may round otherwise than fp32 does first."""
    n = 0
    for line in asm.splitlines():
        m = re.match(r"\s*v_fma_mix(?:lo|hi)_bf16\s+([^/]*)", line)
        if m is None:
            continue
        srcs = re.split(r",\s*", re.sub(r"\s*op_sel.*", "", m[1]).strip())[1:]
        half = re.search(r"op_sel_hi:\[(\d),(\d),(\d)\]", m[1])
        bf16 = [half is not None and half[k + 1] == "1" for k in range(2)]
        exact = srcs[2] == "neg(0)" and (all(bf16) or "0.25" in srcs[:2])
        n += not exact
    return n


def test_the_count_knows_the_operand_formats():
    fma = "\tv_fma_mixlo_bf16 v1, v2, "
    for exact, args in [
        (True, "v3, neg(0) op_sel_hi:[1,1,0] // 0000: CC40"),
        (True, "0.25, neg(0) // 0000: CC40"),
        (False, "v3, neg(0) op_sel_hi:[0,1,0] // 0000: CC40"),
        (False, "v3, neg(0) // 0000: CC40"),
        (False, "v3, v4 op_sel_hi:[1,1,0] // 0000: CC40"),
    ]:
        assert inexact_fused(fma + args) == (not exact), args


def _launch(stage, R, codes):
    if stage == "qsa":
        from s8 import build

        return build.build(R, og_codes=codes)
    if stage == "gdn":
        import core_harness as ch

        return ch.core_launch(ch.make_key(R, og_codes=codes))
    from s1 import kernels

    return kernels.build_mix(4 * R, codes=codes)


@needs_gfx1250_compiler
@pytest.mark.parametrize("R", [2, 3, 4])
@pytest.mark.parametrize("stage", ["qsa", "gdn", "mix"])
def test_codes_are_rounded_as_the_pairs_are(stage, R, tmp_path):
    import asm_stats

    fused, fp8 = [], []
    for codes in (False, True):
        cf = asm_stats.compile_only(_launch(stage, R, codes))
        st = asm_stats.kernel_stats(cf, f"{stage}{R}_{codes}", str(tmp_path))[0]
        with open(st["asm"]) as f:
            asm = f.read()
        fused.append(inexact_fused(asm))
        fp8.append(asm.count("v_cvt_pk_fp8_f32"))
    assert fp8[1] > fp8[0], "not a build with codes"
    assert fused[0] == fused[1], "a rounding of the codes was fused with its multiply"
