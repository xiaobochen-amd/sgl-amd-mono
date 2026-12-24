# SPDX-License-Identifier: Apache-2.0
"""Compile-time geometry of the Qwen3.8-Flash-Next gfx1250 (MI455) launch: the grid,
the die-aware task placement, the LDS map, the pointer-table slots and the scratch
(mailbox) layout. Free of FlyDSL, so it is testable without a GPU.

A launch is 256 CTAs (one a WGP, all co-resident) x 512 threads = 16 wave32 waves
with a 318 KB LDS arena. It serves R requests x L verify tokens = S rows (S <= 32);
every activation mailbox is row-major [S][n], row t = request t // L, draft step
t % L.

The mailbox contract (``scratch_layout``: region names, sizes, order and meaning) is
frozen: it is byte-identical to the gfx950 layout for every (n_layers, T, R), but for the
claim counters (``CLAIMS``) at the end of a layer of 5 to 16 rows. Host
code and every stage address a region by name only."""

from types import SimpleNamespace

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, padded

from .config import (
    FP8_BLOCK,
    GDN_DV,
    GDN_HV,
    GDN_QKVZ,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MAX_R,
    MAX_T,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
)

# ---------------------------------------------------------------- grid
# The design grid: 256 CTAs x 512 threads = 16 wave32 (BLOCKS / THREADS / WAVES / WAVE
# come from common/arch.py and common/plan.py; ``check_target`` is what a kernel
# builder calls, so this module still imports in a process of another ISA).
GRID = 256
LANES = WAVE  # lanes a wave
ACC = 8  # f32 of the 16 x 16 WMMA C / D a lane holds: D[M = v + 8 (lane // 16)][N = lane % 16]


def check_target():
    """The grid the gfx1250 kernels are laid out for (raises otherwise)."""
    if (BLOCKS, THREADS, WAVES, WAVE) != (GRID, 512, 16, 32):
        raise RuntimeError(
            "qwen38_flash_next/gfx1250 is laid out for 256 CTAs x 512 threads = 16 wave32; "
            f"this process has BLOCKS={BLOCKS} THREADS={THREADS} WAVES={WAVES} WAVE={WAVE}"
        )


# ---------------------------------------------------------------- shares of the down tasks
# by rank (stages/moe_down.py, "Shares by rank"): the shared expert's rows a task slot, and the
# tasks that a die's first CTA gets above the mean and its last one below it
SHARED_ROWS = 4
RANK_RAMP = 4


def down_ranked(T: int) -> bool:
    """Whether a launch of T rows shares its down tasks out by the order in which the CTAs come
    out of gate/up, not evenly. (The rows of 2 to 4 requests on gfx1250, whatever this process
    targets: host code and tests lay the scratch out on a CPU, too.)"""
    return 4 < T <= 16


# ---------------------------------------------------------------- dies and placement
# CTAs are dealt round robin
# over the 8 XCDs, so ``bid % 8`` is the XCD and ``bid // 8`` the WGP slot in it; XCDs
# {0, 5, 6, 7} and {1, 2, 3, 4} are the two fabric / cache dies. A tagged pair
# arrives sooner within a die than across the two; one die streams half the bandwidth.
XCDS = 8
DIE_XCDS = ((0, 5, 6, 7), (1, 2, 3, 4))
XCC0_XCD = 1  # the XCD number, in this numbering, of hardware XCC 0 (base._cta_index)
DIES = 2
DIE_CTAS = BLOCKS // DIES  # 128
PLACE_MODES = ("bid", "die", "spread")


def xcd_of(bid: int) -> int:
    return bid % XCDS


def die_of(bid: int) -> int:
    """The cache die (0 / 1) of CTA ``bid``."""
    return 0 if bid % XCDS in DIE_XCDS[0] else 1


def die_slot(bid: int) -> int:
    """CTA ``bid``'s die-ordered slot: slots [0, 128) are die 0, [128, 256) die 1, and
    four consecutive slots of a die sit on its four XCDs."""
    d = die_of(bid)
    return d * DIE_CTAS + (bid // XCDS) * 4 + DIE_XCDS[d].index(bid % XCDS)


def slot_cta(slot: int) -> int:
    """The CTA of die-ordered ``slot`` (inverse of ``die_slot``)."""
    d, i = divmod(slot % BLOCKS, DIE_CTAS)
    return (i // 4) * XCDS + DIE_XCDS[d][i % 4]


def task_cta(k: int, base: int = 0, mode: str = "bid") -> int:
    """The CTA that runs task ``k`` of a stage placed at ``base`` (host-side mirror of
    the kernel's ``c.placed(base, mode)``).

    * ``"bid"``: CTA (base + k) % 256, as gfx950 (alternates dies every few CTAs);
    * ``"die"``: die-ordered slot (base + k) % 256: consecutive tasks fill one die
      (its 4 XCDs in turn), then the other. Tasks [0, 128 - base) of a stage and the
      tasks of the next stage placed the same way share a die: put a consumer at the
      slot of its producer;
    * ``"spread"``: task k on die k % 2, die slot (base + k // 2) % 128: a stage with
      fewer than 256 tasks streams from both dies (one delivers half the bandwidth).
    """
    if mode == "bid":
        return (base + k) % BLOCKS
    if mode == "die":
        return slot_cta((base + k) % BLOCKS)
    if mode == "spread":
        return slot_cta((k % 2) * DIE_CTAS + (base + k // 2) % DIE_CTAS)
    raise ValueError(mode)


def cta_task(bid: int, base: int = 0, mode: str = "bid") -> int:
    """The task index CTA ``bid`` runs in a stage placed at ``base`` (inverse of
    ``task_cta``; a stage with n tasks runs on the CTAs whose index is < n)."""
    if mode == "bid":
        return (bid - base) % BLOCKS
    s = die_slot(bid)
    if mode == "die":
        return (s - base) % BLOCKS
    if mode == "spread":
        return 2 * ((s % DIE_CTAS - base) % DIE_CTAS) + s // DIE_CTAS
    raise ValueError(mode)


# ---------------------------------------------------------------- LDS map
LDS_BYTES = 318 * 1024  # of the WGP's 320 KB
LDS_WORDS = LDS_BYTES // 4  # f32 words of the arena
# one (weight tile, column tile) accumulator exchange slot: [wave][lane][8] f32
RED_SLOT = WAVES * WAVE * ACC
RED_SLOTS = 4  # slots below W0: 4 tiles at S <= 16, 2 tiles x 2 column tiles above
OUTS_WORDS = 1024
BSUM_WORDS = 128 * WAVES  # block reductions' exchange: [128 values][wave]


def nct(T: int) -> int:
    """WMMA column tiles of the T rows (16 N columns a tile)."""
    return (T + 15) // 16


def act_stride(n: int) -> int:
    """LDS row stride (words) of a [T][n] bf16 activation: n / 2 + 4 keeps (stride / 4)
    odd, so the rows the 32 lanes of one ``ds_load_b128`` read (16 rows x 2 lane
    halves) spread evenly over the LDS's 64 banks (2 a bank quad, the minimum)."""
    s = n // 2 + 4
    assert n % 2 == 0 and (s // 4) % 2 == 1, n
    return s


def act_stride8(n: int) -> int:
    """LDS row stride (words) of a [T][n] FP8 (1 byte) activation: n / 4 + 4, odd in
    units of 4 words as ``act_stride``."""
    s = n // 4 + 4
    assert n % 4 == 0 and (s // 4) % 2 == 1, n
    return s


def max_slots(T):
    """Union of routed experts of T tokens + the shared expert."""
    return min(TOPK * T, N_EXPERTS) + 1


def max_groups(T, sg):
    """MoE down K-groups of ``sg`` expert slots (partials summed by the combine)."""
    return (max_slots(T) + sg - 1) // sg


def kphases(T):
    """gfx950's K phases of the K = 2560 activation GEMMs (LDS bound there). Kept for
    the frozen scratch layout's users; the gfx1250 kernel stages every K at once
    (``ACT_KPHASES``)."""
    return 1 if T <= 16 else 2


def gu_kphases(T):
    """gfx950's K halves of the MoE gate/up: it sizes the ``gupart`` region (present
    for T > 28), which the frozen scratch layout keeps."""
    return 1 if T <= 28 else 2


def dn_sg(T):
    """Expert slots per MoE down K-group: it sizes the ``dpart`` region (frozen) and
    the RNK / SWG route tables."""
    return 4 if T <= 28 else 3


ACT_KPHASES = 1  # the 318 KB arena holds [32][2560] bf16 rows: no K phases on gfx1250


def lds_map(T: int) -> SimpleNamespace:
    """Word offsets (f32 words of the arena) of a launch of T rows::

        [0, W0)          RED    accumulator exchange: slot s at s * RED_SLOT, [wave][lane][8] f32
        [W0, PERS)       WORK   a stage's own area (stages alias each other): OUTS (1024 words of
                                small per-stage outputs) at W0, ACT (staged activation rows) after it
        [PERS, TAIL)     PERS   MoE route tables, live from ``route`` to the end of ``stage_down``
        [TAIL, WORDS)    TAIL   per-launch tables (every CTA, written by the launch prologue) and the
                                per-token FP8 scales of the current GEMM

    Tail: EMB_TOK [S] token ids; POS3 [3][S] rope positions; RQ_REQ / RQ_MS / RQ_P0 [R] request pool
    index / mamba slot / first sequence position; SC_PFX [R + 1], SL_PFX [S + 1] prefix sums of the
    index-score tiles and select tasks; ASC [S] = amax / 448 and AINV [S] = 1 / ASC of the GEMM
    activation being staged; BSUM [128][16] the exchange area of the block reductions. PERS: SLOT_E [NS] expert of slot; SLOT_OF [512] slot of expert (FLAG
    aliases it before it is written); TOPI / TOPW [S][16] top-10 ids / weights; SHG [S] shared gate;
    NSV [1] slots, WTOT [16] wave totals; RNK / SWG [SG][S] down pair rank / route weight; PERS_X
    1024 spare words for the MoE stages.
    """
    assert 1 <= T <= MAX_T
    m = SimpleNamespace()
    m.WORDS = LDS_WORDS
    m.RED = 0
    m.RED_SLOT = RED_SLOT
    m.RED_SLOTS = RED_SLOTS
    m.W0 = RED_SLOTS * RED_SLOT
    m.OUTS = m.W0
    m.ACT = m.W0 + OUTS_WORDS
    # ---- tail
    m.EMB_TOK = LDS_WORDS - 32
    m.POS3 = m.EMB_TOK - 3 * 32
    m.RQ_REQ = m.POS3 - 8
    m.RQ_MS = m.RQ_REQ - 8
    m.RQ_P0 = m.RQ_MS - 8
    m.SC_PFX = m.RQ_P0 - 16
    m.SL_PFX = m.SC_PFX - 48
    m.ASC = m.SL_PFX - 32
    m.AINV = m.ASC - 32
    m.TAIL_SPARE = m.AINV - 64
    m.BSUM = m.TAIL_SPARE - BSUM_WORDS
    m.TAIL = m.BSUM
    # ---- MoE route tables
    ns, sg = max_slots(T), dn_sg(T)
    m.NS_MAX, m.SG = ns, sg
    m.PERS_X = m.TAIL - 1024
    m.SWG = m.PERS_X - sg * T
    m.RNK = m.SWG - sg * T
    m.NSV = m.RNK - 32
    m.WTOT = m.NSV + 4
    m.SHG = m.NSV - T
    m.TOPW = m.SHG - 16 * T
    m.TOPI = m.TOPW - 16 * T
    m.SLOT_OF = m.TOPI - 512
    m.FLAG = m.SLOT_OF
    m.SLOT_E = m.SLOT_OF - padded(ns, 16)
    m.PERS = m.SLOT_E // 16 * 16
    m.WORK_WORDS = m.PERS - m.W0
    assert m.ACT + T * act_stride(HIDDEN) <= m.PERS, "[T][2560] bf16 rows do not fit"
    return m


# ---------------------------------------------------------------- stage geometry
MOE_PAIR = TOPK + 1  # (row, expert) pairs per row: top-10 routed + the shared expert

# hyper-connection mix
MIX_KSPLIT = 10  # down GEMV split-K across CTAs (1024-wide K slices)
MIX_DOWN_RG = HC_LOWRANK // 16 + 1  # 20 row tiles + the combine-gate tile
MIX_DOWN_TASKS = MIX_DOWN_RG * MIX_KSPLIT  # 210
MIX_KSLICE = HC_DIM // MIX_KSPLIT  # 1024 K = 32 WMMA steps: 2 a wave
# an up task covers MIX_UP_TPT tiles of 16 outputs x 4 branches: a wave is (tile,
# branch, K half of the 320 = 10 WMMA steps)
MIX_UP_TPT = WAVES // 8
MIX_UP_TASKS = HIDDEN // 16 // MIX_UP_TPT  # 80
# sum-of-squares partials per (token, branch) published with a residual stream (one
# per 16-row group)
NPART = HIDDEN // 16

# GDN
IP_ROWS = GDN_QKVZ + 2 * GDN_HV  # 16480: [q k v | z | b | a]
IP_RG_MAIN = GDN_QKVZ // 16  # 1024 qkvz tiles
# SGLang's gfx1250 in_proj is one packed FP8 [16512, 2560] ((16, 16)-shuffled per
# 16-row block): rows [q k v | z | b (48) | a (48) | zero (32)]
IP_PACKED_ROWS = 16512
IP_PACKED_RG = IP_PACKED_ROWS // 16  # 1032 = 4 per CTA + 8
IP_RG = IP_ROWS // 16  # 1030 tiles with real rows
MAX_CORE_SPLIT = 8  # the scratch's bound on core_split


def core_split(T):
    """V-row splits per value head of the GDN core: 4 for every T (8 would need 384
    CTAs)."""
    return 4


def core_geom(split):
    """(V rows per task, tasks, threads per V row, K elements per thread, xor offsets
    of a row reduce) of the GDN core at ``split``."""
    rows = 128 // split
    rpt = 512 // rows
    kpt = 128 // rpt  # state words per thread
    red_offs = tuple(rpt >> k for k in range(1, rpt.bit_length()))
    return rows, GDN_HV * split, rpt, kpt, red_offs


OUT_RG = HIDDEN // 16  # 160

# MoE
SHARED_EXPERT = N_EXPERTS  # index of the shared expert in the stacked arrays
ROUTER_ROWS = N_EXPERTS + 16  # 512 routed logits + shared gate + 15 zero rows
ROUTER_RG = ROUTER_ROWS // 16  # 33
# MXFP4 experts in SGLang's gfx1250 A8W4 layout (quark_w4a4_mxfp4_moe.py, gfx1250
# branch). get_moe_weight_sizes(is_aiter_moe) pads
# the intermediate dim 640 -> 768:
#   w13 [513, 1536, 1280] packed FP4, rows GUGU (row 2 i = gate i, 2 i + 1 = up i,
#       i < 768, 640 real), then the 16 x 16 byte-tile shuffle: byte b of row 16 T + m,
#       32-K block blk at T * 16 * 1280 + blk * 256 + m * 16 + b
#   w2  [513, 2560, 384] packed FP4 (K 768: 640 real + zero pad), same shuffle
#   scales n32k4: w13 [513, 48, 2560], w2 [513, 80, 768]: E8M0 of (row 32 sr + l,
#       block 4 kc + j) at sr * K + kc * 128 + l * 4 + j
MOE_INTER_PAD = 768
GU_PAIRS = MOE_INTER // 16  # 40 gate/up channel tiles of 16 an expert
UP_TILE0 = MOE_INTER_PAD // 16  # 48 (gfx950's first up row tile; unused by GUGU)
GU_ROWS = 2 * MOE_INTER_PAD  # 1536 interleaved rows
GU_SR = GU_ROWS // 32  # 48 super-rows of 32 rows (two 16-row tiles)
GU_SR_REAL = 2 * MOE_INTER // 32  # 40 super-rows hold the 640 real channels
DN_SR = HIDDEN // 32  # 80 super-rows of w2
DN_K = MOE_INTER_PAD  # 768 = 6 chunks of 128 K, 5 real
DN_KC_REAL = MOE_INTER // 128  # 5
DN_RG = HIDDEN // 16  # 160
GU_BYTES = 2 * MOE_INTER_PAD * HIDDEN // 2  # fp4 bytes per expert (w13)
GU_SGROUPS = HIDDEN // 32  # 80
GU_SBYTES = 2 * MOE_INTER_PAD * GU_SGROUPS  # = GU_SR * HIDDEN
DN_BYTES = HIDDEN * MOE_INTER_PAD // 2  # w2: 384-byte rows
DN_SGROUPS = (MOE_INTER_PAD // 32 + 7) // 8 * 8  # 24
DN_SBYTES = HIDDEN * DN_SGROUPS  # = DN_SR * DN_K
assert GU_SBYTES == GU_SR * HIDDEN and DN_SBYTES == DN_SR * DN_K

# Native block-FP8 weights use the same (16, 16) shuffle but have no padding at
# TP1. Scales are contiguous fp32 [expert, N/128, K/128], with gate then up.
FP8_GU_BYTES = 2 * MOE_INTER * HIDDEN
FP8_DN_BYTES = HIDDEN * MOE_INTER
FP8_GU_SCALE = (2 * MOE_INTER // FP8_BLOCK, HIDDEN // FP8_BLOCK)
FP8_DN_SCALE = (HIDDEN // FP8_BLOCK, MOE_INTER // FP8_BLOCK)

# QSA (full attention) layer
# [q | gate per head | k | v | index q (4 x 128) + index k (128)]
QP_ROWS = 24 * 512 + 512 + 512 + 640
QP_RG = QP_ROWS // 16  # 872
QP_K_OFF = 24 * 512
QP_V_OFF = QP_K_OFF + 512
QP_IDX_OFF = QP_V_OFF + 512
# top-512 selection: an exact top-512 per segment (16 blocks a thread), then a merge
SEG_BLOCKS = 8192
NSEG_MAX = 9
MAX_BLOCKS = SEG_BLOCKS * NSEG_MAX  # 73728 compressed blocks
MAX_CTX = MAX_BLOCKS * 4  # 294912 >= max_position_embeddings (262144) + verify tokens
ATT_CHUNK = 64  # tokens per attention split
ATT_CHUNKS = 2048 // ATT_CHUNK + 1  # 32 block chunks + 1 tail chunk
ATT_TASKS = ATT_CHUNKS  # per token; one task covers both kv heads
PART_STRIDE = 24 * 256 + 2 * 24  # per task: o[24][256], m[24], l[24]
MERGE_TASKS = 24  # one per (token, head)
PREP_Q_TASKS = 24  # CTAs [0, 24): one attention q head each (all tokens)
PREP_K_CTA = 24  # CTAs 24, 25: k head (norm+rope) + v -> KV cache
# CTAs [26, 26 + R): index q + index k ring / compress of request r (its tokens, in
# order)
PREP_IDX_CTA0 = 26


# Stage placement: task k of a placed stage runs on CTA ``task_cta(k, base, mode)``, so
# the CTAs a stage leaves idle issue the next stage's weights while it runs (every CTA
# still walks the stages in order: deadlock-free, outputs unchanged). The bases below
# are gfx950's ("bid" mode); a stage picks its mode and may move its base.
MIXA_BASE = DN_RG  # mix-a down past the MoE combine's CTAs [0, 160)


def op_base(kind, T):
    """out_proj / o_proj base: past the GDN core's CTAs [0, C_TASKS) (192) for T > 4
    (at T = 4, CTA 0 measured faster on gfx950), or past the QSA merge's last round."""
    if kind == "gdn":
        return GDN_HV * core_split(T) if T > 4 else 0
    return (T * MERGE_TASKS) % BLOCKS


def mixm_base(kind, T):
    """mix-m down base: past out_proj."""
    return (op_base(kind, T) + OUT_RG) % BLOCKS


def router_base(kind, T):
    """router base: past the mix-m up tasks."""
    return (mixm_base(kind, T) + MIX_DOWN_TASKS + MIX_UP_TASKS) % BLOCKS


# QSA prep tasks start at CTA PREP_BASE (past the CTAs [0, 104) with a 4th qsa_proj
# tile: 872 = 3 x 256 + 104), the index scores right after them
PREP_BASE = QP_RG % BLOCKS
SCORES_BASE = PREP_BASE + PREP_IDX_CTA0 + MAX_R


def sel2_cta0(T):
    """CTAs [256 - T, 256): merge of the segment top-512s of row t (long contexts)."""
    return BLOCKS - T


SEL_STRIDE = 1026  # pairs per token: (block, loc) as 2 pairs each, count at pair 1024


def cnew_slots(L):
    """Compressed blocks completed inside one request's L verify tokens."""
    return L // 4 + 2


def kv_bytes(key) -> int:
    """Bytes an element of SGLang's K / V cache (``MonoBuild.kv_fp8``: E4M3, else bf16)."""
    return 1 if key.kv_fp8 else 2


# ---------------------------------------------------------------- pointer table
# per-layer pointer table slots
P_HCA_NORM, P_HCA_DOWN, P_HCA_UP, P_HCA_INJ = 0, 1, 2, 3
P_IP, P_CONV_W, P_NEG_A, P_DT_BIAS, P_NORM_W, P_OUT = 4, 5, 6, 7, 8, 9
P_CONV_STATE, P_SSM_STATE = 10, 11
P_HCM_NORM, P_HCM_DOWN, P_HCM_UP, P_HCM_INJ = 12, 13, 14, 15
P_ROUTER, P_GU, P_GU_S, P_DN, P_DN_S = 16, 17, 18, 19, 20
# QSA reuses P_IP (fused q/k/v/index projection) and P_OUT (o_proj)
P_QNORM, P_KNORM, P_IQNORM, P_IKNORM = 5, 6, 7, 8
P_KBUF, P_VBUF, P_RING, P_COMP = 10, 11, 21, 22
P_BA = 23  # GDN: row-major [b (48) ; a (48)] x HIDDEN bf16
# PLE (layer 1 only): fused into the start of the launch whose first layer carries it
P_PLE_W, P_PLE_NK, P_PLE_NQ, P_PLE_NC, P_PLE_CW, P_PLE_STATE = 24, 25, 26, 27, 28, 29
# GDN verify scratch: per-draft-step SSM states / conv windows (batch row 0)
P_ISSM, P_ICONV = 30, 31
# PLE verify scratch: per-draft-step short-conv windows (GDN rows leave P_RING free)
P_PLE_ISTATE = 21
PLE_ROWS = HC_DIM + HIDDEN  # [key_proj (10240) ; value_proj (2560)]
PLE_RG = PLE_ROWS // 16  # 800
PLE_STATE_LEN = 9
PLE_STATE_SLOT_BYTES = HC_DIM * PLE_STATE_LEN * 2
PLE_CH_PER_CTA = HC_DIM // GRID  # 40
PLE_PARTS = HIDDEN // PLE_CH_PER_CTA  # 64 ple_h producers per branch
N_PTR = 40
# FP8 projections: F32 per-output-channel weight scales
P_IP_S, P_OUT_S, P_BA_S = 32, 33, 34
# QSA: SGLang keeps qkv_proj and indexer.index_qk_proj as separate params (rows
# [0, 832 * 16) / the rest of QP)
P_IP2, P_IP2_S = 35, 36
# QSA: nonzero in the one QSA layer of a step that stores the RoPE positions (rings <= L + 2; README, 2.)
P_RP_STORE = 37
# the shared expert's gate bf16 [1, 2560]; the PLE value_proj bf16 [2560, 2560]
P_SGATE, P_PLE_WV = 38, 39
QP_RG_QKV = (24 * 512 + 512 + 512) // 16  # 832
BA_ROWS = 128  # SGLang pads in_proj_ba (96 rows) to 128 for AITER's CK GEMM
# global row (index n_layers of the table)
G_POS, G_LOC, G_REQ, G_SEQ = 0, 1, 2, 3
G_RTT, G_COS, G_ROPEPOS, G_MAMBA_MAP = 4, 5, 6, 7
# int64 [256][TL_POINTS] stage stamps of a harness / timeline build (0: none); gfx950
# left the slot unused
G_TIMELINE = 8
G_PLE_EMB = 9
G_FIN_OUT = 10  # final mixer output x [T, HIDDEN] bf16 (final_mix launches)
G_HIN_SSQ, G_HOUT_SSQ = 11, 12  # f32 [T, 4, NPART] sum-of-squares of h_in / h_out
G_INPUT_IDS, G_EMBED_W = 13, 14
G_NGRAM_W, G_NGRAM_SCALE, G_NGRAM_CTX, G_NGRAM_META = 15, 16, 17, 18
# int64 [T, 2] per-draft-step n-gram history (batch row 0 of intermediate_context)
G_NGRAM_ICTX = 19
# MTP draft launches (first_src "mtp"): input fusion of the draft model
# bf16 [T, HC_DIM] target (or previous draft step) hyper-connection hidden states
G_MTP_HIN = 20
# pre_fc_norm_embedding [HIDDEN], pre_fc_norm_hidden [HC_DIM] (bf16)
G_MTP_PE, G_MTP_PH = 21, 22
G_MTP_FCE, G_MTP_FCH = 23, 24  # packed bf16 fc_embedding / fc_hidden [HIDDEN, HIDDEN]
# SGLang's shared draft selection: logical token indices and captured sequence
# length, indexed by request pool slot, plus the per-request bonus-inclusive accept count.
G_MTP_INDICES, G_MTP_CAPTURED_LEN, G_MTP_ACCEPT = 25, 26, 27
# a stage test's own buffers (harness launches only; serving leaves them 0)
G_TEST0, G_TEST1, G_TEST2, G_TEST3 = 28, 29, 30, 31
MTP_INDEX_WIDTH = (
    ATT_CHUNKS - 1
) * ATT_CHUNK + 3  # selected blocks and uncompressed tail
NGRAM_HEADS, NGRAM_DIM, HEADS_PER_NGRAM = 16, 160, 8
PRELUDE_CTA0 = 224  # CTAs [224, 224 + T): PLE n-gram rows of verify row t
CONV_SLOT_BYTES = 10240 * 3 * 2  # bf16 [10240, 3] per mamba slot
SSM_SLOT_BYTES = 48 * 128 * 128 * 4  # f32 [48, 128, 128] per mamba slot
SSM_STEP_WORDS = 48 * 128 * 128
LAUNCH_SLOTS = 64  # tag = step * LAUNCH_SLOTS + launch_id + 1
TL_POINTS = 48  # int64 stamps a CTA row of the G_TIMELINE buffer


# the epoch buffer (int32 words): the guard block, and from EPOCH_OWN on a pair a
# workgroup, its own copy of the step (``MonoBuild.steps``)
EPOCH_OWN = 64
EPOCH_WORDS = EPOCH_OWN + 2 * 256


def launch_tag(step: int, launch_id: int) -> int:
    """The mailbox tag of launch ``launch_id`` in step ``step``: a pair is current when
    its tag word equals this."""
    assert 0 <= launch_id < LAUNCH_SLOTS
    return step * LAUNCH_SLOTS + launch_id + 1


# ---------------------------------------------------------------- scratch (mailboxes)
# what a region's value words hold: "bf16" two bf16 a pair (element 2 i in the low
# half), "f32" one f32, "i32" one int32 ("mixd": but bf16 in its slot 4, stages/mix.py)
REGION_KINDS = {
    "qp": "bf16", "q": "bf16", "kvnew": "bf16", "qi": "bf16", "cnew": "bf16",
    "ilog": "f32", "sel": "i32", "cand_k": "i32", "cand_bl": "i32", "part": "f32",
    "og": "bf16", "ple_kv": "bf16", "ple_h": "bf16", "ple_ssq": "f32",
    "mixd": "f32", "mixx": "bf16", "injp": "f32", "ip": "bf16", "ssq": "f32",
    "og_amax": "f32", "h1": "bf16", "h1ssq": "f32", "logit": "f32", "mid": "bf16",
    "gupart": "f32", "dpart": "f32", "h2": "bf16", "h2ssq": "f32", "mtp_h": "bf16",
    "mtp_ssq": "f32",
}  # fmt: skip


def og_codes(key) -> bool:
    """Whether the launch of build key ``key`` hands ``og`` over as the FP8 codes out_proj
    multiplies (``key.og_codes``, S = 5 .. 16 rows), instead of bf16 pairs that each of the
    160 out_proj CTAs quantizes again. The region then holds (pairs, value and tag as ever):

    * pair ``og_code(t, i)``: four E4M3 codes, elements 4 i .. 4 i + 3 of row t, the first
      in the low byte;
    * pair ``og_scale(S, t)``: the f32 scale of row t (``base.fp8_scale``).

    A producer needs the row's max before it can quantize: ``og_amax`` holds the partials
    the producers of a row exchange (GDN core: pair ``t * GDN_HV + hv``, a head's max;
    QSA merge: ``t * 32 + task``), and out_proj does not read it."""
    return key.og_codes and 4 < key.nreq * key.ntok <= 16


OG_CODES = GDN_HV * GDN_DV // 4  # code pairs a row of ``og``


def og_code(t, i):
    """The pair of ``og`` with elements 4 i .. 4 i + 3 of row t as FP8 codes."""
    return t * OG_CODES + i


def og_scale(S, t):
    """The pair of ``og`` with the FP8 scale of row t."""
    return S * OG_CODES + t


def mixx_codes(key) -> bool:
    """Whether the launch of build key ``key`` hands a layer's ``a.mixx`` over as the FP8 codes
    in_proj / qsa_proj multiply (``key.mixx_codes``, the rows of ``og_codes``). Pairs:

    * ``mixx_code(t, i)``: the codes of columns 4 i .. 4 i + 3 of row t, the first in the
      low byte;
    * ``mixx_scale(S, t)``: the f32 scale of row t;
    * ``mixx_amax(S, t, u)``: up task u's max |x| of row t, which the mixer's up tasks
      exchange (from an even pair on: they load two at once).

    ``m.mixx`` and the final mixer's output stay bf16."""
    return key.mixx_codes and 4 < key.nreq * key.ntok <= 16


MIXX_CODES = HIDDEN // 4  # code pairs a row of ``a.mixx``
MIX_UPS = 40  # up tasks of a mixer site (``mix.UP_TASKS``)


def mixx_code(t, i):
    """The pair of ``a.mixx`` with columns 4 i .. 4 i + 3 of row t as FP8 codes."""
    return t * MIXX_CODES + i


def mixx_scale(S, t):
    """The pair of ``a.mixx`` with the FP8 scale of row t."""
    return S * MIXX_CODES + t


def mixx_amax(S, t, u):
    """The pair of ``a.mixx`` with up task u's max |x| of row t."""
    return S * (MIXX_CODES + 2) + t * MIX_UPS + u


def region_kind(name: str) -> str:
    """ "bf16" / "f32" / "i32" of region ``name`` ("L3.a.mixx", "a.mixx" or "mixx")."""
    return REGION_KINDS[name.rsplit(".", 1)[-1]]


def region_pairs(T: int, R: int = 1) -> list:
    """(name, pairs) of one layer's mailbox regions, in scratch order. A pair is 8
    bytes: the value word, then the tag word."""
    out = [
        ("qp", T * QP_ROWS // 2),  # bf16 [T][QP_ROWS]
        ("q", T * 24 * 256 // 2),  # bf16 [T][24][256]
        ("kvnew", T * 1024 // 2),  # bf16 [T][k (2 x 256) | v (2 x 256)]
        ("qi", T * 512 // 2),  # bf16 [T][4][128]
        ("cnew", R * cnew_slots(T // R) * 64),  # bf16 [R][CN][128]
        ("ilog", T * MAX_BLOCKS),  # f32 [T][MAX_BLOCKS]
        ("sel", T * SEL_STRIDE),
        # per (token, segment): key bits of the segment's top-512
        ("cand_k", T * NSEG_MAX * 512),
        ("cand_bl", T * NSEG_MAX * 512 * 2),  # (block, KV loc)
        ("part", T * ATT_TASKS * PART_STRIDE),
        ("og", T * 24 * 256 // 2),  # bf16 [T][6144]
        ("ple_kv", T * PLE_ROWS // 2),
        ("ple_h", T * HC_DIM // 2),
        ("ple_ssq", T * 4 * PLE_PARTS),
    ]
    for hc in ("a", "m"):
        out += [
            # f32 [KSPLIT][T][320]; slot 4 holds bf16 past 8 rows (stages/mix.py)
            (hc + ".mixd", MIX_KSPLIT * T * HC_LOWRANK),
            (hc + ".mixx", T * HIDDEN // 2),  # bf16 [T][2560]
            (hc + ".injp", MIX_KSPLIT * T * 4),  # f32 [KSPLIT][T][4]
        ]
    out += [
        ("ip", T * IP_ROWS // 2),  # bf16 [T][16480]
        # per (token, head, split) sum of squares of the GDN output
        ("ssq", T * GDN_HV * MAX_CORE_SPLIT),
        # per (row, producer task) max |og| (the FP8 activation scale)
        ("og_amax", T * GDN_HV * MAX_CORE_SPLIT),
        ("h1", T * HC_DIM // 2),  # bf16 [T][10240]
        ("h1ssq", T * 4 * NPART),  # f32 [T][4][160]
        ("logit", T * ROUTER_ROWS),  # f32 [T][528]
        # (row, expert) pairs p = t * 11 + rank: bf16 h = silu(g) * u [p][640], and
        # under gu_kphases 2 the f32 K-half-0 gate/up partials [p][1280]
        ("mid", MOE_PAIR * T * MOE_INTER // 2),
    ]
    if gu_kphases(T) == 2:
        out.append(("gupart", MOE_PAIR * T * 2 * MOE_INTER))
    out += [
        # bf16 [T][11][2560] down outputs a (row, rank): stages/moe_down.py (gfx950's
        # f32 [group][T][2560] is larger from T = 2 on, and keeps the region's size)
        (
            "dpart",
            max(max_groups(T, dn_sg(T)) * T * HIDDEN, MOE_PAIR * T * HIDDEN // 2),
        ),
        ("h2", T * HC_DIM // 2),
        ("h2ssq", T * 4 * NPART),
        # MTP input fusion output (layer-0 input of a draft launch)
        ("mtp_h", T * HC_DIM // 2),
        ("mtp_ssq", T * 4 * NPART),
    ]
    return out


# A layer's claim counters (int32, one a die, each on cache lines of its own; not tagged pairs): every CTA of
# the die adds one a launch. Zero at first, never reset: a launch adds ``DIE_CTAS``, so the counts of a launch
# are consecutive and distinct modulo ``DIE_CTAS`` from any start.
CLAIMS = "dclaim"
CLAIM_STRIDE = 256


def scratch_layout(n_layers: int, T: int, R: int = 1):
    """Byte offsets of every tagged-pair mailbox, one region per (layer, stage), and
    the total size. T = rows, R = requests. Region ``"L<layer>.<name>"`` holds pairs
    at ``offset + 8 * i`` (int32 value word, int32 tag word); each region is padded
    to 256 bytes."""
    regions = {}
    off = 0
    per_layer = region_pairs(T, R)
    for layer in range(n_layers):
        for name, pairs in per_layer:
            regions[f"L{layer}.{name}"] = off
            off += padded(pairs * 8, 256)
        # (inside the layer's block: launches of 3 and of 4 layers share a buffer)
        if down_ranked(T):
            regions[f"L{layer}.{CLAIMS}"] = off
            off += DIES * CLAIM_STRIDE
    return regions, off
