# Qwen3.8-Flash-Next gfx1250 (MI455) monokernel: base library API

What a stage author codes against: `layout.py` (geometry, LDS map, mailbox regions, placement), `base.py`
(the kernel-side library) and `harness.py` (launch one stage alone + the host-side contract).

Contents: [1 Rules](#1-rules-every-stage-keeps) · [2 Writing traced code](#2-writing-traced-code-flydsl-055)
· [3 The context](#3-the-context-c) · [4 LDS map](#4-lds-map) · [5 Mailboxes](#5-mailboxes)
· [6 Barrier and reductions](#6-barrier-reductions-accumulator-exchange) · [7 Placement](#7-placement)
· [8 Matrix units](#8-matrix-units) · [9 Staging and quantization](#9-activation-staging-and-quantization)
· [10 GEMM drivers](#10-gemm-drivers) · [11 Residual sources](#11-residual-stream-sources)
· [12 Harness and host contract](#12-harness-and-host-side-contract) · [13 Worked examples](#13-worked-examples)
· [14 Budgets and checks](#14-budgets-and-checks)

A stage is `stage_xxx(c, layer, ...)` in `stages/<file>.py`. Import what it needs from `..base` and
`from .. import layout as LY`. Stages interact only through mailbox regions and global buffers.

## 1. Rules every stage keeps

| rule | why | what the library does |
|---|---|---|
| 256 CTAs x 512 threads = 16 wave32; a wave has **256 VGPRs** | past 256 LLVM spills to scratch memory | `tile_base` keeps one address VGPR a tile; check with the asm stats (section 14) |
| at most about **48 `b128` loads in flight a wave** | 48 x 4 VGPRs = 192 | the GEMM drivers assert it for the weights; polls add 2 VGPRs a pair |
| hand-offs are tagged 8-byte pairs, device scope, **no `wait_stores`, no flag** | the release sequence costs a round trip more | `c.put*` / `c.poll` only |
| a store instruction writes **less than 256 B** | a larger one takes more than twice as long to arrive | `c.put` stores a wave's pairs as two half-wave instructions (8 B a lane) |
| poll device scope, **one lane a pair**, every wait under the guard, **narrow re-polls** | a default-scope poll never sees the store; one lane over many pairs is slow; full-width re-polls flood the memory system | `c.poll` (per-lane specs, under the guard, `POLL_MODE = "probe"`) |
| consumers on their producers' die where possible | a hand-off on a die takes less than half of one across | `c.placed(base, "die" / "spread")`, `LY.task_cta` |
| **no `gpu.barrier()`**; only `c.barrier()` | `gpu.barrier()` drains the loads in flight | `c.barrier()` = `s_wait_dscnt 0; s_barrier_signal; s_barrier_wait` |
| issue the first 64-128 KB of weights **before** polling the inputs; weights nontemporal | a load takes long under load | the drivers issue round 0's weights, then call `stage()` |
| a stage's weights come from at least 128 CTAs on both dies | one die streams half the bandwidth | placement mode `"spread"` for stages with fewer than 256 tasks |
| control flow around a WMMA is wave-uniform; mask results, not instructions | WMMA needs EXEC all ones | `c.wave` / `c.bid` are SGPR values; `c.rsrc_if` gives idle waves an empty descriptor |
| f32 -> FP8 only after a clamp to +-448, or where the value cannot exceed it | FP16_OVFL is 0: above 464 the convert gives NaN | `fp8_quant4` (`clamp=False` only under the row's own amax), `clamp448` |
| a `(step, launch_id)` is launched once | its pairs would still be current | the step moves on after every step: in a stage test the host does it (`epoch[:1].add_(1)`), in serving every CTA moves its own word on (`MonoBuild.steps`, `c.end_step()`) |

## 2. Writing traced code (FlyDSL 0.5.5)

The kernel is traced once; Python runs at trace time. What matters in stage code:

* A function that **branches or loops on a traced value** (`if c.tid < n:`, `while ...:`) must be `@flyc.jit`
  (FlyDSL rewrites its control flow). Functions that only compute, `select` or loop over Python ranges need no
  decorator. Inside a `@flyc.jit` function use `range_constexpr(n)` for Python loops and `const_expr(cond)` for
  Python conditions (a plain `for i in range(n)` becomes a device loop).
* A traced `if` cannot `return`, and a variable first assigned inside it is not visible after it. Assign a
  default before the `if`, or use `cond.select(a, b)`.
* **Objects in traced branches.** FlyDSL carries every local object whose *method is called* inside a traced
  `if` / `while` through the region. `Ctx`, `Unit` and `Emit` support that (`Opaque`). Two consequences:
  * inside a **nested function**, do not call `c.something()` under a traced `if` when `c` is a closure variable
    of an enclosing `@flyc.jit` function (`UnboundLocalError` / `NameError` at trace time). Build such helpers in
    a plain factory function outside the stage body (as `emit_bf_rows` does, and `slice_emit` in
    `test_base_gemm.py`), or pass `c` as an argument of a module-level `@flyc.jit` helper;
  * do not define classes inside a `@flyc.jit` function.
* Never assign context fields or call `c.fresh()` under traced control flow.
* Wave-uniform values: `c.bid`, `c.wave`, `c.tag`, pointers from `c.ptr` / `c.mb`, anything computed from them
  (SGPRs: cheap, and branches on them are real branches). `c.tid`, `c.lane`, `c.m`, `c.h` are per lane.
  `uniform(v)` reads lane 0's value of a per-lane expression that is the same in every lane.
* LLVM merges, hoists and reorders freely. Where order matters use the helpers: `fresh(v)` (an opaque copy;
  also stops one phase's addresses from staying live in the next), `tile_base` (weight addresses), `pin`
  (section 8).
* **LLVM sinks a pure computation to the place its result is used.** A value reduced over several poll rounds
  (`m = max(m, f(words))`) and first used after the last round is computed after the last poll, so every
  round's words stay in registers until then (192 VGPRs and 82 spilled ones in `stage_f8` at S = 32 before
  the fix). End each round with a side effect: a store, or `m = fresh(m)`.

## 3. The context `c`

`make_ctx(key, h_in, h_out, ptab, scratch, epoch, launch_id)` (called by the launch / the harness, inside
`guard.scope`). Fields:

| field | meaning |
|---|---|
| `c.key`, `c.R`, `c.L`, `c.S` (= `c.NT`), `c.NCT`, `c.G`, `c.plan`, `c.GI` | build: `MonoBuild`, requests, tokens a request, rows S = R L, WMMA column tiles `ceil(S / 16)`, 256, layer kinds, pointer-table row of the globals |
| `c.tid`, `c.lane`, `c.m`, `c.h` | thread 0..511, lane 0..31, `lane % 16` (WMMA A row / B column), `lane // 16` |
| `c.wave`, `c.bid` | wave 0..15 and CTA 0..255 (wave-uniform) |
| `c.dslot`, `c.die` | die-ordered slot of the CTA (0..127 die 0, 128..255 die 1), die |
| `c.tag`, `c.step` | the launch's mailbox tag `step * 64 + launch_id + 1`, the step (word 0 of `epoch`; the CTA's own word unless `key.steps` is `"host"`) |
| `c.h_in`, `c.h_out`, `c.ptab`, `c.scratch`, `c.epoch`, `c.launch_id` | the launch arguments |
| `c.hin_addr`, `c.ids_addr` | with `key.mtp_args` the addresses of an MTP launch's hidden states and token ids: its `h_in` and `launch_id` arguments (`c.launch_id` is 0 then) |
| `c.xs`, `c.xi`, `c.xb`, `c.red` | the LDS arena as f32 / i32 / bf16 pointers (`c.xs + word`), the accumulator exchange area |
| `c.M` | the LDS map (`LY.lds_map(S)`, word offsets, section 4) |
| `c.regions` | `LY.scratch_layout(n_layers + 2, S, R)[0]` |

Methods (all usable in traced code):

| call | does |
|---|---|
| `c.fresh()` | re-materialize tid / lane / wave / m / h through an opaque move. Call between stages, top level only |
| `c.tcol(ct)` | the row of this lane's WMMA column in column tile `ct`: `min(m + 16 ct, S - 1)` |
| `c.ptr(layer, slot)`, `c.gptr(slot)` | pointer `LY.P_*` of layer row `layer` / `LY.G_*` of the global row: a wave-uniform Int64 from a **scalar** load (it does not wait on the vector loads in flight) |
| `c.mb(layer, name)` | address of mailbox region `"L<layer>.<name>"` |
| `c.rsrc_if(addr, live, nbytes)` | buffer descriptor that is empty when the wave-uniform `live` is false: loads return 0 without traffic, stores are dropped |
| `c.lds_ld(p, i)`, `c.lds_st(p, i, v)` | `fx.ptr_load(p + i)` / `fx.ptr_store(v, p + i)` |
| `c.barrier()` | the LDS-only barrier (section 6) |
| `c.placed(base, mode)`, `c.slot_cta(slot)` | task index of this CTA in a placed stage; CTA of a die slot (section 7) |
| `c.put`, `c.put_bf`, `c.put_words`, `c.put4`, `c.poll` | mailboxes (section 5) |
| `c.wave_sum`, `c.wave_max`, `c.wave_incl_scan`, `c.half_red`, `c.block_sums`, `c.block_maxs`, `c.block_excl_scan` | reductions (section 6) |
| `c.zero_acc`, `c.store_acc`, `c.load_acc`, `c.red_rows` | accumulator exchange (section 6) |
| `c.load_tables()` | the launch prologue: per-request tables into the LDS tail (section 4) |
| `c.stamp(point)` | timeline mark (only in a stamping build: section 12) |

Also exported by `base`: `rsrc(addr[, nbytes])`, `uniform`, `uniform64`, `fresh`, `bf2_f32(word) -> (lo, hi)`,
`bf16_pair(a, b)`, `bf16_round`, `hw_rsq`, `hw_rcp`, `hw_exp`, `sigmoid`, `butterfly`, `xred`, `xshfl`,
`wave_umax`, `read_lane_i32`, `lanes_below`, `global_load(addr, words, nt)` (64-bit addresses: pools past
4 GiB), `clock`, `pin`, `acc_axpy`, `load_b`, `mul_b`, `CM_DEV`, `CM_NT`, `POLL_MAX` (12), `THREADS`, `WAVES`,
`WAVE`, `ACC`, `POLL_MODE`, `TL_GEMM_ISSUED / STAGED / MMA / EMIT` (8..11), `TL_STAGE_POLLED / SCALED` (12, 13).

Pointer-table slots are `layout.P_*` (per layer) and `layout.G_*` (global row), unchanged from gfx950, plus
`G_TIMELINE` (8) and `G_TEST0..3` (28..31: a stage test's own buffers).

## 4. LDS map

One 318 KB arena (`LY.LDS_WORDS` = 81408 f32 words); `c.M = LY.lds_map(S)` holds word offsets:

| range | name | use |
|---|---|---|
| `[0, W0)` | `RED` | accumulator exchange: slot s at `s * RED_SLOT` (4096 words = 16 KB), `[wave][lane][8]` f32; 4 slots below `W0` (a stage may run more slots up into its own work area) |
| `[W0, PERS)` | work | a stage's own area; stages alias each other. `OUTS` = `W0` (1024 words of small outputs), `ACT` = `W0 + 1024` (staged activation rows) |
| `[PERS, TAIL)` | MoE route tables | `SLOT_E` [NS], `SLOT_OF` [512] (`FLAG` aliases it), `TOPI` / `TOPW` [S][16], `SHG` [S], `NSV` [1], `WTOT` [16], `RNK` / `SWG` [SG][S], `PERS_X` (1024 spare words for the MoE stages). Live from `route` to the end of `stage_down` |
| `[TAIL, WORDS)` | tail | `BSUM` (the block reductions' exchange), `ASC` / `AINV` [S] (per-token FP8 scale of the GEMM activation being staged and its reciprocal), `SL_PFX` [S + 1], `SC_PFX` [R + 1], `RQ_P0` / `RQ_MS` / `RQ_REQ` [R], `POS3` [3][S], `EMB_TOK` [S] (written by `c.load_tables()`) |

Sizes at S = 4 / 32: work area 59.8 K / 57.0 K words (239 / 228 KB). Row strides of staged activations:
`LY.act_stride(n)` = n / 2 + 4 words for bf16 rows [S][n], `LY.act_stride8(n)` = n / 4 + 4 for FP8 rows (the
+ 4 spreads the 16 rows one `ds_load_b128` touches over the LDS banks). [32][2560] bf16 (160 KB) and
[32][6144] FP8 (192 KB) fit; [32][6144] bf16 does not.

## 5. Mailboxes

A region is an array of pairs (value word, tag word) in `scratch`; pair i of `c.mb(layer, name)` is at
`+ 8 i`. Region names, sizes and meaning are frozen (`LY.region_pairs`, byte-identical to gfx950's
`scratch_layout`); `LY.region_kind(name)` says what the value words hold ("bf16": two bf16, element 2 i in the
low half; "f32"; "i32").

| call | does |
|---|---|
| `c.put(addr, i, v, split=True)` | pair i := (v, tag); v f32 or i32, i per lane. `split=True`: two half-wave store instructions (128 B each). `split=False` only where fewer than 32 lanes of the wave store |
| `c.put_bf(addr, i, a, b, split=True)` | pair i := bf16 pair (a, b), rounded to nearest even |
| `c.put_words(addr, i, words)`, `c.put4(addr, i, vals)` | consecutive pairs, a store a pair |
| `c.poll(specs, batch=12)` | `specs = [(addr, pair, npairs 1 or 2[, ok])]` -> `[[Int32 bits] * npairs]`. Every lane loads its own pairs and re-polls until all its tags are current. `ok` (per-lane bool): a false spec is neither loaded nor waited for and returns 0. Batches of `batch` specs: their words stay in registers across the batch's wait (2 VGPRs a pair) |

* Nothing is waited for after a put; a consumer's poll is the synchronization. Loads return in issue order:
  a poll issued after weight loads returns after them (that is the intended overlap; do not issue a poll
  behind more weights than the stage needs next).
* **Re-polls are narrow** (`base.POLL_MODE = "probe"`, `c.poll_mode`): the first round loads every spec;
  while none of a lane's specs is current the lane re-polls only its **last** spec, and everything again
  once something of it is current. A wait that re-reads every word every round floods the memory system
  (in_proj: 256 CTAs x 512 lanes x 5 items = 10 MB a round, a quarter of the stage's weights). Put the spec
  that arrives last at the end of the list when you know it. `"full"` re-polls everything (for comparisons).
* Value bits: `got[0][0].bitcast(fx.Float32)` for f32, `bf2_f32(word)` for a bf16 pair.
* A stage with several producers for one consumer value polls them with several specs on one lane only when
  it must; prefer spreading pairs over lanes.

## 6. Barrier, reductions, accumulator exchange

* `c.barrier()`: all 16 waves of the CTA must reach it the same number of times. It may sit inside a
  CTA-uniform `if` (a condition on `c.bid`), never inside a per-wave or per-lane one.
* Wave (32 lanes): `c.wave_sum(v)` (xor butterfly 16, 8, 4, 2, 1: the result bits follow that order),
  `c.wave_max(v)`, `wave_umax(v)` (unsigned, i32 bits), `c.wave_incl_scan(v)` (Int32 prefix sum in lane order),
  `c.half_red(v, op=None)` (over the lane's 16-lane half: the row sum of a WMMA accumulator VGPR over its 16
  columns), `xred(v, off, op)` / `butterfly(v, offs, op)` for other groupings, `read_lane_i32(v, 31)`.
* CTA (16 waves): `c.block_sums([v, ...])` -> totals in every thread (wave sum, the 16 wave sums added in wave
  order through LDS `BSUM`; two LDS barriers; lists longer than 64 go in chunks), `c.block_maxs([v, ...])`,
  `c.block_excl_scan(v)` -> (exclusive prefix of an Int32 in thread order, total). Every thread of the CTA
  must call them.
* Accumulators: a WMMA result is 8 f32 a lane, `D[M = v + 8 (lane // 16)][N = lane % 16]`.
  `c.zero_acc(n)`; `c.store_acc(acc, tile=0, nct=None)` stores this lane's `nct` accumulators to exchange slot
  `tile * nct + ct`; after `c.barrier()`, `c.red_rows(w0, nw, r, t, tile=0, nct=None, step=1)` is row r
  (0..15) of batch row t summed over the `nw` waves `w0, w0 + step, ..` in that order (`w0`, `r`, `t`, `tile`
  traced or ints).
* **Relay** (`c.load_acc(wave, tile=0, nct=None)`): the accumulators another wave stored, for this lane, to
  use as the first C operand of this wave's chain. Waves that chain the consecutive K parts of one tile this
  way (wave p: `load_acc(p - 1)`, its WMMAs, `store_acc`, `c.barrier()`) produce the bits of one wave
  chaining the whole K, while every wave has had its own K part in flight from the start. One phase a wave
  of the relay: a store, a barrier and a load on top of its WMMAs.

## 7. Placement

`bid % 8` is the XCD, `bid // 8` the WGP slot; XCDs {0, 5, 6, 7} are die 0 and {1, 2, 3, 4} die 1.
`LY.die_slot(bid)` orders the CTAs die by die (four consecutive slots = the die's four XCDs).
`k = c.placed(base, mode)` is this CTA's task index; the stage's tasks are `k < ntasks`
(host-side mirror: `LY.task_cta(k, base, mode)`, `LY.cta_task(bid, base, mode)`):

| mode | task k runs on | use |
|---|---|---|
| `"bid"` | CTA `(base + k) % 256` (gfx950's) | stages that use all 256 CTAs |
| `"die"` | die slot `(base + k) % 256`: fills die 0, then die 1 | a consumer stage at the slots of its producers; small stages that should stay on one die (the mixer can run its task map at the same slots of both dies, half of the rows on each: `MixPlace.dies`) |
| `"spread"` | die `k % 2`, die slot `(base + k // 2) % 128` | weight-streaming stages with fewer than 256 tasks (both dies) |

`LY.MIXA_BASE`, `LY.op_base`, `LY.mixm_base`, `LY.router_base`, `LY.PREP_BASE`, `LY.SCORES_BASE`,
`LY.sel2_cta0`, `LY.PRELUDE_CTA0` keep gfx950's bases; a stage may choose its own base and mode.

## 8. Matrix units

The weight tile is the WMMA **A** operand (16 weight rows = M); the S activation rows are the **N** columns
(B operand, read from LDS), so one weight fetch feeds every row and `D[M][N] = out[row 16 ct + N][channel
16 tile + M]`. Columns >= S repeat row S - 1: mask results.

| builder | weight (read in place) | loads a lane | B operand |
|---|---|---|---|
| `unit_bf16(c, r_w, rg, ks, K, b, coef=None, slot=0, cm=0, base=None)` | row-major bf16 `[N, K]`: row tile `rg`, 32-K step `ks` | 2 `b128` (8 VGPRs) | `bcol(c, act_off, stride, k)`: 16 bf16 of row `tcol(ct)` at K `k + 16 h` |
| `unit_f8(c, r_w, rg, kc, K, b, coef=None, slot=0, cm=CM_NT, base=None)` | FP8 `[N, K]` in aiter's (16, 16) shuffle: row tile `rg`, 128-K chunk `kc` | 4 `b128` (16 VGPRs) | `bcol8(c, act_off, stride, k)`: 64 FP8 of row `tcol(ct)` |
| `unit_a8w4(c, r_w, r_s, sr, kc, K, b, sb, coef=None, slot=0, tiles=(0, 1), cm=CM_NT, base=None)` | MXFP4 expert matrix in the gfx1250 A8W4 layout (packed `[N, K / 2]`, 16 x 16 byte tiles; w13 rows GUGU) + n32k4 scales `[N / 32, K]`: super-row `sr` (32 rows), chunk `kc` | 2 `b128` a tile + 1 scale dword | `bcol8` of the MXFP8 codes; `sb`: LDS word of this lane's activation scale dword `[kc][lane]` |

* `r_w` / `r_s`: buffer descriptors (`rsrc(addr)` or `c.rsrc_if(addr, live, nbytes)`); give a unit the base of
  the matrix it indexes (for an expert: `rsrc(c.ptr(layer, LY.P_GU) + fx.Int64(expert) * LY.GU_BYTES)`).
* `rg` / `sr`: int or wave-uniform traced. `ks` / `kc`: a Python int is best.
  `base = tile_base(c, fmt, rg, K, k0=0, t=0)` (fmt "bf16", "f8", "a8w4", "a8w4s") is the tile's one address
  register; pass it to every unit of the tile with `ks` / `kc` counted from `k0` (then all their loads use
  immediate offsets).
* `coef`: a per-lane f32 (i.e. per column N = per batch row) or `ct -> f32`: that unit's product is computed
  from zero and added as `acc + product * coef` (gfx950's form). To scale a **chain** of units once (one
  expert's K chunks, then its route weight), chain them into a fresh accumulator and fold it:
  `tot = acc_axpy(c, tot, mma_units(c, c.zero_acc(n), units), coef)`. The two differ in the last bits (a
  chain truncates against its running sum).
* A8W4 outputs: tile t of super-row `sr`, row r = matrix row `32 sr + 16 t + r`; in w13 even rows are gate and
  odd rows up of channel `16 sr + 8 t + r // 2`. Tile t accumulates into slot `slot + t`.
* `acc = mma_units(c, acc, units, nct=None)`: `acc` is a list indexed `[slot * nct + ct]`; for each unit and
  column tile one WMMA, chained through C in the order of `units` (FP8: `wmma_f32_16x16x128_fp8_fp8`, the
  F8F6F4 K order that makes the truncated sums equal aiter's). `gemm_tile(c, units, tile=0)` = from zero +
  `store_acc`.
* A rolling weight window (more units than fit in registers): issue the first D units, then per unit
  `acc = mma_units(c, acc, [window.pop(j)])`, `pin(acc)`, issue unit j + D. `pin` keeps that WMMA before the
  next loads in the instruction order; without it LLVM hoists every load to the top and the wave spills
  (`build_a8w4` in `test_base_a8w4.py` is a complete example).
* `b = load_b(c, u, ct)` and `acc = mul_b(c, u, b, acc, ct)` are the two halves of one "bf16" / "f8" WMMA
  (`mma_units` = both, unit by unit). An LDS load takes a while to return and a `pin` keeps the next
  unit's B load behind the WMMA before it, so a chain built with `mma_units` alone runs at one LDS latency
  a unit. Where the chain is long, read the B operands 1-3 units ahead (8 VGPRs a bf16 operand, 16 an FP8
  one, per column tile); `_gemm_phase` in `base.py` is the pattern, and the drivers use it.
* WMMA cost: waves w, w + 4, w + 8, w + 12 share a SIMD, and chains on one SIMD take turns. A CTA's
  WMMA rate is therefore the same however K is split; splitting K over more waves buys loads in flight and
  shorter per-wave chains of LDS reads and load issues, not WMMA time.
* **Association matters for bit identity.** A W8A8 / A8W4 chain through C rounds to fp32 after every WMMA,
  and a sum of partial chains rounds elsewhere (measured: 1e-4 of the bf16 outputs differ when 16 partials
  of K = 6144 are summed). aiter's kernels chain a K range in K order in one wave; to be bit-identical,
  chain the same K ranges: in one wave, or over several waves with the relay of section 6 (section 10 for
  W8A8, where the drivers do it; for A8W4 `flydsl_batched_gemm_a8w4_v2` chains a super-row's whole K:
  `build_a8w4(..., KS=4)` in `test_base_a8w4.py` relays it over 4 waves, bit-identical).
* Numerics: bf16 sums are exact products in a 24-bit window (rel error to float64 below 1e-6, the order of the
  K split changes the last bits); FP8 / FP4 dot products are truncated (1e-5..5e-4 from a float product):
  compare bit for bit with aiter (`gemm_a8w8_bpreshuffle`, `flydsl_batched_gemm_a8w4_v2`), not with torch.

## 9. Activation staging and quantization

Sources: `src` is a mailbox address, or `("mb", addr)` / `("global", addr)` (a plain bf16 buffer `[S][row_elems]`).
All end with `c.barrier()`.

| call | result in LDS |
|---|---|
| `stage_bf16(c, src, n_elems, act_off, stride, batch=12, row_elems=None, elem0=0)` (`stage_bf16_mb`, `stage_bf16_global`) | bf16 rows `[S][n_elems]` := elements `[elem0, elem0 + n_elems)` of the source rows (`elem0` may be traced) |
| `stage_f8(c, src, n_elems, act_off, stride, row_elems=None, elem0=0, amax_known=False, xform=None, batch=12)` (`stage_f8_mb`) | FP8 rows (4 codes a word) := SGLang's per-token dynamic quantization, bit-identical to `per_token_group_quant_fp8(x, group_size=n_elems)`; `ASC[t]` = max(amax, 1e-10) / 448, `AINV[t]` = 1 / `ASC[t]` in the LDS tail. `amax_known`: the scales are already in `ASC` / `AINV` (one pass). `xform(row, elem, f32)`: applied first |
| `stage_mx8(c, src, n_elems, act_off, stride, sc_off, row_elems=None, elem0=0, batch=8)` | MXFP8 codes rows and E8M0 scales `[n_elems / 128][32 rows]` dwords at `sc_off` (byte j = block `4 kc + j`): aiter's MoE rule (RoundUp exponent, RNE codes) |

Pieces: `fp8_scale(amax) -> (scale, inv)`, `fp8_quant4([4 f32], inv, clamp=True) -> dword` (`clamp=False`
only where every |v| is at most the amax the scale was made from), `clamp448`, `fp8_pack4`, `fp8_bf16x8(lo, hi)` (8 codes -> bf16, exact),
`bf16_mag(word)` / `mag_f32(mag)` (max |x| of a pair as an integer), `mx8_scale(amax) -> (e8m0, 2^(127 - e))`,
`mx8_quant_block(16 pair words) -> (e8m0, [8 dwords])`.

`stage_f8` without a known amax makes two passes: amax, then the quantization, from the registers when a
thread's items fit one poll round (`S * n_elems / 4 / 512 <= batch`: S <= 8 for K = 2560) and from a re-poll
otherwise. A producer that can publish its rows' amax (as `og_amax`) saves the consumer a pass. For S = 4, 8,
16, 32 a row owns 512 / S consecutive threads (one wave or half-wave max a row partial, one scale load a
thread: 921 instructions at S = 4, K = 2560, against 1215 for the general mapping); S = 12, 20, 24, 28 take
the general mapping (thread t takes items t, t + 512, ..; a wave max a round). Both are bit-identical to
SGLang's quantization.

## 10. GEMM drivers

```python
act_gemm8(c, stage, segs, nti, rg_of, emit, K=2560, ks=1, sk=None, act=None, cm=CM_NT, depth=None, wk=None)  # W8A8
act_gemm (c, stage, segs, nti, rg_of, emit, K=2560, ks=4,          act=None, cm=0,     depth=None, wk=None)  # bf16
```

* `segs`: `[(weight address, row-scale address, row tiles)]` (`act_gemm`: `[(weight address, row tiles)]`); two
  entries for two params stacked by row tile (QSA `qkv_proj` + `index_qk_proj`).
* `nti` tile slots a CTA; slot i is row tile `rg_of(i)` (`i` and the result traced, increasing in i;
  `lambda i: c.bid + i * c.G` is "tile rg on CTA rg % 256"). A slot whose tile is past the last one is empty
  (no traffic, nothing emitted).
* `ks` in (1, 2, 4, 8, 16): the waves a tile's K is split over (must divide K / 128, or K / 32 for bf16); a
  wave chains its K part in K order. `16 / ks` tiles run at once (`ng`); `ceil(nti / ng)` rounds. Wave w
  has K part `w // ng` of the tile in group `w % ng`.
* **W8A8 association (`sk`, default `ks`; must divide `ks`).** The output is `sum over sk K parts, in K
  order, of ((part's accumulator) * w_scale) * x_scale` in fp32: exactly what `aiter.gemm_a8w8_bpreshuffle`
  with split_k = `sk` computes before its one bf16 rounding. `harness.aiter_split_k(M, N, K)` returns aiter's
  split_k for a shape on this device (its tuned row, else its fallback kernel). Measured (256-CU MI455, this
  image): in_proj `[16512, 2560]` and QSA `[13312 / 640, 2560]`: 1 for every M; out_proj / o_proj `[2560,
  6144]`: 4 for M = 4, 8, 16 and 8 for M = 32 (other M: ask the function at build time).
  **Every `ks` that is a multiple of `sk` is bit-identical to aiter** (tested: the three shapes, S = 4..32,
  `ks / sk` = 1, 2, 4): the `ks / sk` waves of one aiter part relay the accumulator (section 6), one phase
  after the other. `ks` is therefore a pure speed choice: a larger `ks` puts more of a tile's weights in
  flight before the activation arrives (a wave holds at most 48 loads = 12 FP8 chunks) and costs `ks / sk`
  phases (a barrier and its WMMAs each). in_proj: `ks=2` (10 chunks a wave, 5 of 8 tile groups used); a
  `ks` with `16 / ks` below the tiles a CTA has needs a second round.
* bf16 (`act_gemm`): the `ks` partials are added in K order (no relay: there is no reference association
  to keep, and the relative error to float64 stays below 1e-6).
* Flow: the first `depth` units of the wave's first tile are issued (default 8 FP8 chunks / 16 bf16 steps =
  32 `b128` loads = 16 KB a wave that has a tile; at most 48 loads), then `stage()` stages the activation into the LDS rows
  `act` = (offset, stride) (default `(c.M.ACT, act_stride8(K))` / `act_stride(K)`), for W8A8 with `ASC` set
  (`stage_f8`); then the WMMAs, each followed by the issue of the unit `depth` further on (a rolling window)
  and by the LDS read of a B operand up to 3 units ahead; after a wave's last unit: `store_acc`; after the
  barrier (one per relay phase): `emit(e)`. The next round's first `depth` units are issued before the
  barrier that follows the emit.
* A wave without a tile (wave-uniform) skips its chain (its exchange slot holds zeros), and a CTA without a
  tile in a round (`rg_of` of the round's first slot is past the last tile) skips the round: `rg_of` must
  be increasing in i, and slots `[r * 16 / ks, (r + 1) * 16 / ks)` are round r.
* In a stamping build (section 12) the drivers mark `TL_GEMM_ISSUED` (8: first weights issued),
  `TL_GEMM_STAGED` (9: `stage()` returned), `TL_GEMM_MMA` (10: a round's accumulators exchanged),
  `TL_GEMM_EMIT` (11: the last round's puts issued).
* `wk = (weight row length, first K)`: run over a K slice of wider weight rows (the first K may be traced).
* `emit(e)` is called once a round on every thread with an `Emit`: the round's tiles share all 512 threads
  (`e.tpt` threads a tile, a multiple of 8); a thread owns row pair `e.p` of its tile. The row scales a thread
  needs are loaded before the weights are issued.

| `Emit` field | meaning |
|---|---|
| `e.i`, `e.rg`, `e.live` | the thread's tile slot, its row tile, whether the thread has a tile (per thread) |
| `e.q`, `e.p`, `e.tpt` | index of the thread among its tile's threads, `q % 8`, threads a tile |
| `e.val(t)` | `(v0, v1)`: outputs (f32) of weight rows `16 rg + 2 p` and `+ 1` for batch row t; round to bf16 for aiter's bits |
| `e.raw(r, t)` | the plain accumulator sum of weight row r of the thread's tile (the `sk` parts added, unscaled) |

Ready emitters: `emit_bf_rows(c, mbx, row_words, valid=None)` (bf16 pairs `[S][row_words]`, pair
`t * row_words + 8 rg + p`) and `emit_f32_rows(c, mbx, row_words, valid=None)` (f32 pairs, pair
`t * row_words + 16 rg + r`). A custom emitter loops `for p0 in range_constexpr(0, 8 * c.S, e.tpt)` with
`q = e.q + p0`, `t = q // 8`, guarded by `(q < 8 * c.S) & e.live` (see `slice_emit` in `test_base_gemm.py`).

CTAs without any tile still stage the activation (their waves skip the WMMAs); a stage whose tasks cover few
CTAs wraps the call in a CTA-uniform `if c.placed(base, mode) < ntasks:` (in a `@flyc.jit` stage function).

**Weights before the stage's inputs exist.** `stage()` runs once the first weights are issued, so whatever
a CTA still has to do before this GEMM's input can exist (the end of the stage before: its last reductions
and puts) can run inside the callback, in front of the staging call: then that CTA's weights are in flight
that much earlier. Keep such work light in registers (the window holds 128
VGPRs).

## 11. Residual-stream sources

`src = (kind, addr, ssq_kind, ssq_addr, nparts)`: kind `"global"` (bf16 `[S][10240]`), `"mb"` (a mailbox of
bf16 pairs), `"embed"` (`(kind, embedding table address)`: rows `[vocab][2560]`, the 4 branches identical, the
tokens in LDS `EMB_TOK`). `ssq_*`: the producers' sum-of-squares partials f32 `[S][4][nparts]`.

| call | does |
|---|---|
| `h_words(c, src, t, word_idx)` | Int32 bf16 pair words of row t (one batched poll for a mailbox) |
| `h_quads(c, src, [(t, q)])` | 4 f32 (elements 4 q ..) each |
| `src_rstd(c, src, rstd_off)` | LDS `[S][4]` f32 := rsqrt(mean(H[t, b]^2) + eps), from the partials (a wave a (row, branch), one wave sum) or, for `"embed"`, from the embedding rows; ends with the barrier |
| `hn_value(c, rstd_off, t, k, hv, wn)` | bf16-rounded Gemma norm of element k: `hv * rstd[t][k // 2560] * (1 + wn)` |

`combine_rows` is package S1's (`stages/mix.py`); `base.combine_rows` is a stub that says so. Its pieces:
`h_words` / `c.poll` for H and the `injp` partials, `Emit.val` as `block_val`, `c.put_bf` / `c.put`, `xred`.

## 12. Harness and host-side contract

```python
launch = build_stage_kernel(key, body, name="stage", prologue=False, stop=True, stamps=False)
launch(h_in, h_out, ptab, scratch, epoch, launch_id, stream=...)   # 256 x 512, as a real launch
```

`body(c)` runs the stage(s) under test (`c.fresh()` between stages). `prologue`: run `c.load_tables()` first.
`stop=False`: a timed-out wait sets the guard's error words and the launch runs on (debugging; the default
stops the launch with a deliberate GPU fault). `stamps`: see below.

Host contract (B2 implements the fixtures; `harness.StageHost` is the reference):

* `h_in`, `h_out`: bf16 `[S, 10240]`. `ptab`: int64 `[(n_layers + 2) * N_PTR]`, row `layer` = `LY.P_*`, row
  `n_layers` = `LY.G_*`, row `n_layers + 1` = the final mixer's. `scratch`: `LY.scratch_layout(n_layers + 2,
  S, R)` bytes, zeroed once. `epoch`: int32, word 0 the step, words 1-2 the wait deadline in clock ticks
  (`guard.deadline_ticks(seconds)`, int64), words 3-5 the guard's error words (all zero after a clean launch);
  from `LY.EPOCH_OWN` on a pair a CTA, its own step (`LY.EPOCH_WORDS` words in all).
* Tag of a launch: `LY.launch_tag(step, launch_id) = step * 64 + launch_id + 1`.
* Publish an input: pair i of region `"L<layer>.<name>"` = int32 at `regions[name] + 8 i` (value) and `+ 4`
  (tag := the launch's tag). In a captured graph compute the tag on the device (`epoch[:1] * 64 +
  launch_id + 1`).
* Read an output: the value words of the region's pairs; every pair the stage must write carries the
  launch's tag (a stale tag = not written).
* After every step `epoch[:1].add_(1)` (a device op, captured in the graph). Never launch a
  `(step, launch_id)` twice. A build with `steps="own_end"` moves the step on itself, word 0 included.
* Launch through a `CompiledFunction` (`aiter...tensor_shim._run_compiled(launch, *args, stream)`), never by
  calling the `@flyc.jit` launcher (it re-traces every call).

`aiter_split_k(m, n, k)`: aiter's split_k for an FP8 `[m, k] x [n, k]` GEMM on this device (section 10).

`StageHost(key, deadline_s=20, stamps=False)`: `.scratch`, `.epoch`, `.ptab`, `.h_in`, `.h_out`;
`set_ptr(row, slot, tensor)`; `publish(layer, name, values, launch_id=0, pair0=0, tag=None)`;
`read(layer, name, pairs=None, ...)`; `region(layer, name)` (int32 `[pairs, 2]` view); `written(layer, name)`;
`tag()`, `tag_dev()`, `next_step()`, `error_words()`; `run(launch)`; `capture(launch, launch_ids=(0,),
before=None, after=None)` -> CUDA graph of [before; launches; after; step += 1]; `stage_ticks(p0, p1)`.

Timing: a stamping build stores the 100 MHz clock of thread 0 of every CTA into the int64 `[256][48]` buffer at
global slot `G_TIMELINE`: `TL_ENTER` (0) before the body, `TL_DONE` (1) when every wave is done, `TL_STORED`
(2) once the CTA's stores are acknowledged; a stage adds `c.stamp(k)` marks (k in 3..7 and 16..47 are free;
8..13 are the library's: `TL_GEMM_ISSUED / STAGED / MMA / EMIT`, `TL_STAGE_POLLED / SCALED`). Stage time =
`max(TL_DONE) - min(TL_ENTER)` over the CTAs, read after a graph replay (ticks of the device clock). A stamp sits
where control flow puts it (after a poll loop, after a barrier); loads that are only issued around it may
be scheduled on either side. `test_base_timing.py` (`make_publisher`, `measure`) is the pattern for a
stage latency measured from its producers' publish.

## 13. Worked examples

`test/kernels/qwen38_gfx1250/test_base_examples.py` holds both, with their tests (eager + CUDA graph replay):

```python
def stage_example_proj(c, layer):                      # GEMM: weights in place -> act_gemm8 -> mailbox
    x = c.mb(layer, "a.mixx")
    act_gemm8(
        c,
        lambda: stage_f8(c, x, HIDDEN, c.M.ACT, LY.act_stride8(HIDDEN)),
        [(c.ptr(layer, LY.P_IP), c.ptr(layer, LY.P_IP_S), LY.IP_RG)],
        -(-LY.IP_RG // c.G),                           # 5 tile slots a CTA
        lambda i: c.bid + i * c.G,                     # slot i = row tile bid + 256 i
        emit_bf_rows(c, c.mb(layer, "ip"), LY.IP_ROWS // 2),
        K=HIDDEN, ks=1,                                # aiter's split_k for this shape: bit-identical;
    )                                                  # ks=2, sk=1 (relay) is as exact and faster (15.2)

@flyc.jit
def stage_example_rownorm(c, layer):                   # non-GEMM: poll -> wave / block reductions -> put
    S, NP = c.S, HIDDEN // 2
    row = c.placed(0, "die")                           # one task a row, all on die 0
    x, og, amx = c.mb(layer, "a.mixx"), c.mb(layer, "og"), c.mb(layer, "og_amax")
    if row < S:                                        # CTA-uniform: idle CTAs skip the stage together
        ni = -(-NP // THREADS)
        idx = [fx.min(c.tid + i * THREADS, NP - 1) for i in range(ni)]
        oks = [c.tid + i * THREADS < NP for i in range(ni)]
        got = c.poll([(x, row * NP + idx[i], 1, oks[i]) for i in range(ni)])
        vals = [bf2_f32(g[0]) for g in got]
        ss = fx.Float32(0.0)
        for lo, hi in vals:
            ss = ss + lo * lo + hi * hi
        tot = c.block_sums([ss])[0]
        rstd = hw_rsq(tot * (1.0 / HIDDEN) + EPS)
        amax = fx.Float32(0.0)
        for i in range_constexpr(ni):
            y0, y1 = bf16_round(vals[i][0] * rstd), bf16_round(vals[i][1] * rstd)
            amax = fx.max(amax, fx.max(fx.max(y0, -y0), fx.max(y1, -y1)))
            if oks[i]:
                c.put_bf(og, row * NP + idx[i], y0, y1)
        top = c.block_maxs([amax])[0]
        if c.tid == 0:
            c.put(amx, row, top, split=False)
```

The test of a stage: `launch = build_stage_kernel(key, lambda c: stage_xxx(c, 0), name=...)`;
`host = StageHost(key)`; `host.set_ptr(...)` for the weights; `host.publish(0, "a.mixx", x)`; `host.run(launch)`;
`assert host.error_words() == [0, 0, 0]`; `host.read(0, "ip")` against the reference; `host.next_step()`; then
`host.capture(launch, before=lambda: host.publish(..., tag=host.tag_dev()), after=...)` and replays.

## 14. Budgets and checks

* Time: a wave's instruction rate is fixed, so the instruction count of the path every
  wave walks is the first thing to look at in the `.s` (`insts` in the stats counts the whole kernel).
* VGPRs a wave (256): weights in flight (FP8 chunk 16, bf16 step 8, A8W4 tile-chunk 8 + 1 scale), B operand
  (16 FP8 / 8 bf16), accumulators (8 a column tile and slot), polls (2 a pair in the batch, live across the
  wait and, when a thread's items fit one round, across the amax barrier), plus about 30 of ids and addresses.
  CPU compile stats, no spills: W8A8 K = 2560 `ks=1` (window 8 chunks, poll batch 12, B operands 3 ahead):
  205 (S = 4), 218 (8), 255 (12), 233 (16), 234 (32); K = 6144: 229-231 (`ks=4`, S = 4, 8, 16), 198 (`ks=8`,
  S = 32), 253 (`ks=1`, S = 12). S = 12 (the general `stage_f8` mapping) is at the limit: a stage that adds
  live values around a driver lowers `depth` (the window) or the staging `batch`.
* Compile on CPU and read the stats (no GPU): `FLYDSL_GPU_ARCH=gfx1250 GPU_ARCHS=gfx1250
  SGLANG_AMD_MONO_BLOCKS=256`, `flyc.compile(launch, *[0] * 6, fx.Stream(None), compile_only=True)`, then
  the kernel stats of the code object: `vgpr_count`, `vgpr_spill` (must be
  0 in hot paths), `lds_bytes` (325632), and the `.s`. In the `.s`: weight loads `buffer_load_b128 ...
  offset:N th:TH_LOAD_NT` off one address register; puts `buffer_store_b64 ... scope:SCOPE_DEV` under
  `s_and_saveexec` pairs; polls `buffer_load_b64/b128 ... scope:SCOPE_DEV` + `s_sleep 1`; barriers
  `s_wait_dscnt 0x0; s_barrier_signal -1; s_barrier_wait` and never `s_wait_loadcnt 0x0` next to them.
* The code object keeps the whole 318 KB arena (the context touches it once), so a WGP holds one CTA.
