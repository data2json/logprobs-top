---
layout: post
title: "L10 Part 4: Two Ways to Run Layer 10 on CPU—A Distillation Surprise and 42 KB of C99"
subtitle: "Why unmodified Qwen3.5-0.8B beat gradient distillation, and slicing 99.34% off Qwen3.5-4B's Layer-10 MLP."
date: 2026-12-20 05:28:00 +0000
tags: [l10, c99, avx2, distillation, cpu, qwen, systems]
---

*Part 4 of the 5-part Layer-10 series. [Part 3]({% post_url 2026-12-20-l10-part-3-four-microsecond-router %}) covered our `4.13 µs` pre-tokenizer hash router (`74.5%` exact trit, `99.92%` within-1-trit). Here we push CPU-only (`0` bytes GPU VRAM) routing to **`90.5%–99.5%` exact trit accuracy**. (See also our earlier [Dec 13 C99 summary]({% post_url 2026-12-13-pure-c99-zero-vram-prompt-router %})).*

- **Code, C99 engine & eval logs:** [github.com/data2json/qwen-l10](https://github.com/data2json/qwen-l10/tree/blog-2026-12-20-part4) (`scripts/distill_qwen08b_l10_token_router.py`, `c99/qwen4b_l10_w8a32.c`, `logs/qwen08b_l10_tokdistill_eval.json`, `logs/autoresearch_c99_w8a32_loop.tsv`)

---

## 1. Path A (`Qwen3.5-0.8B` `L0–10`): When Step-0 Linear Ridge Beats Gradient Distillation

To get past bag-of-n-grams without paying for a 4B forward pass on CPU, our first bet was **co-distilling `Qwen3.5-4B` `L0–10` (`d = 2560`) into `Qwen3.5-0.8B` `L0–10` (`d = 1024`)** (`scripts/distill_qwen08b_l10_token_router.py`).

Both models share the exact same 11-layer hybrid block layout (`3 DeltaNet → L3 FullAttn → 3 DeltaNet → L7 FullAttn → 3 DeltaNet L8..10`). We built a multi-granularity GPU distillation rig:
- Multi-tap unit-RMSNorm readout across `tap_layers = [1, 3, 5, 7, 8, 9, 10]` (`7 × 1024 = 7,168` dims).
- Token-by-token (`t >= 1`, masking the `t = 0` `<bos>` sink) supervision heads on `L3`, `L7`, and `L10`'s `17` active channels.
- An algebraically foldable `1024 × 1024` linear embedding adapter (`W_emb = I + Δ_emb` with muP `1/sqrt(d)` LR scaling `3.5e-6`), designed to fold into `E' = E @ (I + Δ_emb)^T` at export (`0` extra bytes or FLOPs).

Before Step 1 of AdamW ran, we initialized the `7,168 -> 4` readout head via closed-form Ridge regression over **unmodified, frozen `Qwen3.5-0.8B` `L0–10` states** (`step_0_warmstart`), and logged unseen `val_lima` (`N = 155`) and unseen `val_ext` (`N = 2,000`) every half-epoch (`logs/qwen08b_l10_tokdistill_eval.json`):

| Checkpoint (`Qwen3.5-0.8B` `L0–10` vs. `4B` Teacher) | Train Probe Trit Acc | Unseen `val_lima` (`155`) | Unseen `val_ext` (`2,000`) | `val_ext` Mean *r* |
|---|---:|---:|---:|---:|
| **`step_0_warmstart` (`0` gradient steps, frozen `0.8B`)** | `91.45%` | `90.32%` | `90.44%` | **`0.9780`** |
| **`step_0_warmstart + ridge_refit` (Selected Winner)** | `92.05%` | **`90.48%`** | **`90.58%`** | **`0.9779`** |
| `ep1_step789` (`0.5` epoch AdamW + `L3/L7/L10` losses) | `91.10%` | `88.39%` | `89.26%` | `0.9735` |
| `ep1_step1578` (`1.0` epoch AdamW, `||Δ_emb||_F = 0.049`) | **`92.70%`** | `88.55%` | `89.34%` | `0.9753` |
| `ep1_step1579` (end of run) | `92.45%` | `88.06%` | `89.18%` | `0.9753` |

Every gradient step improved `train_probe` (`91.45% -> 92.70%`) while **degrading both unseen validation sets by `1.2–2.4 pp`**. Early stopping rejected all gradient updates and exported Step 0.

That negative result is more interesting than if fine-tuning had won: **an untouched `0.8B` base model (`d = 1024`) and an untouched `4B` base model (`d = 2560`) already form the same 4D prompt manifold in `layers[0..10]` up to a linear Ridge readout (`r = 0.975–0.981`, `100.0%` within-1-trit, `0.0%` `L ↔ H` flips).** Even a 10-layer frozen `0.8B` INT8 slice (`348.3 MB`, `logs/qwen08b_sliced_cpu_eval.json`) hits **`90.50%` exact trit (`r = 0.9808`) at `87.6 ms` p50** in CPU `W8FP32`, and **`89.17%` (`r = 0.9776`) at `44.9 ms` p50** in per-channel `W8A8`.

---

## 2. Why PyTorch CPU Struggles on Direct `Qwen3.5-4B` `L0–10`

To reach `>99%` exact parity with GPU BF16 `Qwen3.5-4B` without touching GPU VRAM, you have to run `4B`'s own `layers[0..10]` on CPU (`logs/qwen4b_l10_int8_cpu_eval.json`). On PyTorch CPU, you hit an awkward trade-off:
- **`W8A8` (`FBGEMM`, `153.7 ms` p50):** dynamic `uint8` activation quantization clips residual outliers, dropping exact trit accuracy from `99.50%` to **`92.08%`** (`72.0%` 81-cell match—barely ahead of `0.8B` at `3.4x` the latency).
- **`W8FP32` (`OneDNN`, `99.50%` trit, `98.0%` 81-cell, `r = 0.9999`):** preserves `FP32` activations, but unpacks `1.2B` weights into `5.1 GB` of `FP32` RAM on startup (**`22.26 s` init**) and takes **`516.95 ms` p50** per prompt.

---

## 3. Path B (`c99/qwen4b_l10_w8a32.c`): `99.34%` Dead-Channel Cleave and Haswell Hillclimb

We wrote a standalone `W8A32` C99 engine (`libqwen4b_l10_w8a32.so`, linking only `libc + libm + libgomp`) built around three structural properties of the `L0–10` slice:

1. **Exact backward cleave on `L10.mlp.down_proj` (`0.0000` error):** Nothing downstream of Layer 10 runs, and our `4 × 21` projection only reads **17 channels** of `mean_h10` (`[0, 2, 3, 7, 14, 17, 19, 29, 39, 46, 47, 55, 59, 334, 1010, 1538, 2472]`). Because `h10 = h10_mid + down_proj(silu(gate) * up)`, rows outside those 17 indices never affect the output. Slicing `L10.mlp.down_proj` from `[2560, 9216]` down to **`[17, 9216]`** drops **`2,543 / 2,560` rows (`99.34%`)** losslessly.
2. **`0.62 ms` `mmap` cold boot + `16×6` AVX2 FMA micro-kernel + ragged `cu_seqlens` batching:** Pre-transposed 16-row `INT8` weight panels (`1.15 GiB`) are mapped read-only via `mmap` (shared across worker processes by the OS page cache) and dequantized tile-by-tile in L1 cache into 15 of Haswell's 16 `YMM` registers (`2 × 8` output channels × `6` tokens = `12` `YMM` accumulators), while `q4b_l10_forward_ragged_batch` concatenates prompts into `[total_tokens, 2560]` with `0` padding FLOPs:

```c
// L1-packed 16x6 W8A32 micro-kernel (15/16 YMM registers used; ~18 uops/iter fits Haswell's 64-uop LSD)
for (int k = 0; k < kt; k++) {
    __m256 vw0 = _mm256_load_ps(wp + 0), vw1 = _mm256_load_ps(wp + 8), vx;
    vx = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(vw0, vx, c00); c10 = _mm256_fmadd_ps(vw1, vx, c10);
    vx = _mm256_broadcast_ss(xp + 1); c01 = _mm256_fmadd_ps(vw0, vx, c01); c11 = _mm256_fmadd_ps(vw1, vx, c11);
    vx = _mm256_broadcast_ss(xp + 2); c02 = _mm256_fmadd_ps(vw0, vx, c02); c12 = _mm256_fmadd_ps(vw1, vx, c12);
    vx = _mm256_broadcast_ss(xp + 3); c03 = _mm256_fmadd_ps(vw0, vx, c03); c13 = _mm256_fmadd_ps(vw1, vx, c13);
    vx = _mm256_broadcast_ss(xp + 4); c04 = _mm256_fmadd_ps(vw0, vx, c04); c14 = _mm256_fmadd_ps(vw1, vx, c14);
    vx = _mm256_broadcast_ss(xp + 5); c05 = _mm256_fmadd_ps(vw0, vx, c05); c15 = _mm256_fmadd_ps(vw1, vx, c15);
    wp += 16; xp += 6;
}
```

3. **6-cycle kernel hillclimb on 2014 Haswell DDR3 (`logs/autoresearch_c99_w8a32_loop.tsv`):**

| Cycle | Kernel Change (`i7-4790K`, 4 threads, `0` GPU VRAM) | Ragged `prompts/s` | Single `p50` | Decision & Cause |
|---:|---|---:|---:|---|
| `0` | `pack16` `16×6` `vbroadcastss` AVX2 FMA baseline | `5.045/s` | `166.20 ms` | `KEEP` |
| `1` | AVX2 8-wide polynomial `fast_exp`/`fast_silu` + `-fno-math-errno` | `5.177/s` | `161.77 ms` | `KEEP` |
| `2` | `4×` FMA inner unroll + L2 `_mm_prefetch` | `4.849/s` | **`207.86 ms`** | `DISCARD` — overflowed Haswell 64-µop Loop Stream Detector |
| `3 / 3b` | Shared `X_pack` reuse + `2×` LSD-safe unroll *(re-run after killing stray `vLLM` CPU hog)* | `5.162/s` | `163.75 ms` | `KEEP` |
| `4` | Smaller `KC = 128` tile (`TB_SUPER = 24`) | `5.122/s` | `164.39 ms` | `DISCARD` — extra DDR3 bandwidth passes |
| `5 → 6` | `2×64` register-blocked Gated-DeltaNet recurrence (full `N = 300` verify) | **`5.911/s`** | **`159.42 ms`** | **`CONVERGED`** (`99.50%` trit, `98.00%` cell-81, `r = 0.99995`) |

---

## 4. The Zero-VRAM CPU Pareto Frontier (`i7-4790K`, Locked-Out `LIMA-test` `N = 300`)

Putting Parts 3 and 4 side by side on the exact same 4-core 2014 Haswell CPU (`CUDA_VISIBLE_DEVICES=""`, `logs/zero_vram_cpu_routers_comparison.json`):

| Zero-VRAM CPU Router | Runtime | Disk | Cold Init | Single `p50` | Exact Trit | 81-Cell | Within-1-Trit | Mean *r* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **C99 Pre-Tokenizer INT8 MLP** *(Part 3)* | Pure C99 | `1.78 MB` | `0.4 ms` | **`0.0041 ms`** | `74.50%` | `30.0%` | `99.92%` | `0.8733` |
| **Frozen `0.8B` `L0–9` + Ridge (`W8A8`)** | PyTorch CPU | `348 MB` | `~6 s` | **`44.91 ms`** | `89.17%` | `61.3%` | `100.0%` | `0.9776` |
| **Frozen `0.8B` `L0–9` + Ridge (`W8FP32`)** | PyTorch CPU | `348 MB` | `~6 s` | `87.57 ms` | `90.50%` | `66.3%` | `100.0%` | `0.9808` |
| **Direct `4B` `L0–10` Cleaved (`W8A8`)** | PyTorch FBGEMM | `1.52 GB` | `24.0 s` | `153.69 ms` | `92.08%` | `72.0%` | `100.0%` | `0.9911` |
| **Direct `4B` `L0–10` Cleaved (`W8FP32`)** | PyTorch OneDNN | `1.52 GB` | `22.3 s` | `516.95 ms` | `99.50%` | `98.0%` | `100.0%` | `0.9999` |
| **Direct `4B` `L0–10` C99 `W8A32`** | **Pure C99** | `1.15 GiB` | **`0.62 ms`** | **`159.42 ms`** | **`99.50%`** | **`98.0%`** | **`100.0%`** | **`0.99995`** |

---

## Next in the Series

We now have a smooth latency/accuracy ladder from `4.1 µs` (`74.5%`) to `45 ms` (`89.2%`) to `159 ms` (`99.5%`)—or `20 ns` (`100.0%`) if you tap Layer 10 mid-prefill on GPU. In **[Part 5]({% post_url 2026-12-20-l10-part-5-routing-inference-and-judges %})** (the finale), we cover what that `81`-cell coordinate actually drives: the `2,592-byte` Empirical-Bayes lookup table (`-47.6%` KV-cache reservation), a model-agnostic 12-question `Intern-Decision-4B` router (`r = 0.884` with zero Qwen weights), zero-extra-pass specialist judge slot packing (`12 / 16` `noul` slots), and why `L0–10` invariance lets trunk-frozen rank-1 GRPO work.
