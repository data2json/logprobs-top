---
layout: post
title: "A 42 KB Pure C99 Zero-VRAM Prompt Router"
date: 2026-12-13 00:03:00 +0000
tags: [systems, c99, routing, qwen, inference, series]
---

*Part 3 of a 7-part series of field notes on small-model post-training, residual-stream geometry, and bare-metal inference. [Read Part 2 here.]({{ "/2026/12/layer10-attention-sink-mirage-and-manifold-steering/" | relative_url }}) For the full C99 code, `104.6K`-teacher autoresearch cycles, `0.8B` distillation audit, and model-agnostic judge router behind this note, see [L10 Part 3]({% post_url 2026-12-20-l10-part-3-four-microsecond-router %}), [Part 4]({% post_url 2026-12-20-l10-part-4-distilling-and-slicing-l10-on-cpu %}), and [Part 5]({% post_url 2026-12-20-l10-part-5-routing-inference-and-judges %}).*

---

In Part 2, we found that by Layer 10 (of 32), `Qwen/Qwen3.5-4B` has already separated any prompt along 4–6 orthogonal semantic axes inside its residual stream—and truncating the model to `layers[0..10]` reproduces those coordinates to `r = 0.9999+`.

That immediately raises a bare-metal systems question: **can we run that router with 0 bytes of GPU VRAM, zero PyTorch, and zero trained classifier weights?**

Yes. We built two layers of it in pure C99:
1. A **`384-byte` (`19.7 ns`)** lossless algebraic collapse of the Layer-10 feature pipeline into an L1-cache-resident `81`-row (`3⁴`) routing table (`2,592 bytes`).
2. A **`42 KB` pure C99 `W8A32` `mmap` engine** (`libqwen4b_l10_w8a32.so`) that slices `L0–L10` straight out of `Qwen3.5-4B` and runs on CPU at **99.50% accuracy (`r = 0.99995`)**, **`0.62 ms` boot**, **`159.4 ms` p50**, and **510,749 prompts/day** on a single 2014 4-core Haswell `i7-4790K`—plus a `1.8 MB` C99 INT8 hash tier that hits **33.65 billion prompts/day** on the same 4 cores.

---

## 1. The `384-Byte` (`19.7 ns`) Algebraic Collapse

Every stage of the Compact 4D Layer-10 feature pipeline—z-scoring, 6-channel PCA, `[1, W, log(1+W), 1/W]` OLS length residualization, and whitened `K = 4` Varimax rotation—is **affine**.

That means the entire pipeline collapses algebraically (`1.07e-14` max error in float64, `2.51e-6` in float32, and `100.00%` exact cell match on held-out `N = 300` LIMA test) into a **`384-byte`** float32 parameter block—a `4 × 21` weight matrix (`336 B`), `4` bias floats (`16 B`), and `8` trit thresholds (`32 B`)—over just **17 sparse channels** of `mean_h10` (`[0, 2, 3, 7, 14, 17, 19, 29, 39, 46, 47, 55, 59, 334, 1010, 1538, 2472]`) plus 4 surface scalars `[rp_count, W, log1p(W), 1/W]`.

Quantizing each of the 4 orthogonal axes into `Low / Med / High` (`3⁴ = 81` regimes, `100%` populated in LIMA train and test) is a branchless base-3 index into a **`2,592-byte`** (`81 × 32 B`, 8% of L1 data cache) Empirical-Bayes prior table:

```c
const int t0 = (z[0] > p25[0]) + (z[0] >= p75[0]);
const int t1 = (z[1] > p25[1]) + (z[1] >= p75[1]);
const int t2 = (z[2] > p25[2]) + (z[2] >= p75[2]);
const int t3 = (z[3] > p25[3]) + (z[3] >= p75[3]);
const RoutingPrior81 prior = ctx->table[27*t0 + 9*t1 + 3*t2 + t3];
```

In C99 (`trit_router_81.c`), that executes in **`19.7 ns`**. Each 32-byte `RoutingPrior81` row packs:
- `temperature` (`[0.18, 0.90]`) & `top_p` (`[0.85, 0.96]`)
- `budget_log_base`, `budget_log_slope`, and `token_budget_p90`
- `cot_verbosity_scale` (`0.40 / 0.70 / 1.00` for the `L17/19/21` quartet from Part 2)
- `lora_route_id` (`0..5`, routing `L11..31` adapters over a shared `L0..10` trunk)
- `solver_route_id` (`DIRECT_INSTRUCT`, `TELEGRAPHIC_COT`, `CODE_SANDBOX_VERIFY`, `STRUCTURED_OUTLINE`)
- `few_shot_card_id` (`0..80`) & `eval_rubric_id` (`0..5`)

---

## 2. Why Write a Pure C99 `W8A32` Engine (`42 KB`)?

If you want to route *before* GPU prefill starts—keeping 100% of GPU VRAM free for generation—you need to run `Qwen3.5-4B`'s `L0–L10` on CPU.

PyTorch CPU has a painful gap here: it doesn't have a native on-the-fly `INT8 → FP32` (`W8A32`) GEMM. So it forces you to pick between two bad options:
- **Dynamic `W8A8` (`FBGEMM`):** crushes outlier activations, dropping exact trit accuracy to **`92.1%`** (`72.0%` 81-cell accuracy).
- **`W8FP32` (`OneDNN`):** upcasts `1.2B` weights to `5.1 GB` of `FP32` in RAM, taking **`22.3s` to initialize** and **`517 ms` p50** per prompt.

Our pure C99 library (`libqwen4b_l10_w8a32.so`, `42 KB`, linking only `libc + libm + libgomp`) sidesteps both:

1. **`0.62 ms` cold `mmap` boot:** maps `1.15 GiB` of pre-transposed 16-row `INT8` panels directly from disk—shared read-only by the OS kernel across unlimited worker processes with zero RAM duplication.
2. **Exact `L10` dead-channel cleave:** `2,543 / 2,560` rows (**`99.34%`**) of `L10.mlp.down_proj` are never read by the 17-channel projection. Slicing it to `[17, 9216]` is mathematically lossless (`0.0000` error).
3. **Custom AVX2/FMA kernels:** L1-packed `16×6` `vbroadcastss` FMA + AVX2 `fast_silu` + register-blocked Gated-DeltaNet + ragged zero-padding batches—sustaining ~79% of Haswell's theoretical FP32 FMA ceiling and cutting single-prompt `p50` from `517 ms` → **`159.4 ms`** (`3.24×` faster than PyTorch).

### CPU Pareto Frontier (`0` Bytes GPU VRAM, `i7-4790K` 2014 4-Core Haswell)

| Router Tier | Runtime | Disk | Init | p50 Latency | Throughput (4c) | Exact Trit Acc | Mean *r* |
|---|---|---:|---:|---:|---:|---:|---:|
| **C99 INT8 Hash** (`tr81_route_pre_prefill`) | Pure C99 | `1.8 MB` | `0.4 ms` | `0.004 ms` | **389,438/s** (`33.6B/d`) | `74.50%` | `0.8733` |
| **0.8B `L0–10` Token-Distilled** | PyTorch CPU | `369 MB` | `6.2 s` | `100.3 ms` | — | `90.17%` | `0.9754` |
| **4B `L0–10` `W8A8`** | PyTorch FBGEMM | `1.52 GB` | `24.0 s` | `153.7 ms` | — | `92.08%` | `0.9911` |
| **4B `L0–10` `W8FP32`** | PyTorch OneDNN | `1.52 GB` | `22.3 s` | `517.0 ms` | — | `99.50%` | `0.9999` |
| **4B `L0–10` C99 `W8A32` (Champion)** | **Pure C99 (`42 KB`)** | `1.15 GiB` | **`0.62 ms`** | **`159.4 ms`** | **5.91/s** (`511K/d`) | **`99.50%`** | **`0.99995`** |

Because `mmap` shares the read-only weight pages across processes, throughput should scale linearly across CPU pods: projecting conservatively from the measured 4-core Haswell rate at `1.0×` per-core IPC gives **~2.04M prompts/day** on a 16-core Ryzen and **~8.17M–24.5M+ prompts/day** on 64–192 core EPYC nodes (linear projections, not measured on those chips, and before any DDR5/AVX-512 gains).

---

## 3. Serving & Evaluation Payoff

Routing prompts into the 81-cell prior table pays off immediately in two places:

- **47.6% KV-cache reservation reduction:** Replacing static `2048`-token reservations with cell-conditioned `p90` budgets cuts KV-cache reservation by **`47.6%`** while keeping **`85.7%–88.1%`** of full LIMA answers untruncated.
- **Zero-extra-pass specialist judge routing:** `Intern-Decision-4B` evaluates up to **16** binary `noul` checks in a single forward pass, and our base rubric uses **8** (`G1..G8`). Using `eval_rubric_id` from the 32-byte row to pack **4 domain-specialist checks (`S1..S4`)** into the unused slots (`8 + 4 = 12 ≤ 16` = **zero extra forward pass**) fixes cross-domain judge bias across `2,000` completions:
  - Rescues **`208` creative stories** from unfair structural-list (`G6`) penalties.
  - Catches **`195` broken constraints** (`G3`) on imaginative prompts.
  - Catches **`4` API/technical fabrications** (`G5`) that slipped past uniform hard gates.

---

### Next in the Series

So far we've only looked at Layer 10—the *input* side of the network. In **Part 4**, we move up to **Layers `23–28`** with the **Jacobian-Lens**, where we can literally watch the residual stream bind elided physical referents (`"four"` → `'eggs'`, rejecting local distractor `'muffins'`) before Layer 31 collapses to surface syntax—and discover a **13–1 Perplexity–Structure Divergence** in Jacobian-gated LoRA.
