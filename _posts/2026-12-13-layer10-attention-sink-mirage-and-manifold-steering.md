---
layout: post
title: "The 1/W Attention-Sink Mirage & Layer-10's Continuous Manifold"
date: 2026-12-13 00:02:00 +0000
tags: [interpretability, steering, lima, qwen, series]
---

*Part 2 of a 7-part series of field notes on small-model post-training, residual-stream geometry, and bare-metal inference. [Read Part 1 here.]({{ "/2026/12/reverse-engineering-lima-combinatorial-structure/" | relative_url }}) For the full Layer-10 code, logs, and unpublished experiments behind this summary, see [L10 Part 1]({% post_url 2026-12-20-l10-part-1-what-layer-10-encodes %}).*

---

In Part 1, we showed that LIMA's 5,832-cell structural space factorizes into 4 compatibility laws × 3 independent axes—and that the apparent `task_intent × resp_len` coupling was just a scraping filter artifact (`StackExchange ≤ 4,096` chars vs. uncapped `wikiHow`).

Next, we wanted to see how a model actually represents those same 1,030 LIMA prompts internally. We ran them through `Qwen/Qwen3.5-4B` (32 layers, `d = 2560`) and extracted mean-pooled activations at **`layers[10]`**—the exact boundary between the early hybrid Gated-DeltaNet syntax/structure block (`layers[0..10]`) and the full-attention semantic/reasoning block starting at `layers[11]`.

At first, we thought we had found something huge: a single Layer-10 channel (`Ch 261`) that isolated `wikiHow` with **93.5% Voronoi self-purity**. We even wrote up an entire theory about how `wikiHow` was a categorical "planning reasoning mode" sitting apart from a continuous content space.

Then we checked prompt length. The whole theory evaporated in one regression.

---

## The `1/W` Attention-Sink Mirage (`Ch 261`, `R² = 0.923`)

When we regressed all 15 of our Layer-10 features on the surface prompt-length basis `[1, W, log(1+W), 1/W]` across LIMA train (`N = 1,030`), `Ch 261` lit up like a Christmas tree:

| Feature | `r(W)` | `r(log W)` | `r(1/W)` | `r("How to")` | `R²_length` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `format_procedural_instructional` (`Ch 261`) | `-0.581` | `-0.872` | **`+0.959`** | `+0.717` | **`0.923`** | **Drop** (92.3% length sink) |
| `meta_prompt_length` (`Ch 0`) | `+0.273` | `+0.361` | `-0.385` | `-0.072` | `0.153` | **Drop** (track `W` directly) |
| `meta_query_complexity` (PCA) | `+0.337` | `+0.483` | `-0.533` | `-0.560` | `0.286` | Length-residualize & keep |
| `domain_programming_technical` (`Ch 2`) | `+0.316` | `+0.486` | `-0.479` | `-0.343` | `0.275` | Length-residualize & keep |
| `axis_abstract_vs_practical` (PCA) | `+0.242` | `+0.421` | `-0.509` | `-0.398` | `0.263` | Length-residualize & keep |

Why does `Ch 261` correlate at **`r = +0.959`** with inverse word count `1/W`?

Because **mean-pooled activations concentrate early-token attention-sink mass in short prompts**. `wikiHow` prompts are almost all short imperative titles (`8–19` tokens, e.g., *"How to cook an omelette?"*). When you average residual vectors across `T` tokens, a constant-magnitude attention sink at position 0 contributes `O(1/T)` to the mean. `Ch 261` wasn't detecting "planning"—it was measuring `1/T`.

Once we regressed out `[1, W, log(1+W), 1/W]` from the 13 semantic channels and dropped `Ch 0` and `Ch 261`, the "wikiHow island" vanished:

| Representation | `wikiHow` Voronoi Purity | `wikiHow` Inter/Intra Ratios | Most Cohesive Source |
|---|---:|---|---|
| Raw 15D (with `Ch 261`) | **93.5%** | `0.79 – 1.34×` | `wikiHow` (`93.5%`) |
| Clean 13D (length-deconfounded) | **61.0%** | `0.38 – 0.77×` | `writingprompts` (`78.7%`) |
| **Canonical 6D Orthogonal** | **52.0%** | `0.40 – 0.90×` | `writingprompts` (`77.3%`) |
| **Compact 4D Orthogonal** | **43.5%** | `0.29 – 1.06×` | `writingprompts` (`68.0%`) |

All inter/intra-source centroid distance ratios drop below `1.0`. LIMA isn't six islands—it is a **single continuous manifold**.

---

## The Canonical 6D Orthogonal Subspace (and 11-Layer Early Exit)

Running whitened PCA (`K = 6`, all Kaiser eigenvalues `> 1.0`: `1.96, 1.82, 1.65, 1.47, 1.10, 1.05`, capturing **69.48%** of clean 13D variance) followed by orthogonal Varimax rotation yields an orthonormal 6D coordinate system (`Cov(z)_train = I_6`; held-out `N = 300` `max |r| = 0.1445`; `11/12` underlying dimensions generalize OOD to UltraFeedback with `KS < 0.30`).

Better yet: truncating `Qwen3.5-4B` to just **`layers[0..10]`** (`11 / 32` layers, ~3× faster forward pass) reproduces all 6 coordinates to near-exact parity (`r = 0.99932 – 0.99998`):

| Axis | Semantic Poles (`−` ↔ `+`) | 11-Layer Parity *r* | Löwdin Alignment |
|---|---|---:|---:|
| **`z1`** | `imaginative_vs_practical` | `0.99932` | `0.9843` |
| **`z2`** | `code_solving_vs_humanities_lore` | `0.99996` | `0.9822` |
| **`z3`** | `algorithmic_vs_interpersonal` | `0.99981` | `0.9763` |
| **`z4`** | `everyday_personal_vs_institutional_rules` | `0.99980` | `0.9922` |
| **`z5`** | `phenomena_curiosity_vs_document_drafting` | `0.99994` | `0.9878` |
| **`z6`** | `formal_math_verification_vs_informal_howto` | `0.99998` | `0.9883` |

---

## Causal Steering: What Layer 10 Controls (and What It Doesn't)

We lifted `z1..z6` into an orthonormal `6 × 2560` steering basis `U_sem` (`U_sem U_sem^T = I_6`) via symmetric Löwdin orthonormalization, then injected `Δh_10 = α · (0.08 · ||h_10||) · u_k` across `α ∈ {-2, -1, 0, +1, +2}` during prompt synthesis and re-encoded the generated prompts through the 11-layer encoder.

**1. Prompt semantics: strong linear causal control on 5 of 6 axes (`r = 0.961–0.988`).**

| Steered Axis | On-Axis Slope (`Δz/Δα`) | Linearity *r* | Dynamic Span | Selectivity Ratio | Base PPL (`-2/0/+2`) |
|---|---:|---:|---:|---:|---|
| **`z2` Code vs. Humanities** | **`+0.7914`** | **`0.9873`** | `2.939 σ` | **`8.75×`** | `3.22 / 2.00 / 2.71` |
| **`z5` Curiosity vs. Drafting** | **`+0.6482`** | **`0.9884`** | `2.417 σ` | **`4.75×`** | `2.45 / 2.00 / 3.89` |
| **`z4` Personal vs. Institutional** | **`+0.4725`** | **`0.9809`** | `1.980 σ` | **`2.46×`** | `2.21 / 2.00 / 2.21` |
| **`z6` Formal Math vs. How-To** | **`+0.3086`** | **`0.9613`** | `1.192 σ` | **`2.99×`** | `2.30 / 2.00 / 2.09` |
| **`z3` Algorithmic vs. Interpers.** | **`+0.3031`** | **`0.9801`** | `1.203 σ` | `1.10×` | `2.41 / 2.00 / 2.01` |
| **`z1` Imaginative vs. Practical** | `+0.1026` | `0.6745` | `0.476 σ` | `0.84×` | `2.16 / 2.00 / 2.36` |

*(Notice `z1`: imaginative/roleplay framing resists linear residual steering and needs discrete prompt conditioning.)*

**2. Output verbosity: Layer 10 does *not* control it.**

Steering orthogonalized `Ch 0` (`u_effort`) across `α ∈ [-2, +2]` during assistant generation shifted mean output length by **less than 3%** (`342.8` → `343.9` words, `r = 0.29`). Layer 10 is purely an **input-encoding manifold**.

Output `<think>` verbosity lives higher up—specifically in four mid-upper MLP `down_proj` columns (`L17:3740, L17:8345, L19:1551, L21:6915`). Scaling those four columns at `s = 0.40` during `<think>` and resetting `s = 0.00` at `</think>` cuts `<think>` articles/copulas by **`-30.0%`** and shrinks closed `<think>` traces by **`-25.6%`** (`1,469.9 → 1,094.1` tokens) while keeping `<answer>` fluency intact. *(Critical caveat: leaving `s = 1.00` active past `</think>` crashes benchmark accuracy from `83.3% → 4.2%`, and suppressing copulas also suppresses natural `</think>` emission—so it must be phase-gated off before `<answer>`.)*

---

## Generative Cross-Talk & Inverse-Jacobian Synthesis

Here is the sharpest mechanistic surprise of the steering experiment: **exact geometric orthogonality in activation space (`U_sem U_sem^T = I_6`) does not imply causal orthogonality under autoregressive decoding.**

Measuring the empirical `6 × 6` response Jacobian `J_response = ∂z_observed / ∂α_steered` reveals strong asymmetric coupling:

```text
          z1_imag   z2_code   z3_algo   z4_pers   z5_curi   z6_math
u1_imag [ +0.1026,  -0.1994,  -0.1168,  -0.0194,  +0.1160,  -0.1596 ]
u2_code [ +0.2128,  +0.7914,  +0.0138,  -0.0087,  +0.0525,  +0.1642 ]
u3_algo [ +0.2313,  +0.2095,  +0.3031,  -0.4413,  +0.1941,  +0.3013 ]
u4_pers [ -0.2750,  -0.4294,  +0.1014,  +0.4725,  -0.1235,  +0.0307 ]
u5_curi [ +0.0139,  +0.4652,  +0.0337,  +0.1456,  +0.6482,  +0.0234 ]
u6_math [ +0.0779,  +0.1980,  +0.1780,  +0.0476,  -0.0150,  +0.3086 ]
```

Pushing `u3_algo` pulls `z4_pers` down by **`-0.4413`**. Pushing `u5_curiosity` drags `z2_code` up by **`+0.4652`**.

The fix is straight out of control theory: apply **damped inverse-Jacobian preconditioning** `(J^T J + λI)^(-1) J^T` plus online integral drift cancellation, re-encode with the 11-layer encoder, and run Hungarian minimum-cost bipartite matching against LIMA's 11D target manifold.

Across `N = 2,000` synthesized examples (`2× LIMA`), that closed-loop pipeline reproduces LIMA's 11D joint distribution to:
- **Mean normalized Wasserstein-1 distance:** **`0.1809 σ`** (`z3 = 0.063 σ`, `z6 = 0.064 σ`, `log_out_words = 0.064 σ`)
- **`11 × 11` correlation matrix MAE:** **`0.0918`**
- **`Intern-Decision-4B` `G1/G4/G8` HardPass rate:** **`88.60%`** (`G4` consistency `99.65%`, `G5` epistemic calibration `99.00%`)

---

### Next in the Series

Once you realize that `layers[0..10]` of `Qwen3.5-4B` already separates any prompt along 4–6 orthogonal intent axes inside just **17 hidden channels**, an obvious systems question hits you: *why run a full GPU model to route prompts at all?*

In **Part 3**, we collapse that entire Layer-10 pipeline algebraically into a **384-byte (`19.7 ns`)** router—and slice `L0–L10` out of `Qwen3.5-4B` into a **42 KB pure C99 `W8A32` `mmap` engine** that hits **99.5% accuracy** and **510K prompts/day** on a 2014 4-core i7 with **0 bytes of GPU VRAM**.
