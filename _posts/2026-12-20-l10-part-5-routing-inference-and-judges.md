---
layout: post
title: "L10 Part 5: 20-Nanosecond Priors, Model-Agnostic Routing, and Zero-Extra-Pass Judges"
subtitle: "Collapsing Layer 10 into 384 bytes, cutting KV reservations by 47.6%, and packing 4 specialist checks into free judge slots."
date: 2026-12-20 05:29:00 +0000
tags: [l10, routing, evaluation, vllm, grpo, qwen, systems]
---

*Part 5 (finale) of the 5-part Layer-10 series. [Part 4]({% post_url 2026-12-20-l10-part-4-distilling-and-slicing-l10-on-cpu %}) covered `0.8B` linear manifold alignment and the `42 KB` C99 `W8A32` `4B` router. (See also our Dec 13 notes on [C99 routing]({% post_url 2026-12-13-pure-c99-zero-vram-prompt-router %}) and [trunk-frozen rank-1 GRPO]({% post_url 2026-12-13-trunk-frozen-rank1-calculator-grpo %})).*

- **Router SDK, 12-question judge router & specialist rubrics:** [github.com/data2json/qwen-l10](https://github.com/data2json/qwen-l10/tree/blog-2026-12-20-part5) (`routers/zero_vram_router.py`, `routers/intern_decision_prompt_router.py`, `routers/cell_routed_rubric.py`, `data/zero_vram_81_table.json`)
- **81-cell medoid cards & weights:** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)

---

## 1. The Lossless `384-Byte` (`19.7 ns`) Collapse and `2,592-Byte` Lookup Table

In Part 1, our Compact 4D pipeline ran four sequential stages: channel standardization, 6-channel creative PCA, `[1, W, log(1+W), 1/W]` OLS length residualization, and whitened `K = 4` Varimax rotation. Because every one of those stages is **affine**, `scripts/build_zero_vram_router.py` multiplies their matrices offline into a single **`4 × 21` float32 operator** (`336 B` weights + `16 B` bias + `32 B` `P25/P75` thresholds = **`384 bytes`**) over `17` sparse Layer-10 channels plus `[rp_count, W, log1p(W), 1/W]`:

```c
// Exact 4x21 projection (1.07e-14 f64 / 2.51e-6 f32 max error; 100.0% exact cell match)
for (int k = 0; k < 4; ++k) {
    float acc = ctx->b4[k];
    for (int j = 0; j < 21; ++j) acc += ctx->A_4x21[k * 21 + j] * x21[j];
    z[k] = acc;
}
const int cell = 27 * ((z[0] > p25[0]) + (z[0] >= p75[0]))
               +  9 * ((z[1] > p25[1]) + (z[1] >= p75[1]))
               +  3 * ((z[2] > p25[2]) + (z[2] >= p75[2]))
               +      ((z[3] > p25[3]) + (z[3] >= p75[3]));
const RoutingPrior81 prior = ctx->table[cell];   // 81 x 32 B = 2,592 B (L1-resident)
```

Measured in `logs/zero_vram_benchmark_summary.json`, `tr81_route_exact_21` executes in **`19.67 ns` p50** in C (`50.7M prompts/s`) and **`43.3 ns/prompt`** in vectorized NumPy at `batch = 1024`.

To prevent noisy empirical estimates in sparser `3^4` cells, each 32-byte `RoutingPrior81` row (`data/zero_vram_81_table.json`) is fitted across `2,802` verified prompt-completion pairs (`1,030` `LIMA-train` + `1,772` `G1/G4/G8` HardPass) using **Empirical-Bayes shrinkage** toward its 1-Hamming-step lattice neighbors.

---

## 2. Serving Payoffs (`-47.6%` KV Reservation) and Stock `vLLM` Constraints

Because prompt length was deliberately regressed *out* of the 4D semantic coordinates in Part 1, `RoutingPrior81` re-introduces length explicitly only where length belongs—inside the per-cell output-token budget law:

```text
max_new_tokens = clamp(1.42 * expm1(budget_log_base + budget_log_slope * log1p(W)) + 48, 128, 2048)
```

Audited on locked-out `LIMA-test` (`N = 300`, `logs/zero_vram_benchmark_summary.json`):
- **KV-cache reservation drops by `47.62%`** (`mean_routed_max_new_tokens = 1,072.7` vs. static `2,048`), while keeping **`85.73%`** of full LIMA reference completions completely untruncated (`88.06%` under the pre-prefill router's `1,219.4`-token mean budget).
- **Phase-gated CoT & sampling:** `27.33%` of `LIMA-test` prompts (`15` code and formal analytical cells) route automatically to `cot_verbosity_scale = 0.40` (`T = 0.18–0.35`), while `t1 = High` constrained narrative/roleplay cells route to `T = 0.72–0.88` with `cot_verbosity_scale = 1.00`.
- **Discrete multi-LoRA dispatch (`lora_route_id ∈ 0..5`):** Stock `vLLM` binds a single discrete `LoRARequest` ID per sequence rather than blending multiple LoRA adapters linearly per token, so the 81 cells partition cleanly into 6 late-layer (`L11..31`) specialist routes (`19` code/systems, `19` creative/narrative, `12` math/analytical, `12` general/interpersonal, `11` professional drafting, `8` procedural how-to) sharing one frozen `L0–10` trunk.

---

## 3. Dropping Qwen Weights Entirely: A 12-Question `Intern-Decision-4B` Router

What if you are serving a non-Qwen model family and already run `Intern-Decision-4B` as an evaluation or safety judge?

`routers/intern_decision_prompt_router.py` translates the `17` `Qwen3.5-4B` Layer-10 channels into **12 human-interpretable single-pass questions** (`Q1` software/systems, `Q2` quantitative rigor, `Q3` formal vs. intimate register, `Q4` health/physical care, ..., `Q12` multi-constraint complexity—using `12` of `Intern-Decision-4B`'s `16` single-pass slots) plus the same `4` Python surface scalars. Fitting OOF linear projections onto `(P(low), P(high))` (`choice_28`, `4 × 28` / `6 × 28`) vs. binary `P(yes)` (`noul_16`, `4 × 16` / `6 × 16`) and evaluating on locked-out `LIMA-test` (`N = 300`, `data/intern_decision_router_weights.json`):

| Single-Pass Judge Schema (`0` Qwen Weights Loaded) | 4D Mean *r* | 6D Mean *r* | Exact Trit Acc | Within-1-Trit | `Low ↔ High` Flips |
|---|---:|---:|---:|---:|---:|
| **12 × 3-way `choice` (`low/mid/high`, `4 × 28`)** | **`0.8838`** *(`0.867–0.895`)* | **`0.8704`** | **`78.17%`** | **`100.00%`** | **`0.00%` (`0 / 1200`)** |
| 12 × binary `noul` (`no/yes`, `4 × 16`) | `0.7821` *(`0.673–0.822`)* | `0.7705` | `70.75%` | `99.42%` | `0.58%` (`7 / 1200`) |

With **zero Qwen activations**, 12 calibrated 3-way judge probabilities reconstruct `Qwen3.5-4B`'s continuous Layer-10 manifold at `r = 0.884` with **`0` opposite-pole flips across 1,200 test decisions**.

---

## 4. Zero-Extra-Pass Judge Specialization (`8 + 4 = 12 <= 16` Slots) & Closing the Loop

When scoring completions, our general `Intern-Decision-4B` rubric (`routers/general_answer_rubric.py`) uses **8** binary `noul` slots (`G1..G8`), leaving **8 of 16 single-pass slots idle**.

`routers/cell_routed_rubric.py` uses `eval_rubric_id` (`byte 31` of `RoutingPrior81`) to re-weight `G1..G8` and pack **4 domain-specialist checks (`S1..S4`)** into those free slots (`8 + 4 = 12 <= 16`, **zero extra judge forward pass, `25.9 µs` routing + rubric assembly overhead**):

| `eval_rubric_id` | Suite (`2k` Routed Count) | Promoted Hard Gates | `G1..G8` Weight Shift | Packed Free-Slot Checks (`S1..S4`) |
|---:|---|---:|---|---|
| `0` | `code_systems` (`487`) | `G1, G4, G5, G8, S1` | `G4/G5 ×1.35`, `G6 ×1.25` | `S1` syntax/API validity, `S2` edge cases, `S3` complexity, `S4` code-prose match |
| `1` | `math_analytical` (`319`) | `G1, G4, G5, G8, S1` | `G4 ×1.50`, `G5 ×1.35` | `S1` deductive step validity, `S2` domain/quantifiers, `S3` explicit answer, `S4` notation |
| `2` | `procedural_howto` (`43`) | `G1, G4, G7, G8, S1` | `G7 ×1.40`, `G6 ×1.30` | `S1` prep-first chronological order, `S2` concrete actionability, `S3` safety, `S4` scannability |
| `3` | `creative_narrative` (`572`) | `G1, G3, G4, G8, S2` | `G3 ×1.60`, **`G5 ×0.35`, `G6 ×0.40`** | `S1` voice/imagery, `S2` no chatbot meta-preaching, `S3` premise payoff, `S4` cadence |
| `4` | `document_drafting` (`305`) | `G1, G3, G4, G8, S1` | `G3 ×1.40`, `G2 ×1.25` | `S1` ready-to-send artifact, `S2` audience register, `S3` placeholder hygiene, `S4` upfront ask |
| `5` | `interpersonal_advice` (`274`) | `G1, G4, G5, G8, S2` | `G7 ×1.30`, `G5 ×1.25` | `S1` situational nuance, `S2` non-preachy agency, `S3` concrete phrasing, `S4` proportional stakes |

Audited retrospectively across all `2,000` completions in `steered_2k_11d` (`logs/zero_vram_benchmark_summary.json`):
- **Rescues `208` creative stories** that failed or lost score under uniform `G6` (`structural_organization`, which penalizes prose stories for lacking Markdown headings and bullet lists).
- **Catches `195` broken format/persona constraints** on imaginative prompts by promoting `G3` (`constraint_compliance`) from a soft weight to a hard gate.
- **Catches `4` code/math API fabrications** that slipped past uniform `G1/G4/G8` gates by promoting `G5` (`epistemic_calibration`) to a hard gate.

That closes the architectural loop across all five posts:

1. **Representations ([Part 1]({% post_url 2026-12-20-l10-part-1-what-layer-10-encodes %})):** Once you strip out the `O(1/T)` position-0 attention sink (`Ch 261`), `layers[10]` organizes prompts into a single continuous orthogonal manifold.
2. **Causality ([Part 2]({% post_url 2026-12-20-l10-part-2-causal-steering-and-cross-talk %})):** `layers[0..10]` causally governs prompt-side task framing (with non-diagonal autoregressive cross-talk solvable via inverse-Jacobian control + `j2` discrete conditioning), while reasoning verbosity lives in mid-upper layers (`L17/19/21`).
3. **Zero-VRAM Routing ([Part 3]({% post_url 2026-12-20-l10-part-3-four-microsecond-router %}) & [Part 4]({% post_url 2026-12-20-l10-part-4-distilling-and-slicing-l10-on-cpu %})):** Because `0.8B` and `4B` share that early manifold linearly (`r ≈ 0.98`) and `99.34%` of `L10.down_proj` cleaves away cleanly, you can read out the 81-cell coordinate on CPU anywhere from `4.1 µs` (`1.78 MB` C99) to `45 ms` (`0.8B`) to `159 ms` (`4B` C99 `W8A32`).
4. **Post-Training & Serving (Part 5 & [Trunk-Frozen GRPO]({% post_url 2026-12-13-trunk-frozen-rank1-calculator-grpo %})):** Treating `embed_tokens + layers[0..10]` as a frozen, shared input trunk lets `2,592` bytes of L1-cache priors route KV budgets, decoding regimes, `L11+` rank-1 LoRAs (`0.043%` trainable params, `+25 pp` on GSM8K), and zero-extra-pass specialist judges.
