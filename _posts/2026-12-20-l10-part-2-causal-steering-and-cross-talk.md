---
layout: post
title: "L10 Part 2: Causal Steering, Generative Cross-Talk, and Where Residual Vectors Fail"
subtitle: "Löwdin steering, an asymmetric 6x6 response Jacobian, phase-gated CoT caveats, and closing the z1 gap."
date: 2026-12-20 05:26:00 +0000
tags: [l10, interpretability, steering, lima, qwen]
---

*Part 2 of the 5-part Layer-10 series. [Part 1]({% post_url 2026-12-20-l10-part-1-what-layer-10-encodes %}) covered the `1,891` position-by-layer sweeps and deconfounding the `1/W` attention sink into 6 orthogonal axes. (See also our earlier [Dec 13 digest note]({% post_url 2026-12-13-layer10-attention-sink-mirage-and-manifold-steering %})).*

- **Code & raw logs:** [github.com/data2json/qwen-l10](https://github.com/data2json/qwen-l10/tree/blog-2026-12-20-part2) (`scripts/l10_steering_probe.py`, `scripts/datamix_steerer.py`, `scripts/j2_lima_pipeline.py`)
- **Steered datasets (`steered_2k_11d` & `j2_1k_telecot_s040`):** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)

---

## 1. 11-Layer Early-Exit Parity and the Löwdin Basis (`U_sem`)

In Part 1, we extracted six uncorrelated coordinates `z1..z6` (`Cov(z) = I_6`) from `Qwen/Qwen3.5-4B`'s Layer-10 residual stream (`d = 2560`). Because causal attention is unidirectional across depth, `layers[11..31]` cannot influence `layers[10]` on a fixed prefix—so truncating the 32-layer model to `layers[0..10]` (`11 / 32` layers, ~3x faster encoding) reproduces all six offline coordinates to `r = 0.99932–0.99998` (`logs/l10_steering_results.json`).

To test whether `Qwen3.5-4B` actually *uses* those directions during generation, we mapped the `N = 1,030` training scores `Z` (`1030 × 6`) back into `R^2560` via `M = (1 / N) Z^T H_10` and applied symmetric Löwdin orthonormalization so no single axis dominates by norm:

```python
# Lift 6D Varimax scores Z into an orthonormal 6 x 2560 steering basis U_sem
M = (Z_train.T @ H10_train) / len(Z_train)          # [6, 2560]
eigvals, eigvecs = np.linalg.eigh(M @ M.T)
inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
U_sem = inv_sqrt @ M                                 # U_sem @ U_sem.T == I_6
```

Each Löwdin row stays within `cos(m_k, u_k) = 0.9763–0.9922` of its raw correlation vector (`data/l10_steering_vectors.npz`).

---

## 2. What Layer 10 Steers—and Two Things It Doesn't

During user-prompt synthesis from neutral stubs, we added `Δh_10 = α · (0.08 · ||h_10||_2) · u_k` across `α ∈ {-2, -1, 0, +1, +2}` (`||h_10||_2 = 9.172`) and re-encoded the generated text with the 11-layer encoder:

| Steered Axis | Slope (`Δz_k/Δα`) | Linearity *r* | Selectivity | Actual Generated Prompt Shift (`α = -2` → `α = +2`, same neutral stub) |
|---|---:|---:|---:|---|
| **`z2` Code vs. Lore** | `+0.791` | `0.987` | **`8.75x`** | *"1998 Honda Civic engine knock..."* → *"Write a professional email..." / Python sort & equations* |
| **`z5` Curiosity vs. Drafting** | `+0.648` | `0.988` | **`4.75x`** | *"10-day Kyoto itinerary schedule..."* → *"Why does my cat keep knocking things off the table?"* |
| **`z4` Personal vs. Institutional** | `+0.473` | `0.981` | `2.46x` | *"Requesting a landlord late-fee waiver..."* → *"Brainstorm sustainable urban apartment garden ideas"* |
| **`z6` Formal Math vs. How-To** | `+0.309` | `0.961` | `2.99x` | *"Walk me through API timeout error handling..."* → *"Summarize quarterly earnings & operational risk"* |
| **`z3` Algorithmic vs. Interpers.** | `+0.303` | `0.980` | `1.10x` | *"Feeling overwhelmed with work next week..."* → *"Summarize sales report & top three regions"* |
| **`z1` Imaginative vs. Practical** | **`+0.103`** | **`0.675`** | **`0.84x`** | *"Weekly vegetarian meal plan..."* → *"Debug a Python script in an infinite loop"* *(fails fiction)* |

Two negative results stand out in `logs/l10_steering_results.json`:

1. **`z1` (`imaginative_vs_practical`) resists linear residual steering (`slope = +0.103`).** Pushing `+2σ` along `u_1` moves generation away from domestic meal-planning, but lands in Python debugging rather than persona or fiction writing. Fictional world-framing behaves like a discrete mode switch rather than a smooth additive offset at Layer 10.
2. **Layer 10 does not control assistant output verbosity.** Projecting `Ch 0` orthogonal to `U_sem` (`u_effort`) and sweeping `α ∈ [-2, +2]` during assistant answer generation moved output length by **under 3%** (`342.8` words at `-2` vs. `351.5` at `0` vs. `343.9` at `+2`, `r = 0.293`, base PPL `1.44–1.48`).

Chain-of-thought grammatical verbosity lives higher up, in four mid-upper MLP `down_proj` columns (`L17:3740, L17:8345, L19:1551, L21:6915`). Running an 8-regime `vLLM` sweep (`logs/telegraphic_cot_summary.json`) confirmed the effect—and exposed a critical stop-tag failure mode if over-driven:

| `L17/19/21` Quartet Regime (`Qwen3.5-4B`) | Closed `<think>` Rate | Closed CoT Toks | Total CoT Toks | CoT Articles/Copulas | Benchmark Acc | `G1/G4/G8` HardPass |
|---|---:|---:|---:|---:|---:|---:|
| Unsteered baseline (`s = 0.00`) | `41.7%` | `1,469.9` | `1,895.6` | `11.44%` | `83.3%` | `79.2%` |
| **Phase-gated `s = 0.40` (`0.00` on `<answer>`)** | `33.3%` | **`1,094.1` (`-25.6%`)** | `1,831.3` | **`8.01%` (`-30.0%`)** | **`87.5%`** | **`83.3%`** |
| Phase-gated `s = 0.65` (`0.00` on `<answer>`) | `12.5%` | `768.3` | `2,020.9` | `6.25%` | `70.8%` | `70.8%` |
| Phase-gated `s = 1.00` (`0.00` on `<answer>`) | **`4.2%`** | `10.0` | **`2,108.3` (`+11.2%`)** | `18.40%` | `70.8%` | `54.2%` |
| **Always-on `s = 1.00` (`<think>` + `<answer>`)** | `8.3%` | `67.0` | `2,021.8` | `17.07%` | **`4.2%`** | **`0.0%`** |

Suppressing articles and copulas at `s >= 0.65` also suppresses natural `</think>` emission (`41.7% -> 4.2%`), causing unclosed traces to run to the token cap (`+11.2%` more tokens overall), while leaving `s = 1.00` active into `<answer>` destroys output quality (`0.0%` HardPass). Safe deployment requires `s = 0.40` plus explicit phase-split decoding (`</think>` close → `s = 0.00` `<answer>`).

---

## 3. Autoregressive Cross-Talk and Closed-Loop `2k` Synthesis

Even though `U_sem U_sem^T = I_6` in `R^2560`, the measured `6 × 6` response Jacobian `J_ij = ∂z_j / ∂α_i` during autoregressive decoding is **not** diagonal: steering `u3_algo` pulls `z4_pers` by **`-0.4413`**, and steering `u5_curiosity` drags `z2_code` up by **`+0.4652`**. Once early tokens commit to an algorithmic topic, autoregressive conditioning pulls subsequent tokens away from personal framing regardless of vector orthogonality.

In `scripts/datamix_steerer.py`, we preconditioned the steering command with a damped inverse Jacobian and integral drift term, re-encoded candidates through the 11-layer encoder, and ran Hungarian bipartite matching (`scipy.optimize.linear_sum_assignment`) against LIMA's 11D profile (`z1..z6`, `Ch 0`, `Ch 261`, `log_in_words`, `log_out_words`, `decomp_breadth`):

```python
# Damped inverse-Jacobian preconditioning + integral drift cancellation
J_pinv = np.linalg.solve(J_resp.T @ J_resp + lam * np.eye(6), J_resp.T)
alpha_cmd = np.clip(J_pinv @ (z_target - drift_integral), -alpha_max, alpha_max)
```

Across `N = 2,000` synthesized pairs (`steered_2k_11d`, `logs/lima_2k_fidelity_report.json`), that closed-loop loop hit **`mean_normalized_w1 = 0.1809 σ`** (`z3 = 0.063 σ`, `z6 = 0.064 σ`, `log_out_words = 0.064 σ`), **`11 × 11` correlation MAE = `0.0918`**, and **`88.60%`** `Intern-Decision-4B` `G1/G4/G8` HardPass after `373` best-of-`K` upgrades. Its weakest coordinate remained `z1` (`W1 = 0.3566 σ`, mean shifting `+0.342 σ` toward practical prompts)—matching `z1`'s `+0.103` steering slope above.

---

## 4. Closing `z1` and `</think>` with Discrete MILP Conditioning (`j2`)

To close what pure Layer-10 residual steering missed, `scripts/j2_lima_pipeline.py` replaces `z1` vector nudging with **discrete Jinja2 conditioning** balanced by a mixed-integer linear program (MILP) over 10 empirical LIMA taxonomy axes, paired with CUDAGraph-compiled `vLLM` phase-split `s = 0.40 -> 0.00` decoding (`j2_1k_telecot_s040`, `logs/lima_j2_1k_telecot_s040_report.json`):

- **Exact quota match:** `0.0%` maximum deviation against integer LIMA target quotas across all `1,000` generated rows (`113.1` accepted rows/min, `530.6 s` total wall time).
- **Phase-split reality check:** Under tight `<think>` budgets (`mean_think_tokens = 684.0`, `mean_answer_tokens = 368.9`), natural `</think>` emission at `s = 0.40` occurred on only `0.3%` of rollouts—confirming that **deterministic budget-closing before resetting `mlp._tele_active = 0.0`** is essential in production—while achieving **`100.0%` `G1/G4/G8` HardPass** on the final answers.

---

## Next in the Series

Layer 10 cleanly separates prompts on GPU, and `layers[0..10]` cuts forward cost by ~3x. In **[Part 3]({% post_url 2026-12-20-l10-part-3-four-microsecond-router %})**, we ask how close we can get to those exact Layer-10 coordinates **before tokenization even runs**—using a `104,585`-prompt GPU teacher corpus and 11 `autoresearch` cycles to fit a `4.13 µs`, `1.78 MB` pure-C99 router (`389,438 prompts/s` on 4 Haswell cores).
