---
layout: post
title: "RLVR-WTF: Matching Full-Dataset GRPO on GSM8K with 5 Prompts"
date: 2026-12-13 00:07:00 +0000
tags: [rlvr, grpo, gsm8k, qwen, post-training, series]
---

*Part 7 (finale) of a 7-part series of field notes on small-model post-training, residual-stream geometry, and bare-metal inference. [Read Part 6 here.]({{ "/2026/12/trunk-frozen-rank1-calculator-grpo/" | relative_url }})*

---

In Part 4, we looked inside `Qwen3.5`'s `L23–L28` residual stream on a single physics sentence:

> *"The pressure P exerted by wind on a sail varies jointly as the area A of the sail and the cube of the wind's velocity V. When the velocity is 8 miles per hour, the pressure on a sail of 2 square feet is 4 pounds. Find the wind velocity when the pressure on 4 square feet of sail is 32 pounds."*

That exact prompt brings this whole series full circle.

Training `Qwen/Qwen3.5-0.8B` (`LoRA r=8, alpha=16`, `enable_thinking=False`) on **5 prompts total**—that single symbolic wind-pressure prompt followed by 4 sequential multi-path GSM8K prompts (~33 minutes total compute)—**matched full ~3,200-prompt GSM8K GRPO** (within ~1 SE at `n=500`) across Greedy, Sampled, and Pass@4 (`n=500, k=4`):

- **Greedy:** `49.20% → 55.80%` (**+6.6 pts** over base; `55.20%` for full GRPO)
- **Sampled:** `46.10% → 52.00%` (**+5.9 pts** over base; `51.85%` for full GRPO)
- **Pass@4:** `68.60% → 75.80%` (**+7.2 pts** over base; `74.40%` for full GRPO)
- **Cutoff rate:** `26.5% → 10.0%` (down from `17.1%` for full GRPO; only the over-compressed runs went lower; mean length `312 → 221` tokens)
- **Where full GRPO stays slightly ahead:** `Maj@4` (`62.60%` vs `62.40%`) and `Valid%` (`49.7%` vs `46.2%`).

---

## 1. Stage 1: 1-Shot Symbolic RLVR (Just the Wind Prompt)

Why does that one prompt carry so much leverage? It sits right in the **Goldilocks band** (~25% base sampled solve rate, `pass@8 = 100%`) and demands **symbolic equivalence and algebraic planning**:

```text
P = k · A · V³  →  k = 1/256  →  V³ = 2048  →  V = 8 · ∛4 ≈ 12.6992
```

Training on **that single prompt alone** transferred across all 27 unique problems in our `RLVR.md` transfer suite (`k=8`):

| Bucket | n | Base Greedy | **Ckpt-100 Greedy** | Base Sampled | **Ckpt-100 Sampled** | Base `pass@8` | **Ckpt-100 `pass@8`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` (wind prompt) | 1 | `100.0%` | **`100.0%`** | `25.0%` | **`100.0%`** (+75.0) | `100.0%` | **`100.0%`** |
| `isomorphic_cube` | 9 | `0.0%` | **`77.8%`** (+77.8) | `30.6%` | **`80.6%`** (+50.0) | `100.0%` | **`100.0%`** |
| `harder_transfer` *(square/linear/inverse/diff nums)* | 17 | `70.6%` | **`70.6%`** | `61.8%` | **`72.8%`** (+11.0) | `88.2%` | **`100.0%`** (+11.8) |

Even more striking: on **GSM8K (completely OOD)**, that single wind prompt lifted `sampled_acc` by **+4.8 pts** (`46.1% → 50.9%`), `pass@4` by **+3.2 pts** (`68.6% → 71.8%`), and cut length-truncation (`Cut%`) more than in half (`26.5% → 11.2%`).

---

## 2. Mining Multi-Path Goldilocks Candidates

To pick the next 4 prompts systematically, we built a vLLM candidate scanner scoring any dataset by:

```text
rl_score = p(1 - p) · log(1 + n_valid_plans) · (1 + 0.5 · cutoff_rate) · min(mean_len / 300, 1.5)
```

- **`p(1 - p)`** peaks in the Goldilocks band (`p ≈ 0.25–0.625`) and zeroes out `all-0` and `all-1`.
- **`n_valid_plans`** counts distinct valid reasoning plans among correct rollouts (at `k=16`, this surfaces 5–9 valid-plan hubs across `MATH`, `TheoremQA`, `ARC-Challenge`, and `GSM8K`).
- **`cutoff_rate` & `mean_len`** prioritize multi-step problems where execution discipline has real leverage.

---

## 3. Full 9-Way GSM8K Comparison (`n = 500, k = 4`)

| Model | Prompts | Greedy | Sampled | Pass@4 | Maj@4 | Mean Len | Cut% | Valid% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen3.5-0.8B`) | 0 | `49.20%` | `46.10%` | `68.60%` | `58.80%` | `312.1` | `26.5%` | `44.5%` |
| `1-shot wind (t=0.7)` | 1 | `51.20%` | `50.90%` | `71.80%` | `62.00%` | `252.8` | `11.2%` | `47.5%` |
| `1-shot wind L7–14 (t=0.7)` | 1 | `48.60%` | `48.95%` | `70.60%` | `58.80%` | `279.0` | `16.2%` | `46.7%` |
| `1-shot wind (t=1.0)` | 1 | `47.60%` | `46.60%` | `71.00%` | `55.80%` | `207.8` | `7.1%` | `43.2%` |
| `8-shot cycling` | 1 + 8 | `53.00%` | `49.75%` | `71.00%` | `62.40%` | `285.4` | `22.9%` | `46.8%` |
| `seq 1-shot (t=0.7)` | 1 + 4 | `54.20%` | `50.45%` | `73.80%` | `61.40%` | `230.9` | `13.5%` | `45.4%` |
| **`seq 1-shot (t=1.0)`** | **1 + 4** | **`55.80%`** | **`52.00%`** | **`75.80%`** | `62.40%` | **`221.0`** | **`10.0%`** | `46.2%` |
| `multidomain r1 (120)` | +4 cross-dom | `48.00%` | `44.70%` | `72.60%` | `56.00%` | `137.9` | `5.2%` | `27.4%` |
| `compress10 (13 pr)` | +13 open-dom | `50.40%` | `50.45%` | `72.60%` | `61.40%` | `251.8` | `12.0%` | `46.7%` |
| `full-gsm8k (100st)` | ~3,200 | `55.20%` | `51.85%` | `74.40%` | `62.60%` | `277.3` | `17.1%` | `49.7%` |

*(Note on selection: the winning `seq 1-shot (t=1.0)` configuration was chosen from among these 9 variants evaluated on the same `n = 500` GSM8K slice without a separate validation split, and its `+0.15` to `+1.4` pt edges over full GRPO sit within ~1 SE at `n = 500`.)*

### What Worked, What Broke, and Why

1. **The "shape of problem planning" is what transfers.** The base 0.8B model already has latent math knowledge (`base pass@4 = 68.6%` on GSM8K; `pass@8 = 100%` on wind). RLVR isn't teaching it arithmetic—it's suppressing rambling/cutoffs and reinforcing clean, multi-step planning structure.
2. **Sequential 1-shot beats cycling.** Cycling 1 prompt per optimizer step (`8-shot cycling`) caused gradient ping-ponging (`Cut%` jumped back to `22.9%`). Staying on 1 prompt until saturation or a 30-step cap (`seq 1-shot`) let each planning shape converge cleanly before advancing (`54.2%` at `t=0.7`, `55.8%` at `t=1.0`).
3. **High exploration (`temp=1.0, top_p=0.95, top_k=40`) + step cap is the sweet spot.** It keeps entropy alive so the model reinforces the *generalizable planning shape* rather than overfitting to one verbatim phrasing—bringing `seq 1-shot (t=1.0)` level with full 3,200-prompt GRPO. Without a step cap (`1-shot wind (t=1.0)` for 100 steps on 1 prompt), it over-compressed (`Len = 207.8`, `Greedy = 47.6%`).
4. **The over-compression cliff (`Len < ~210` tokens).** Pushing mean length below `~210` tokens (`multidomain r1` at `137.9` tokens) causes step-skipping (`Valid%` crashed to `27.4%`). Promoting to the next prompt at **10% length compression** (`compress10`) completely fixed over-compression (`Len = 251.8`, `Cut% = 12.0%`, `Valid% = 46.7%`).

---

## 4. Layer Ablations: Where Does Planning Transfer Live?

Testing Stage 1 (`1-shot wind`, `t=0.7`) with subsets of layers trainable (all Gated-DeltaNet decay gates `in_proj_a/b`, embeddings, and `lm_head` always frozen):

| Layers | Trainable Params | Wind Peak Eval | GSM8K Greedy | GSM8K Sampled | GSM8K Pass@4 | GSM8K Maj@4 | Mean Len | Cut% | Valid% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 0 | — | `49.20%` | `46.10%` | `68.60%` | `58.80%` | `312.1` | `26.5%` | `44.5%` |
| `L7–14` *(Middle only)* | `1.70M` | `96.9%` | `48.60%` | `48.95%` | `70.60%` | `58.80%` | `279.0` | `16.2%` | `46.7%` |
| `L15–20` *(Semantic Bubble)* | `1.28M` | `68.8%` | `50.00%` | `48.55%` | `68.40%` | `58.80%` | `309.7` | `24.9%` | `47.0%` |
| **`L7–20` *(Middle + Bubble)*** | **`2.98M`** | `90.6%` | **`51.60%`** | `50.00%` | **`72.20%`** | `61.60%` | `288.2` | `19.6%` | **`47.8%`** |
| `L0–23` *(All layers)* | `~5.1M` | `96.9%` | `51.20%` | **`50.90%`** | `71.80%` | **`62.00%`** | `252.8` | `11.2%` | `47.5%` |

- **Clean mechanistic split:** `L7–14` drives anti-rambling & `Pass@4` (`Cut%: 26.5% → 16.2%`, `Pass@4: +2.0 pts`), while `L15–20` drives `Greedy` & `Valid%` precision without touching length (`Len: 312 → 310`, `Valid%: +2.5 pts`).
- **Middle + Bubble (`L7–20`) matches full-stack `L0–23` with ~42% fewer params:** Combining `L7–14` + `L15–20` (`2.98M` vs `~5.1M`) while keeping the Surface Trunk (`L0–6`), late readout (`L21–23`), and all DeltaNet decay gates frozen lands right alongside `L0–23`—slightly ahead on `Greedy` (`51.60%` vs `51.20%`), `Pass@4` (`72.20%` vs `71.80%`), and `Valid%` (`47.8%` vs `47.5%`), and slightly behind on `Sampled` (`50.00%` vs `50.90%`), `Maj@4` (`61.60%` vs `62.00%`), and `Cut%` (`19.6%` vs `11.2%`).

---

### Series Wrap-Up

1. [Reverse-Engineering LIMA's Combinatorial Structure]({{ "/2026/12/reverse-engineering-lima-combinatorial-structure/" | relative_url }})
2. [The 1/W Attention-Sink Mirage & Layer-10's Continuous Manifold]({{ "/2026/12/layer10-attention-sink-mirage-and-manifold-steering/" | relative_url }})
3. [A 42 KB Pure C99 Zero-VRAM Prompt Router]({{ "/2026/12/pure-c99-zero-vram-prompt-router/" | relative_url }})
4. [Inside the Residual Stream: Jacobian-Lens (L23–L28) & Perplexity–Structure Divergence]({{ "/2026/12/jacobian-lens-concept-graphs-and-perplexity-divergence/" | relative_url }})
5. [Zero-Training 17.1% → 50.5% GSM8K via Loop-Onset Attractors]({{ "/2026/12/zero-training-gsm8k-loop-onset-attractors/" | relative_url }})
6. [Trunk-Frozen Rank-1 Calculator GRPO (and a Caution on Soft Prose Rewards)]({{ "/2026/12/trunk-frozen-rank1-calculator-grpo/" | relative_url }})
7. **RLVR-WTF: Matching Full-Dataset GRPO on GSM8K with 5 Prompts** *(this post)*

The common thread across all seven: small models already have far more structure inside their residual streams than their raw benchmark scores suggest—if you check for confounds (`1/W` sinks, scraping caps, static-pruning jitter, soft-reward interference, over-compression cliffs) before reaching for bigger models or bigger datasets.
