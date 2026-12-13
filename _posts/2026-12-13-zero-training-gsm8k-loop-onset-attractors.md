---
layout: post
title: "Zero-Training 17.1% → 50.5% GSM8K via Loop-Onset Attractors"
date: 2026-12-13 00:05:00 +0000
tags: [interpretability, deltanet, gsm8k, inference, qwen, series]
---

*Part 5 of a 7-part series of field notes on small-model post-training, residual-stream geometry, and bare-metal inference. [Read Part 4 here.]({{ "/2026/12/jacobian-lens-concept-graphs-and-perplexity-divergence/" | relative_url }})*

---

When you run `Qwen/Qwen3.5-0.8B` unassisted on GSM8K (`N = 1,319`, `max_tokens = 1,024`), it scores **`17.13%`**—and gets trapped in endless repetition loops on **`38.36%`** (`506 / 1,319`) of the dataset.

Most people assume a 0.8B model just "doesn't know the math." That assumption is mostly wrong. By localizing *where* loops ignite inside `Qwen3.5-0.8B`'s hybrid Gated-DeltaNet stack and combining two zero-training inference interventions—**budget-matched force-closing** and a **confidence-gated `19 KB` `r=1` LoRA restart**—we lifted GSM8K accuracy from **`17.13%` → `50.49%` (`666 / 1,319`, `0.00%` loops)** with **zero gradient steps and zero calculator tools**.

---

## 1. Localizing Loop Onset: Mid-Layer Blocks (`L14–L15`), Not `L23`

To find where repetition actually *starts* (rather than where it echoes after the fact), we compared two contrastive residual/MLP scoring methods across all 1,319 rollouts:

- **Cross-rollout `onset` pooling:** peaks at **`(L15 Attn, L13 DeltaNet)`** (`Fisher d' = 2.80–2.83`).
- **Paired `within_onset` pooling** (`[t_onset-1 : t_onset+3]` minus `[t_onset-40 : t_onset-16]` inside the *same* trajectory, removing prompt-difficulty confounds): peaks at **`(L14 DeltaNet, L15 Attn)`** (`Fisher d' = 1.33–1.34`).
- **Final layer `L23`:** spikes only *after* repetition is already locked in.

We can construct a zero-training, rank-1 (`19 KB`) directional pruning LoRA directly from those contrastive `within_onset` vectors at `(L14, L15)`.

---

## 2. Why Static Always-On Pruning Is Zero-Sum Jitter

The naive thing to do with a loop-pruning LoRA is leave it turned on for every prompt. Here is why that fails:

Under symbolic `math_verify` scoring (`16.98%` base = `160` clean solves + `64` solved-then-looping traces), static always-on `(L15, L13)` pruning nudges accuracy to `18.12%` (net `+15`), but look underneath the headline:
- **Gained:** `+153` (`+54` from broken loops + `+99` from perturbing `1,024`-token meandering traces).
- **Regressed:** **`-138`** (`-94` clean solves + `-44` solved-then-looping traces).
- **Loop rate:** barely budged (`38.36% → 36.77%`) because static perturbation *induced `188` new loops* on previously non-looping problems.

Always-on perturbation is mostly zero-sum jitter. You only want to fire the adapter **when a loop is actually detected**.

---

## 3. Recurrent DeltaNet Basin Lock-In (`b8/b16/b32` vs. `cut = 0`)

Leaving non-looping trajectories untouched immediately guarantees **`0 / 160` (`0.0%`) regressions on clean solves**.

Next, when a 3-repeat n-gram detector trips at `t_onset`, how far back do you need to rewind?

| Loop-Triggered Intervention | Clean Solve Regressions | Loops Broken (`of 506`) | Dataset Loop Rate |
|---|---:|---:|---:|
| Base (`no intervention`) | `0` | `0` (`0.0%`) | `38.36%` |
| Shallow backtrack (`t_onset - 8 / -16 / -32`) | **`0 / 160`** | `27–78` (**`5.3%–15.4%`**) | `32.4%–36.3%` |
| **Full restart (`cut = 0` + `within_onset` `L14, L15` `r=1` LoRA)** | **`0 / 160`** | **`233` (`46.0%`)** | **`20.70%`** |

Shallow backtracking (`-8`, `-16`, `-32` tokens) barely works (`5.3%–15.4%` broken). Full restart (`cut = 0`) with the `19 KB` `within_onset` LoRA breaks **`46.0%`** of loops and cuts dataset-wide looping nearly in half (`38.36% → 20.70%`).

That is a clean diagnostic of **recurrent basin lock-in**: in a `3:1` Gated-DeltaNet hybrid, the recurrent state `S_t` is already deep inside the limit-cycle attractor 16–32 tokens *before* the surface text repeats three times. Rewinding 32 tokens leaves `S_t` trapped in the same basin.

---

## 4. The Zero-Training `17.13% → 45.56% → 50.49%` Cascade

While inspecting the 506 looping traces, we noticed something surprising: **`63–64` of them had already computed the right numeric answer inside `<think>`** before getting stuck in a self-verification loop without ever emitting `</think>`.

So we tested a simple probe: at `t_onset`, append `\n</think>\nFinal Answer: \boxed{` and read the minimum token probability (`min_ans_prob`) of the generated answer (`3.81s` total across `501` loops).

That single unsupervised number produced a **`2.69×` separation**:
- **Solved-before-loop trajectories:** `mean min_ans_prob = 0.852`
- **Stuck-mid-calculation loops:** `mean min_ans_prob = 0.317`

Now put the pieces together in two strictly budget-matched (`≤ 1,024` tokens) regimes:

| Regime (`Qwen3.5-0.8B`, `N = 1,319`, `MaxTok ≤ 1,024`) | GSM8K Acc | Net Solved (`Δ`) | Final Loop Rate |
|---|---:|---:|---:|
| **Base unedited** | `17.13%` (`226`) | `0` | `38.36%` |
| **Loop-only cascade** *(keep force-close if `min_ans_prob ≥ 0.90`, else `cut=0` `within_onset` `r=1` restart + force-close; `818` non-looping untouched)* | **`25.78%`** (`340`) | **`+114`** (`7.6×` static!) | **`0.00%`** |
| **Universal `995`-token force-close** *(reserve last `29` tokens of `1,024` budget to close unclosed `<think>`)* | **`45.56%`** (`601`) | `+375` | `0.00%` |
| **Universal force-close + confidence-gated `19 KB` `within_onset` `r=1` restart** | **`50.49%`** (`666`) | **`+440`** (`+4.93 pp` over force-close) | **`0.00%`** |

Zero gradient steps. Zero calculator tools. Just a `19 KB` rank-1 contrastive adapter and a confidence-gated `</think>` close—turning a `17.1%` looping small model into a `50.5%` zero-loop solver.

*(Methodological caveat: the contrastive `within_onset` LoRA directions were extracted from the same 1,319 GSM8K rollouts and the `min_ans_prob ≥ 0.90` threshold was evaluated without a separate held-out split. The universal force-close jump `17.13% → 45.56%` uses no fitted parameters, while the additional `+4.93 pp` from the `r=1` restart should be read as an in-sample result pending held-out validation.)*

---

### Next in the Series

In **Part 6**, we *do* turn on gradient updates—freezing `embed_tokens` + `L0–L10` bit-exactly and training a **rank-1 (`0.043%` params) calculator GRPO** adapter on `Qwen3.5-0.8B-Base`, proving causal symbolic delegation, and looking at a single-seed comparison where adding dense LLM prose-step rewards moved accuracy down (`50.5% → 42.0%`) while nearly tripling runtime.
