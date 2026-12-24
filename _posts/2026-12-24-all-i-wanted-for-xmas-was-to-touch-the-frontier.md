---
layout: post
title: "All I Wanted for Christmas Was to Touch the Frontier"
subtitle: "Taking Qwen3.5-0.8B from 53.5% to 67.6% on full GSM8K test (non-thinking, single-pass greedy) with Dr. GRPO, colocated vLLM, and co-resident KeyStone-0.8B QAG verifiers on one RTX 4090."
date: 2026-12-24 14:10:00 +0000
tags: [keystone, rlvr, grpo, qwen, vllm, gsm8k, qag, frontier]
---

All I wanted for Christmas was to touch the frontier on a single consumer GPU.

Yesterday we released **[KeyStone-0.8B](https://logprobs.top/2026/12/introducing-keystone-08b-single-pass-verifiers/)**—14 Apache-2.0 single-pass QAG verifiers sharing one `Qwen3.5-0.8B` backbone in under `2 GiB` of VRAM. Today we put them to work in a live RLVR loop, starting from Will Brown's classic GSM8K `grpo_demo.py` and pushing `Qwen/Qwen3.5-0.8B` (non-thinking, `<reasoning>...</reasoning><answer>...</answer>`, single-pass greedy decoding) from **`53.53%`** to **`67.63%`** on the **full 1,319-question GSM8K `test` split**—on a single RTX 4090 (`24 GiB`).

---

## The Headline Result (Full GSM8K `test`, `n = 1,319`, Greedy)

Every single checkpoint from step 100 to step 600 beat the previous one on the full 1,319-question test set (`max_tokens = 1024`, numeric/rational equivalence):

| Checkpoint | GSM8K `test` Acc (`n=1,319`) | Delta vs. `BASE` | Strict XML Format |
| :--- | :---: | :---: | :---: |
| `BASE` (`Qwen/Qwen3.5-0.8B`) | `53.53%` | — | `62.5%` |
| `checkpoint-100` | `60.80%` | `+7.27 pts` | `92.5%` |
| `checkpoint-200` | `60.96%` | `+7.43 pts` | `88.4%` |
| `checkpoint-300` | `65.43%` | `+11.90 pts` | **`94.0%`** |
| `checkpoint-400` | `66.03%` | `+12.50 pts` | `89.5%` |
| `checkpoint-500` | `66.94%` | `+13.41 pts` | `90.1%` |
| **`checkpoint-600`** | **`67.63%`** | **`+14.10 pts`** | `90.1%` |
| `checkpoint-700` | `66.34%` | `+12.81 pts` | `90.7%` |
| `checkpoint-800` | `66.49%` | `+12.96 pts` | `90.6%` |
| `checkpoint-900` | `67.02%` | `+13.49 pts` | `90.8%` |
| `checkpoint-1000` | `65.81%` | `+12.28 pts` | `90.6%` |

And the wildest stat from the training logs: **`0.0%` zero-std prompt groups across all 1,000 steps** (`64,000` rollouts, `34.18M` tokens).

---

## Why Continuous Multi-Bank QAG Rewards Matter in GRPO

Standard binary-outcome GRPO (`2.0` if right, `0.0` if wrong) has two well-known failure modes on small models:

1. **Dead-gradient groups (`zero_std`):** Whenever all `G` rollouts in a group are right (`8/8`) or wrong (`0/8`), group-normalized advantage is identically zero—burning rollouts for zero gradient.
2. **Lucky-guess reinforcement:** A broken derivation that stumbles onto `<answer>28</answer>` gets the exact same `+2.0` as a clean proof.

Mounting two KeyStone banks co-resident on **one shared `Qwen3.5-0.8B` backbone** (`MultiBankSlotEngine`, `~1.7 GiB` VRAM total) solved both in a single forward pass per bank:

- **`qag_cb_derivation`** (`KeyStone-0.8B-CB-Derivation`, 16 symbolic derivation / step-error slots):
  - Correct + gates pass: `+calibrated_reward`
  - Wrong + gates pass: `+0.20 × calibrated_reward` *(anti-farming cap so clean algebra on a wrong setup can't dominate)*
  - Hard-gate veto: `-0.50 × (1 - calibrated_reward)` *(smooth continuous penalty in `[-0.5, 0]`)*
- **`qag_think`** (`KeyStone-0.8B-Think`, 16 CoT anti-looping & trace-answer consistency slots):
  - Correct + gates pass: `+0.50 × calibrated_reward`
  - Wrong + gates pass: `+0.10 × calibrated_reward`
  - Hard-gate veto: `-0.30 × (1 - calibrated_reward)`

Because both banks emit calibrated continuous scores even on `0/8` and `8/8` groups, **every single prompt group** produced a live, smooth gradient (`grad_norm` stayed locked at `0.09–0.16` and `zero_std = 0.0%` from step 5 to step 1,000).

---

## Four Hard-Won RLVR Lessons From v1 → v8

Getting to `67.63%` took 8 fast iterations on the 4090. Four ablations stood out:

1. **Raw string equality (`r == a`) was throwing away `17.0` points of signal.**
   Base `Qwen3.5-0.8B` scored `30.5%` under naive string equality and **`47.5%`** on the exact same 200-question slice once we added `Fraction` / `Decimal` equivalence stripping `$`, `,`, `%`, and trailing units (`$28`, `180 meters`, `56/2`). In GRPO, a single false negative inside an 8-rollout group flips a valid derivation from positive to negative advantage.
2. **Never put `presence_penalty=1.5` inside GRPO training rollouts.**
   Qwen3.5's model card recommends `presence_penalty=1.5` for *inference* to prevent Gated DeltaNet repetition loops. When we passed it to colocated vLLM during GRPO training (`v4`), vLLM's penalized logits diverged from the unpenalized PyTorch policy: `sampling_logp_difference` jumped **10×** (`0.011 → 0.116`), `importance_sampling_ratio` collapsed to `0.21–0.31`, and `grad_norm` shrank **10×** (`0.15 → 0.014`). Dropping `presence_penalty` back to `0.0` (while keeping `top_p=0.95, top_k=20`) immediately restored `IS ≈ 0.96` and produced our fastest, cleanest climb (`v5`).
3. **Additive outcome + continuous process beats hard-gating `correctness` on derivation (`67.6%` vs. `59.7%`).**
   In `v8`, we tried hard-gating `correctness` on `qag_cb_derivation` (crushing `correct + gate_veto` down to `0.5 × cal`). Strict XML format jumped to **`97.3%`** and clipping plunged to **`2.3%`**, *but* GSM8K test accuracy capped at `59.7%` because `G_theorem_preconditions` occasionally flagged terse valid arithmetic. Keeping standalone `correctness` (`+2.0`) alongside continuous KeyStone shaping (`v5`) delivered **`+8` points** higher accuracy.
4. **Fused kernels + colocated `vLLM 0.35.0` make single-GPU RLVR fly.**
   Installing `causal-conv1d==1.7.0` and `flash-linear-attention==0.6.2` alongside `vllm==0.35.0` and `trl==1.20.0` (`loss_type="dr_grpo"`, `beta=0.0`, `epsilon_high=0.28`) kept the RTX 4090 pegged at `96%` utilization (`~19.6 / 24.6 GiB` VRAM) with policy + colocated vLLM + 2 co-resident KeyStone banks all running on one card.

---

## Reproduce It

- **KeyStone-0.8B Collection (Apache-2.0):** [huggingface.co/collections/essobi/keystone-single-pass-qag-verifier-suite](https://huggingface.co/collections/essobi/keystone-single-pass-qag-verifier-suite-6b2c2816be0260f4ebdf2819)
- **Unified Multi-LoRA Bank (`qag_cb_derivation` + `qag_think` + 12 more):** [huggingface.co/essobi/KeyStone-0.8B-Bank](https://huggingface.co/essobi/KeyStone-0.8B-Bank)

Merry Christmas from a single RTX 4090.
