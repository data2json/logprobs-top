---
layout: post
title: "Trunk-Frozen Rank-1 Calculator GRPO (and a Caution on Soft Prose Rewards)"
date: 2026-12-13 00:06:00 +0000
tags: [rlvr, grpo, lora, gsm8k, qwen, series]
---

*Part 6 of a 7-part series of field notes on small-model post-training, residual-stream geometry, and bare-metal inference. [Read Part 5 here.]({{ "/2026/12/zero-training-gsm8k-loop-onset-attractors/" | relative_url }})*

---

Across Parts 2–4, we saw a consistent architectural division of labor in `Qwen3.5`: the early layers (`L0–L10`) act as a stable input-encoding trunk, while reasoning, verbosity, and task execution live in the upper half.

That suggests a concrete post-training bet: **if you freeze `embed_tokens` and `layers.0..10` bit-exactly, how much reasoning lift can you get from a single rank-1 (`r = 1`) LoRA on `layers.11..23`?**

On `Qwen/Qwen3.5-0.8B-Base` with multi-turn calculator GRPO, the answer is: **more than double the accuracy, using `0.043%` of the model's parameters**—and in a single-seed follow-up, bolting a dense LLM "step-quality" reward on top slowed training by `2.7×` while trending worse on accuracy.

---

## 1. Freezing the Trunk Bit-Exactly (`0.043%` Trainable Params)

We froze all **149 tensors** in `embed_tokens` + `layers.0..10` (`max_abs_diff = 0.0` verified across every SFT and GRPO checkpoint) and attached a **rank-1 (`r = 1`) LoRA** to `layers.11..23`—just **`363,296` trainable parameters** out of `845M` total (**`0.043%`**).

After a short 120-step interleaved SFT warmup to teach the `<tool_call>` / `<tool_response>` format, we ran multi-turn calculator GRPO with `env_mask = 0` on `<tool_response>` spans so gradients only flow through the model's own tokens, scored purely by exact final-answer verification (`\boxed{} == gold`).

The full held-out GSM8K (`N = 1,300`) results:

| Checkpoint / Eval Mode (`Qwen3.5-0.8B-Base`, `L0–10` Frozen, `r = 1`) | GSM8K Exact-Match Acc | Mean Tokens / Problem |
|---|---:|---:|
| **120-step SFT warmup** (full `N = 1,300`) | `22.85%` | — |
| **Rank-1 Calculator GRPO** (full `N = 1,300`) | **`47.77%`** (`+24.92 pp`) | `117–124` |
| **Rank-1 Calculator GRPO, constant LR** (`N = 200` live eval) | **`50.50%`** | `117` |

A `363K`-parameter rank-1 adapter—leaving the entire early trunk bit-for-bit untouched—more than doubles GSM8K accuracy while keeping rollouts ultra-terse (`117–124` tokens per problem).

---

## 2. Causal Tool-Delegation Proof (Not Memorized Arithmetic)

Whenever a small model jumps `+25 pp` on GSM8K with a calculator tool, you have to check whether it actually learned to *translate word problems into symbolic expressions* or just memorized arithmetic patterns while emitting decorative tool tags.

We ran a direct causal ablation at inference on the `47.77%` checkpoint (`N = 1,300`):

| Inference Condition (`N = 1,300`) | GSM8K Accuracy |
|---|---:|
| **Normal calculator execution** | **`47.77%`** |
| **Allowing free-running self-simulated tool tags** *(no real calculator)* | `12.00%` |
| **Blocking `<tool_call>` completely** | **`8.31%`** |

Accuracy collapses from **`47.77%` → `8.31%`** when `<tool_call>` is blocked. The `0.043%` rank-1 update didn't memorize arithmetic—it learned genuine **word-problem-to-symbolic-expression translation** and delegated the computation cleanly to the environment.

---

## 3. Caution: Adding Dense LLM Prose-Step Rewards

A tempting follow-up in RLVR is to "densify" the sparse outcome reward by adding a process-style LLM judge that scores intermediate reasoning steps.

We tested this head-to-head on the exact same constant-LR GRPO setup (`t128_p8_r` vs. `t128_p8`), adding a 6-question single-pass `Intern-Decision-4B` step-prose reward on top of the exact calculator-verified outcome reward.

In a single-seed head-to-head comparison at `N = 200` (`101` vs. `84` correct, `p ≈ 0.09` unpaired), the extra reward moved every metric in the wrong direction:

| GRPO Reward Setup (`Qwen3.5-0.8B-Base`, `r = 1`, const LR) | GSM8K Acc (`N = 200`) | Mean Tokens | Wall-Clock Time |
|---|---:|---:|---:|
| **Exact outcome verifier only (`t128_p8`)** | **`50.5%`** | **`117`** | **`5,267 s`** |
| **Outcome verifier + 6-Q `Intern-Decision-4B` prose reward (`t128_p8_r`)** | `42.0%` (`-8.5 pp`) | `171` (`+46%`) | `14,306 s` (`2.7×`) |

Adding soft prose-step rewards:
- **Dropped accuracy by `-8.5 pp`** (`50.5% → 42.0%`)
- **Inflated output length by `+46%`** (`117 → 171` tokens)
- **Nearly tripled training time** (`5,267s → 14,306s`)

This is a single-seed `N = 200` comparison (`p ≈ 0.09` unpaired) rather than a multi-seed proof, so the accuracy gap alone isn't conclusive—but combined with `+46%` longer outputs and `2.7×` wall-clock cost, our working hypothesis is that when an exact symbolic verifier already exists, a soft LLM process rubric adds gradient noise that rewards verbose prose over concise symbolic delegation.

---

### Next in the Series

In **Part 7** (the finale), we drop the calculator entirely and ask how few prompts RLVR actually needs—matching full ~3,200-prompt GSM8K GRPO with **5 prompts total** (~33 minutes of compute), starting with the exact same wind-pressure-on-a-sail prompt from Part 4. [Read Part 7 here.]({{ "/2026/12/beating-full-grpo-on-gsm8k-with-5-prompts/" | relative_url }})
