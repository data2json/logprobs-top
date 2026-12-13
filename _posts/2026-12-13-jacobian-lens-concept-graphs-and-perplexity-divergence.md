---
layout: post
title: "Inside the Residual Stream: Jacobian-Lens (L23–L28) & Perplexity–Structure Divergence"
date: 2026-12-13 00:04:00 +0000
tags: [interpretability, jacobian-lens, lora, qwen, series]
---

*Part 4 of a 7-part series of field notes on small-model post-training, residual-stream geometry, and bare-metal inference. [Read Part 3 here.]({{ "/2026/12/pure-c99-zero-vram-prompt-router/" | relative_url }})*

---

In Parts 2 and 3, we stayed at Layer 10—the input-encoding manifold of `Qwen/Qwen3.5-4B`. Now we climb into the upper half of the network (`L23–L28`) using the **Jacobian-Lens** (`jlens`).

Standard logit-lens projects an intermediate hidden state `h_l` straight through the unembedding matrix, which often fails because intermediate layers sit in a rotated, differently scaled coordinate frame than `h_final`. The Jacobian-Lens fixes this by linearly transporting `h_l` along the average input–output Jacobian:

```text
lens_l(h_p) = unembed(J_l · h_p),   where J_l = E[ ∂h_final / ∂h_l ]
```

When you apply `J_l` at **Layers `23–28`**—right before the final layer (`L31`) collapses the representation into surface next-token syntax—you can literally watch the model bind physical units, resolve elided coreference, and build persistent concept graphs.

---

## 1. Physical Dimensions & Elided Coreference at Number Positions

Two examples from our audited captures make the mechanism unmistakable.

### Physical quantity → unit progression
Consider the sentence:
> *"When the velocity is 8 miles per hour, the pressure on a sail of 2 square feet is 4 pounds"*

- At token **`'8'`** (`pos 36`): **`L24`** reads out the abstract physical dimension `[' speeds', ' velocity', ' speed']`, which sharpens by **`L28`** into specific units `[' ft', ' mph', ' feet']`.
- At token **`'4'`** (`pos 53`, causally *prior* to `'pounds'` at `pos 54`): **`L24`** simultaneously reads out both unit and physical dimension: `[' pounds', ' pressure', ' Pressure']`.

### Non-trivial coreference & ellipsis resolution (not mere next-token prediction)
Now look at the classic GSM8K opener:
> *"Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg."*

| Token Position | Next Surface Token | Final Layer `L31` Top-1 | `L23–L28` Jacobian-Lens Top-1 | What It Proves |
|---|---|---|---|---|
| `P14`: **`'three'`** | `'for'` | `'-four'` (lexical) | **`'eggs'`** (`L25–L28`, rank 0) | Resolves elided object |
| `P30`: **`'four'`** | `'.'` *(after `'muffins'`)* | `'of'` (syntax) | **`'eggs'`** (`L23–L30`, rank 0) | **Binds elided referent & rejects local distractor `'muffins'`** |
| `P44`: **`'2'`** | `'per'` | — | **`'each'` / `'per'`** (`L21–L29`) | Encodes a **rate** (`$/item`), not a bare count |

Two sharp boundary conditions also fell out of the scans:
1. **Multi-digit numbers (`16` → `'1'`, `'6'`) bind the physical referent *only* on the final digit token (`'6'`).** Leading digit tokens read punctuation/digits.
2. **Early layers (`L0–L18`) at number positions emit formatting/punctuation.** The clean semantic readout window is specifically **`L23–L28`**.

---

## 2. Concept Graph Topology (`L20–L28`)

When you track which decoded concepts persist across `L20–L28` over an entire prompt + answer, they don't look like a flat bag of tokens—they form a **concept graph** with three distinct node types:

- **HUB:** persists across `≥ 3` separate bursts and `≥ 35%` of the sequence.
- **BRIDGE:** `≥ 2` bursts linking episodes.
- **EPISODE:** a single localized burst.

On Janet's ducks (`gsm8k_main_1.txt`), the `L20–L28` Jacobian-Lens stream extracts a tight backbone of hubs—`egg` (dwell `88`, `9` bursts, mean `L25.5`), `sell` (dwell `45`, `9` bursts, `L22.9`), `market` (dwell `43`, `3` bursts, `L25.5`), `day` (dwell `25`, `5` bursts, `L25.3`), and `money` (dwell `20`, `3` bursts, `L24.3`)—with vertical stack co-binding (`<==>`, appearing simultaneously across `L20–L28` at the same token) tying `farmer <==> market <==> sell <==> egg` together.

---

## 3. The Perplexity–Structure Divergence (`13–1` in Jacobian-Gated LoRA)

The Jacobian singular-value profile across layers doesn't just give us a microscope—it also tells us where the network's representation transitions from input encoding to output generation. On `Qwen3.5-4B`, fitting a sigmoid to the Jacobian transition locates the global inflection midpoint at **`l0 = 16.00`**.

We used that fit to initialize per-layer `CosineGate × NormGate` LoRA scaling (`train_gated_peft.py`) and ran a controlled comparison: **`trainable=True`** vs. **`trainable=False`** gates.

Here is the result that should make anyone skeptical of evaluating fine-tunes by training loss alone:

| Variant | Training Cross-Entropy | Structured Generation Win Rate | Failure Mode |
|---|---:|---:|---|
| **Jacobian-Gated LoRA (`trainable=False`)** | `1.577` | `1` | Hallucinates prompt numbers; collapses on nested HTML/markup |
| **Jacobian-Gated LoRA (`trainable=True`)** | **`1.572`** *(0.3% gap)* | **`13`** (**13–1 win**) | Exact arithmetic, valid HTML, non-echoed comparisons |

A **`0.3%`** difference in cross-entropy hid a **`13–1` blowout** on actual structured generation.

And when allowed to train freely, what did the gates actually learn?
- The global transition midpoint `l0` moved only from `16.00` → **`15.997`** (consistent with—though not by itself proof of, since small gradients could also keep it near initialization—the Jacobian midpoint).
- Meanwhile, the early-layer gate selectivity slope `k` steepened by **`+27%`**, sharpening the separation between the frozen-like early trunk and the adaptable upper layers.

---

### Next in the Series

We've seen how `L23–L28` tracks bound quantities and how `L16` marks the transition midpoint. Now we switch to **`Qwen/Qwen3.5-0.8B`** on GSM8K, where unassisted rollouts get stuck in endless repetition loops **`38.4%`** of the time.

In **Part 5**, we localize periodic loop onset to mid-layer blocks (`L14 DeltaNet, L15 Attn`), prove why shallow backtracking fails in recurrent DeltaNet basins, and build a **zero-training cascade** that jumps GSM8K accuracy from **`17.13%` → `50.49%`** (`0.00%` loops) with **zero gradient steps and zero calculator tools**.
