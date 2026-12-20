---
layout: post
title: "L10 Part 3: Approximating Layer 10 in 4.1 Microseconds (11 Autoresearch Cycles)"
subtitle: "Distilling 104,585 Qwen3.5-4B Layer-10 states and a dual-layer vocab prior into 1.78 MB of pure C99."
date: 2026-12-20 05:27:00 +0000
tags: [l10, c99, routing, autoresearch, systems, qwen]
---

*Part 3 of the 5-part Layer-10 series. [Part 2]({% post_url 2026-12-20-l10-part-2-causal-steering-and-cross-talk %}) covered Löwdin causal steering and closed-loop synthesis. (See also our earlier [Dec 13 router overview]({% post_url 2026-12-13-pure-c99-zero-vram-prompt-router %})).*

- **C99 source, `1.78 MB` weights & cycle logs:** [github.com/data2json/qwen-l10](https://github.com/data2json/qwen-l10/tree/blog-2026-12-20-part3) (`c99/trit_router_81.c`, `logs/autoresearch_pre_prefill_evals.md`, `logs/autoresearch_pre_prefill_loop.tsv`)
- **`104,585`-prompt exact L10 teacher corpus (`teacher_110k`) & `67.5K` vocab prior:** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)

---

## 1. The Hard Guards (`<= 5.0 µs`, `<= 2.0 MB`, Zero Tokenizer)

Running `Qwen/Qwen3.5-4B`'s first 11 layers gives exact prompt coordinates (Part 4), but corpus-scale filtering and pre-prefill dispatch often need a routing decision on a **raw UTF-8 string before tokenization starts**—with zero neural runtime, zero heap allocations, and zero GPU VRAM.

We set up an autonomous metric-optimization loop (`optimize-metric-261206-0733`) targeting 5-fold out-of-fold (OOF) exact trit accuracy across the Compact 4D `81`-cell (`3^4`) Layer-10 lattice on `LIMA-train` (`N = 1,030`), keeping `LIMA-test` (`N = 300`) strictly locked out until final verification. Every candidate commit had to clear four hard C99 guards on a 2014 4-core Haswell `i7-4790K`:

1. **`trit_router_weights.bin <= 2.00 MB`** (`0` bytes GPU VRAM).
2. **`tr81_route_pre_prefill` latency `<= 5.00 µs`** per prompt (`libc.so.6` + `libm.so.6` only, `0` `malloc` calls).
3. **C99 vs. Python numerical parity `< 5e-6`** max `|Δz|` across all 4 axes.
4. **Mid-prefill exact `4 × 21` path untouched** (`~20 ns`, `100.0%` cell parity).

Cycle 0 (`fa68ae7`) trained a linear `32,768`-bucket FNV-1a word/character n-gram Ridge regression on `~3,000` labeled prompts (`515 KB`, `1.33 µs`), scoring **`64.66%` OOF exact trit accuracy** (`mean r = 0.7210`, `1.31%` opposite-pole `L ↔ H` flips).

---

## 2. Six Failed Cycles (What Blew Past `5 µs` or Regressed OOF)

Six of the first nine optimization cycles were automatically discarded (`logs/autoresearch_pre_prefill_loop.tsv`):

| Cycle | Change Tested | OOF Trit Acc | OOF *r* | Blob | C Latency | Verdict & Why It Failed |
|---:|---|---:|---:|---:|---:|---|
| `0` | `32k` FNV-1a linear Ridge (`3k` prompts) | `64.66%` | `0.7210` | `515 KB` | `1.33 µs` | `baseline` |
| `1` | Unbounded IDF feature weighting | `63.76%` | `0.7025` | `515 KB` | `1.37 µs` | `discard` — inflated rare singleton noise |
| `2` | `+18.5k` offline L10 prompts (fold-local `Ch 3` impute) | `66.58%` | `0.7648` | `515 KB` | `1.38 µs` | `keep` |
| `3` | `65k` buckets + per-hit `log1pf` sublinear TF | `68.18%` | `0.7841` | `516 KB` | **`13.64 µs`** | `guard_fail` — transcendental `log1pf` in token loop |
| `4` | `43k` exact GPU L10 teacher + branching `LexCollector` | `70.17%` | `0.7957` | `516 KB` | **`7.26 µs`** | `guard_fail` — deduplication branch stalls |
| `5` | Macro-unrolled register accum + `43k` GPU teacher | `70.19%` | `0.7934` | `516 KB` | `2.22 µs` | `keep` |
| `7` | `65k × 24` `int8` Region-MLP (`fp32` inner multiply) | `72.84%` | `0.8279` | `1.54 MB` | **`5.29 µs`** | `guard_fail` — missed `5.00 µs` cap by `286 ns` |
| `8` | Per-channel `int8` + zero-multiply `int32` loop accum | `72.55%` | `0.8270` | `1.02 MB` | `4.01 µs` | `keep` |
| `9` | Unpartitioned `67.5k` Qwen word prior in shared table | `72.40%` | `0.8272` | `1.28 MB` | `2.94 µs` | `discard` — hash collisions with n-gram buckets |
| `10` | Bit-16 partitioned `131k` buckets + `8` `tanh` channels | `73.40%` | `0.8384` | `1.78 MB` | `3.79 µs` | `keep` |
| **`11`** | **`104.6k` exact L10 teacher + `L0+L10` dual prior + `5×18` bagged Softsign-Swish MLP** | **`74.32%`** | **`0.8554`** | **`1.78 MB`** | **`4.17 µs`** | **`verified`** (`0.05%` OOF `L↔H` flips) |

Three systems lessons came directly out of those discards:
1. **No `libm` calls or branches per token:** Calling `log1pf` per unique n-gram (`Cycle 3`, `13.64 µs`) or branching to deduplicate bucket hits (`Cycle 4`, `7.26 µs`) costs 3–10x more than the linear algebra itself.
2. **Zero-multiply `int32` inner loop (`Cycle 8` vs. `Cycle 7`):** Dequantizing `int8` weights inside the token loop (`5.29 µs`) missed the `5 µs` guard by `286 ns`. Accumulating raw `int8` rows directly into `int32` registers (`acc[h] += w_row[h]`) and applying per-channel `fp32` scales *once* at the end of the prompt cut latency by `1.28 µs`.
3. **Hash-table partitioning (`Cycle 10` vs. `Cycle 9`):** Mixing single-word vocabulary priors into the same modulo hash space as character/word bi-grams degraded OOF accuracy (`72.55% -> 72.40%`) via collisions.

---

## 3. Scaling the `104,585` Teacher Pool and Dual-Layer (`L0 + L10`) Word Priors

Two data moves drove most of the `+0.134` OOF Pearson `r` gain without adding a single runtime instruction:

- **`104,585` exact GPU teacher prompts (`scripts/expand_gpu_teacher_110k.py`):** Linear hash models over `131,072` buckets starve on `1,030` LIMA rows. Running `Qwen3.5-4B` `layers[0..10]` across `104,585` deduplicated prompts from public instruction/math/code/creative pools (`teacher_110k` config on Hugging Face) gave dense exact supervision over rare technical tokens and phrasing patterns.
- **Collision-free `67.5K` Qwen `L0 + L10` word priors (`scripts/extract_qwen_vocab_prior.py`, `qwen_vocab_l10.npz`):** We ran `67,500` clean single-word Qwen vocabulary entries through `Qwen3.5-4B` `layers[0..10]` offline to record how strongly each standalone word excites `L0` embeddings and the `17` `L10` channels. Splitting the `131,072`-row `int8` table at bit 16—buckets `0..65,535` reserved exclusively for single-word Qwen priors, buckets `65,536..131,071` (`0x10000 | (hash & 0xFFFF)`) for word bigrams and char `3/4/5`-grams—eliminated cross-tier collisions.

---

## 4. The `4.13 µs` C99 Hot Path and Locked-Out `LIMA-test` Results

In `c99/trit_router_81.c`, each bucket hit simply adds a `98`-byte `int8` row (`5 × 18 = 90` bagged Softsign-Swish hidden units + `8` `tanh` ordinal `P25/P75` boundary units, trained against a smooth differentiable trit-hit objective in `scripts/ablate_cycle11.py`) into stack-resident `int32` accumulators:

```c
// Hot token/n-gram accumulation loop: zero float multiplies, zero heap allocations
const int8_t * restrict w_row = ctx->lex_w_int8 + ((size_t)bucket_id * 98u);
for (int h = 0; h < 98; ++h) {
    acc_i32[h] += (int32_t)w_row[h];
}
// Once per prompt: scale by (1 / sqrt(n_hits)) * w_scale[h], apply fast Softsign-Swish + 4x98 readout
```

Unsealing locked-out `LIMA-test` (`N = 300`, `logs/autoresearch_pre_prefill_holdout.json`) once at Cycle 11 (`b14bb84`) confirmed that the OOF gains transferred without overfitting:

| Metric on Locked-Out `LIMA-test` (`N = 300`, `1,200` Axis Trits) | Cycle 0 Baseline | Cycle 11 Verified | Change |
|---|---:|---:|---:|
| **Mean 4D Pearson *r* vs. GPU `Qwen3.5-4B` Layer 10** | `0.7004` | **`0.8733`** *(`0.858–0.887` across all 4 axes)* | **`+0.1729`** |
| **Per-Axis Exact Trit Accuracy** *(random = `37.5%`)* | `65.50%` | **`74.50%`** | **`+9.00 pp`** |
| **Within-1-Trit Accuracy** | `98.75%` | **`99.92%`** | **`+1.17 pp`** |
| **Opposite-Pole Flip Rate (`Low ↔ High`)** | `1.25%` (`15 / 1200`) | **`0.08%` (`1 / 1200`)** | **`-93.6%` flips** |
| **Footprint / Latency / 4-Core Haswell Throughput** | `515 KB` / `1.33 µs` | **`1.78 MB` / `4.13 µs` / `389,438 prompts/s`** | `33.65B prompts/day` |

Cutting `Low ↔ High` pole flips to **1 in 1,200 axis decisions (`0.08%`)** means a creative story prompt is almost never misrouted to deterministic code settings (`T = 0.20`), and a formal algorithm prompt is almost never misrouted to warm narrative sampling (`T = 0.85`).

---

## Next in the Series

At `4.13 µs` (`33.65B prompts/day` on 4 cores), the `1.78 MB` hash router eliminates catastrophic `L ↔ H` flips, but saturates around `74.5%` exact trit accuracy because bag-of-n-grams cannot resolve multi-clause syntax.

In **[Part 4]({% post_url 2026-12-20-l10-part-4-distilling-and-slicing-l10-on-cpu %})**, we climb to **`90.5%–99.5%` exact trit accuracy on CPU (`0` bytes GPU VRAM)**—discovering a surprising negative result when gradient-distilling `4B` into `Qwen3.5-0.8B`, and building a `42 KB` pure-C99 `mmap` `W8A32` engine for `Qwen3.5-4B` `L0–10` that cleaves `99.34%` of `L10.mlp.down_proj` with `0.0000` error.
