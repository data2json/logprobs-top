---
layout: post
title: "Variance-Sorted Residuals and the 16D Layer-10 Prompt Atlas"
subtitle: "Why 17 hand-picked channels missed 78% of Qwen3.5-4B's Layer-10 prompt manifold—and folding all 2,560 channels into a 7.5 µs C99 router and NorthernStar v0.2."
date: 2026-12-21 06:20:00 +0000
tags: [l10, northernstar, interpretability, c99, taxonomy, qwen]
---

After wrapping the [five-part Layer-10 series]({% post_url 2026-12-20-l10-part-1-what-layer-10-encodes %}) and [NorthernStar]({% post_url 2026-12-20-northernstar-fixing-datavoyager-scifi-drift %}), an obvious question came up: **how many orthogonal directions actually exist at `layers[10]` of `Qwen/Qwen3.5-4B`?**

Everything we built earlier—the 6D Varimax manifold, the Löwdin steering basis, and the 81-cell C99 router—started from **17 hand-audited channels** out of `d_model = 2,560`. Because our RTX 4090 was tied up at `100%` utilization on another training run, we reconstructed the full `(1,330 × 2,560)` `GAIR/lima` Layer-10 matrix (`1,030` train + `300` locked-out test) **100% on CPU** (`0` GPU bytes) by pairing our `W8A32` C99 `layers[0..10]` engine ([Part 4]({% post_url 2026-12-20-l10-part-4-distilling-and-slicing-l10-on-cpu %})) with the full `[2560, 9216]` `L10.mlp.down_proj` matrix (`r = 0.99931–0.99998` parity against FP16 GPU activations).

What came back explained why our August scan stopped at 17 channels, tripled held-out manifold coverage (`9.79% → 29.14%`), and folded cleanly into both C99 routers and `NorthernStar v0.2.0`.

- **C99 `16D` routers, `737 KB` fused `W8A32` head & taxonomy logs:** [github.com/data2json/qwen-l10](https://github.com/data2json/qwen-l10/tree/blog-2026-12-21-atlas)
- **`NorthernStar v0.2.0` (`--basis 16d` default + `7.5 µs` C99 `16D` pre-gate):** [github.com/data2json/NorthernStar](https://github.com/data2json/NorthernStar/tree/blog-2026-12-21-atlas)
- **Full-width `16D` + `14`-archetype LIMA dataset (`full2560_16d` config):** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold/tree/blog-2026-12-21-atlas)

---

## 1. Two Reasons `78%` of Layer 10 Stayed Hidden

Running SVD and Horn's Parallel Analysis (`> p95` column-permuted null) across all `2,560` channels on `LIMA-train` (`N = 1,030`) exposed two structural facts:

### Fact #1: `Ch 261` Hid `7.5×` of the Dimensionality Until Length Was Stripped
Across the full `2,560`-dim space, surface prompt length (`[1, W, log(1+W), 1/W, T, log(1+T), 1/T]`) accounts for **`31.0%` of total raw variance** (`28.1%` from 4-term word count alone). Out of `2,560` channels, only **three** have `R²_len > 0.80`: **`Ch 261`** (`R² = 0.977`, `Pos 0` mean **`+25.72`**—more than `14×` larger than any other channel), **`Ch 16`** (`R² = 0.892`, `-1.83`), and **`Ch 92`** (`R² = 0.845`, `-0.32`), while `940` channels are nearly length-invariant (`R²_len < 0.05`).

Because `Ch 261`'s `1/T` sink packs `29.0%` of raw energy into `PC1`, raw mean-pooled Layer 10 has a Participation Ratio (`(sum λ)² / sum λ²`) of just **`11.06`**. Stripping length expands the Participation Ratio **`7.5×` to `82.39`** (`149.62` unit-variance standardized):

| Layer-10 `R^2560` Slice (`LIMA-train` `N = 1,030`) | Participation Ratio | Shannon Eff. Rank | Horn Parallel Analysis (`> p95` Null) | `K` for `50%` Var | `K` for `80%` Var | `K` for `90%` Var |
|---|---:|---:|---:|---:|---:|---:|
| `pos0_h10` *(token 0 only, raw cov)* | `2.31` | `6.35` | `22` | `1` | `5` | `14` |
| `mean_h10` *(raw cov, with `Ch 261` sink)* | `11.06` | `93.23` | `44` | `12` | `147` | `311` |
| **`mean_h10` *(length-clean cov)*** | **`82.39`** | **`260.59`** | **`75`** | **`46`** | **`229`** | **`399`** |
| **`mean_h10` *(length-clean corr / unit-var)*** | **`149.62`** | **`392.28`** | **`120`** | **`87`** | **`313`** | **`485`** |
| `last_h10` *(last token, length-clean cov)* | `154.51` | `381.68` | `112` | `80` | `303` | `478` |

On locked-out `LIMA-test` (`N = 300`), **`169` contiguous train PCs** exceed `2.0×` isotropic noise (`419` contiguous `> 1.0×`). Meanwhile, our 17 curated channels linearly explained only **`22.29%`** of clean `2,560`-dim `LIMA-test` variance (`9.79%` directly inside the 6D `U_sem` subspace), leaving **`94` Parallel-Analysis directions** strictly orthogonal to `z1..z6`.

### Fact #2: `Qwen3.5-4B`'s Residual Channels `0..2559` Are Sorted by Variance (`Spearman r = -0.816`)
Why did `11` of our `17` August channels have tiny indices (`Ch 0, 2, 3, 7, 14, 17, 19, 29, 46, 47, 55, 59`)? In a standard from-scratch transformer, residual coordinates `0..d_model-1` are permutation-symmetric (`r ≈ 0`). In `Qwen/Qwen3.5-4B`, they aren't:

- Clean Layer-10 per-channel variance correlates with channel index `0..2559` at **`Spearman r = -0.816`**, dropping **`19×`** from `ch[0:64]` (`mean_var = 0.0405`) down to `ch[1024:2560]` (`0.0022`).
- In the official Hugging Face `BF16` checkpoint, `layers.0.input_layernorm.weight` decays monotonically across slices (`0.294 → 0.272 → 0.234 → 0.202 → 0.149 → 0.105`, `Spearman r = -0.607`; `Qwen3.5-0.8B` shows the same `-0.466` decay)—a direct fingerprint of **Minitron / Matryoshka importance-sorted width pruning** from a wider teacher.
- Because **`29` of the top `30` highest-variance single channels sit inside `ch[0..63]`** (the lone exception is `Ch 261`), any single-channel variance scan stops in the first 64 indices—even though the **`2,496` tail channels (`ch[64..2559]`) collectively carry `81.16%` of the clean Layer-10 variance** as distributed multi-channel vectors.

---

## 2. The Full-Width `16D` Prompt Space Taxonomy (`A01..A16` + `14` Archetypes)

Sweeping whitened covariance Varimax across `K ∈ {6..64}` on `LIMA-train` (`Cov(Z_train) = I_K`) hit its split-half reproducibility sweet spot at **`K = 16`**: **`15 / 16` axes replicate across independent `515`-prompt halves at `r >= 0.734`** (`12 / 16 >= 0.853`), held-out `LIMA-test` pairwise correlation stays at **`mean |r| = 0.090`**, and unseen `LIMA-test` variance triples from `9.79%` → **`29.14%`** (`37.53%` at `K = 32`).

Six axes (`A01` conflict vs. code, `A03` mechanical troubleshooting vs. persona/poetry, `A05` Linux/CLI/web vs. natural phenomena, `A06` declarative world/live facts vs. domestic craft, `A09` `"Why do..."` curiosity vs. academic CFPs/letters, and `A13` first-person health/parenting vs. market copy) sharpen `z1..z6`. The other **10 orthogonal axes** (`Legacy 6D R² = 0.019–0.205`, with **`36%–89%` of their vector energy in `ch[64..2559]`**) were essentially invisible before:

| New Axis (`Test σ`) | Split-Half *r* | Tail% (`ch>=64`) | Legacy 6D `R²` | Unseen `LIMA-test` (`+`) Pole | Unseen `LIMA-test` (`−`) Pole |
|---|---:|---:|---:|---|---|
| **`A07` `comparison_qa_vs_plans_nlp`** (`0.99`) | `0.930` | `68.5%` | **`0.019`** | `+2.71` *"What is the difference between you and a human?"* / `+2.60` *"...if the South won the Civil War?"* | `-3.00` *"Plan a seven-day trip in China."* / train `-2.52` *"Summarize the text below..."* |
| **`A15` `styling_sched_form_vs_stem`** (`1.02`) | `0.734` | `79.8%` | **`0.046`** | `+2.90` *"what color goes best with teal?"* / `+2.07` *"Write a sentence with all words starting with Y..."* | `-2.70` *"...new AI robot... write an ad"* / `-2.46` *"...nth Fibonacci number using DP"* |
| **`A04` `conv_chat_pii_vs_expository`** (`1.03`) | **`0.986`** | `36.1%` | **`0.071`** | `+2.04` *"Show me the address of Bill Gates."* / train `+5.34` *"Hello, nice to meet you!"* | `-2.95` *"How can governments utilize fiscal and monetary policies..."* |
| **`A16` `formal_math_proofs_vs_chat`** (`1.00`) | `0.916` | `68.4%` | `0.116` | `+3.32` *"Prove that 5 + 3 = 9."* / `+3.25` *"Solve for x in 3x + 10 = 5(x - 2)."* / `+3.16` *"Prove every set is countable."* | `-2.30` *"...remove the rust from the bottom of the toilet."* / `-2.22` *"...Expanse novels... recommendations?"* |
| **`A14` `cross_cultural_nlp_vs_immersion`** (`1.08`) | `0.612` | `67.5%` | `0.124` | `+3.51` *"...misconceptions about... Native American cultural groups?"* / train `+2.96` *"translate into Chinese..."* | `-2.02` *"I'm buying a car for the first time..."* / train `-2.98` *"fanfiction writer... in the last scene"* |
| **`A02` `terse_verdict_quip_vs_howto`** (`1.03`) | `0.966` | **`89.4%`** | `0.145` | `+4.42` *"Write a joke about fruit."* / `+3.70` *"Does P=NP?"* / `+3.32` *"Does Crimea belong to Russia?"* | `-2.29` *"...effective ways to deal with stress?"* / `-2.19` *"...learn how to make latte art?"* |
| **`A12` `culinary_hosting_vs_theory`** (`1.07`) | `0.920` | `58.7%` | `0.172` | `+2.80` *"What flavours would go well with sweet potato gnocchi?"* / `+2.70` *"...regular sugar in cinnamons rolls?"* | `-2.46` *"...primary factors that influence consumer behavior?"* / `-2.36` *"...conflict resolution in the workplace?"* |
| **`A08` `macro_systems_vs_episodes`** (`1.15`) | `0.954` | `48.9%` | `0.175` | `+3.13` *"...academic fields that don't have enough people trying to teach?"* / `+3.02` *"...job creation or technological progress?"* | `-2.18` *"Who was the president in France in 1250?"* / `-2.05` *"My grandmother passed away and left her house..."* |
| **`A10` `travel_itinerary_vs_inspection`** (`1.13`) | `0.888` | `62.5%` | `0.200` | `+4.08` *"Plan a seven-day trip in China."* / `+3.77` *"...6 days in the South of France"* / `+3.68` *"...Vegas... 3.5 days"* | `-2.45` *"What does a dog learn from sniffing..."* / `-1.99` *"...footnote for the authors list in latex"* |
| **`A11` `counterfactuals_vs_etiquette`** (`1.08`) | `0.860` | `72.5%` | `0.205` | `+3.14` *"...if the Mongol conquest... never happened?"* / `+3.01` *"...Internet invented 1,000 years earlier..."* | `-2.86` *"When an interviewer asks 'What is your biggest weakness?'..."* / `-2.85` *"Write an email to your professor..."* |

Spherical Ward clustering on `16D` unit vectors partitions `LIMA` into **14 multi-axis prompt archetypes** (`economics/policy`, `science/NLP`, `family/hosting`, `formal math/modeling`, `Linux/DevOps`, `second-person speculative fiction`, `professional emails/CFPs`, `constrained poetry/wordplay`, `dating/social cues`, `pop-culture parody/lore`, `culinary/DIY`, `language/API comparisons`, `multi-day travel itineraries`, and `clinical/mental-health support`), while zooming to `K = 32` (`37.53%` test var) splits off dedicated micro-axes for **acrostic/rhyming puzzles (`M18`)**, **personal credit/finance (`M21`)**, **ranked sports/gaming leaderboards (`M26`, `r_split = 0.809`)**, and **astrobiology (`M31`, `r_split = 0.815`)**.

---

## 3. Folding All `2,560` Channels Into Both C99 Engines (`0.0 ms` Overhead & `7.5 µs` Pre-Gate)

Reading all `2,560` channels in C99 looks expensive at first glance: in [Part 4]({% post_url 2026-12-20-l10-part-4-distilling-and-slicing-l10-on-cpu %}), cleaving `L10.mlp.down_proj` from `[2560, 9216]` down to `[17, 9216]` saved `99.34%` of that final projection.

We don't have to give a single microsecond of that speedup back. Because mean-pooling commutes with `W_down` (`[2560, 9216]`) and `W_scores_16` (`[2560, 16]`) is linear, we multiply `W_scores_16` through `W_down` **offline**:

```text
z_16 = b_16  +  mean_h_post[1x2560] @ W_16[2560x16]
             +  mean_swiglu[1x9216] @ (W_down^T @ W_16)[9216x16]
             -  surf_len_6[1x6]     @ (beta_len @ W_16)[6x16]
```

`(W_down^T @ W_16)^T` has shape **`[16, 9216]`—one row *smaller* than our old 17-channel `[17, 9216]` cleave**. Attaching that `737.3 KB` sidecar (`l10_16d_fused_head.bin`) to `qwen4b_l10_w8a32.c` reproduces all `16` full-width coordinates across `LIMA-test` to **`7.53e-6` max float32 difference (`0.0 ms` extra latency, `0` GPU bytes)**.

For pre-tokenizer screening (`c99/trit_router_16d.c`), we widened each bucket of `trit_router_81.c` from `14` `int8` channels to **`30` `int8` channels padded to a single 32-byte AVX2 `__m256i` cache-line load** (`[131072][32]`, `4.05 MB` total): channels `0..13` keep the `104.6K`-teacher features, while channels `14..29` hold the `67,571 × 2,560` `Qwen3.5-4B` vocabulary embeddings Ridge-projected onto `A01..A16` in unigram buckets `0..65535` plus n-gram residuals in `65536..131071`:

| Pure-C99 Zero-VRAM Engine (`i7-4790K` Haswell CPU) | Footprint | Latency / Prompt | Throughput (`1` Core) | `LIMA-test` `16D` Mean *r* (`min..max`) | Within-1-Trit (`16D`) | `14`-Archetype Top-1 / Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| **`trit_router_16d.c`** *(raw UTF-8 pre-tokenizer)* | `4.05 MB` | **`7.47 µs`** | **`133,919 / s`** | **`0.7578`** (`0.652..0.874`) | **`98.94%`** *(`1.06%` flips)* | **`56.7%` / `86.0%`** |
| **`qwen4b_l10_w8a32.c` + `l10_16d_fused_head`** | `+737 KB` | `~300 ms` *(`+0.0 ms`)* | `3.33 / s` *(4T)* | **`0.9997`** *(`7.5e-6` fusion err)* | **`99.8%+`** | **`99.3%` / `100.0%`** |

---

## 4. Blind `16D` Audit of Zero-Corpus Synthesis & `NorthernStar v0.2`

Finally, we ran the fused C99 `16D` encoder across all saved zero-corpus synthesis dumps from our [NorthernStar benchmark]({% post_url 2026-12-20-northernstar-fixing-datavoyager-scifi-drift %})—a true **blind audit**, since every arm was generated before we knew the 10 tail axes in `ch[64..2559]` existed:

| Zero-Corpus Arm (`N = 96` vs. `LIMA-test` `N = 300`) | Full `16D` `W1` ↓ | `10` Unseen Tail Axes `W1` ↓ | `A10` Travel `W1` ↓ | `16×16` Corr MAE ↓ | `14`-Archetype Coverage ↑ | Archetype TVD ↓ |
|---|---:|---:|---:|---:|---:|---:|
| *Human `LIMA-train` 96-row floor* | *`0.245 σ`* | *`0.217 σ`* | *`0.362 σ`* | *`0.126`* | *`14 / 14`* | *`0.257`* |
| `unsteered_llm` (`T = 0.90`) | `0.478 σ` | `0.528 σ` | `0.652 σ` | `0.192` | `11 / 14` | `0.558` |
| `stock_voyager` (`56/96` stalled) | `0.687 σ` | `0.763 σ` | `1.083 σ` | `0.186` | `8 / 14` | `0.584` |
| `l10_only_no_bank` *(6D steering only, no DPP)* | `0.413 σ` | `0.427 σ` | `0.357 σ` | `0.193` | `11 / 14` | `0.354` |
| `northernstar v1` *(before skim fixes)* | `0.425 σ` | `0.406 σ` | `0.222 σ` | `0.147` | `12 / 14` | `0.278` |
| **`northernstar v2` *(6D + L19 DPP, blind on 10 tail axes)*** | **`0.309 σ`** | **`0.297 σ`** | **`0.206 σ`** | **`0.139`** | **`13 / 14`** | **`0.284`** |

Three things jump out of the `14`-archetype histograms (`logs/l10_16d_c99_and_synthesis_eval.json`):

1. **`unsteered_llm` put `42.7%` of all prompts into Archetype 13 (`multi_day_travel_itineraries`)** (`vs. 6.2%` in human LIMA), plus `19.8%` in `linux_cli_devops` and `16.7%` in `professional_emails`—**`79.2%` of its entire output collapsed into three archetypes**.
2. **`stock_voyager` erased `6` of the `14` human archetypes (`0.0%`)**, piling `48.3%` into `speculative_roleplay` (`30.4%`) and `constrained_poetry_twists` (`17.9%`).
3. **Layer-19 DPP rescued `9` of the `10` unsteered tail axes in `northernstar v2` (`0.297 σ`, `13 / 14` archetypes, `TVD = 0.284` vs. human `0.257`)—and exposed the exact `1 / 14` blind spot:** `l10_only_no_bank` stalled at `0.427 σ` on the 10 unsteered tail axes, whereas `northernstar v2`'s Layer-19 DPP repulsion pushed topics across almost all of them automatically. The lone missing archetype (`0.0%`) was **Archetype 4 (`pop_culture_parody_satire_and_canon_lore`, `+A07 -A05 +A04`)**—because our 6D explorer banned sci-fi/fantasy globally without an `+A07` coordinate to separate grounded cultural/literary satire (*George Carlin skits, Hamilton parodies, Tolkien/Star Wars canon*) from surrealist sci-fi drift.

**`NorthernStar v0.2.0`** makes the full-width `16D` profile (`lima_train_16d_full2560_profile.npz`), the `7.47 µs` `C99TritPreGate16D`, `14`-archetype TVD auditing, and full-`2,560`-channel custom-subspace SVD the out-of-the-box default (`northernstar generate --basis 16d`).
