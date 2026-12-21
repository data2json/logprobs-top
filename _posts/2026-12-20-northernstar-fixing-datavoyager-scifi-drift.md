---
layout: post
title: "NorthernStar: Stopping DataVOYAGER's Sci-Fi Drift with Layer-10 Coordinates"
subtitle: "Matching LIMA's 9D manifold to the finite-sample noise floor (W1 = 0.326) while cutting nearest-neighbor collisions from 98% to 16.7%."
date: 2026-12-20 07:10:00 +0000
tags: [northernstar, datavoyager, l10, dpp, synthetic-data, qwen]
---

Earlier we put up [DataVOYAGER](https://github.com/data2json/DataVOYAGER)—a reproduction of training-free dataset generation with Determinantal Point Processes (DPP), Schur-complement marginal-gain filtering, and textual gradients—and just wrapped a [five-part series on Layer-10 prompt geometry]({% post_url 2026-12-20-l10-part-1-what-layer-10-encodes %}).

When we tried using each system on its own to synthesize prompts from `Qwen/Qwen3.5-4B` **with zero external topic corpus** (no scraped `no_robots` topic sparks), they failed in exact opposite ways. Combining them into **[NorthernStar](https://github.com/data2json/NorthernStar/tree/blog-2026-12-20)** fixed both—after one round of row-by-row debugging caught three subtle bugs that aggregate scores almost hid.

- **Code, CLI & 4-arm benchmark dumps:** [github.com/data2json/NorthernStar](https://github.com/data2json/NorthernStar/tree/blog-2026-12-20)

---

## 1. Two Opposite Ways Zero-Corpus Synthesis Rots

Ask an unsteered `Qwen/Qwen3.5-4B` (`T = 0.90`) for `96` diverse user prompts (`unsteered_llm`), and it immediately collapses onto high-prior chatbot clichés: **`24 / 96` (`25.0%`)** ask for a Python script, **`15 / 96` (`15.6%`)** ask for a travel itinerary (**`7 / 96` are literally 3-day trips to Kyoto**), and **`97.9%`** collide with a near-neighbor at `cos > 0.78` in Layer-19 representation space.

Run stock unbounded **DataVOYAGER** (`stock_voyager`: `0.7 * RBF + 0.3 * Jaccard` kernel, `k`-DPP anchor set, Schur-complement threshold `K_ww - K_wA K_A^(-1) K_Aw >= τ`, and prose textual gradients telling explorers why candidates were rejected), and it escapes Python and Kyoto—by **drifting straight off the human prompt manifold into 37-word surrealist sci-fi**:

- *"Draft a diplomatic treaty as a quantum entanglement negotiator outlining how two distant atoms, linked by orbital spin entanglement..."* (`37` words)
- *"Simulate a diplomatic negotiation between two warring species of bioluminescent fungi who communicate exclusively through rhythmic chlorophyll pulses..."* (`36` words)
- *"Construct a step-by-step guide for assembling a functional artificial god made entirely of scrap metal and discarded electronic waste."* (`19` words)

Why does unbounded DPP + prose textual gradients do that? Because maximizing determinant volume has **no target density prior**. When an LLM is told *"your rejected prompts were too close to existing anchors, push into uncovered space,"* its easiest escape hatch is bolting sci-fi nouns and extra clauses onto everything (`z1_imaginative` mean jumps from LIMA's `-0.179` to `+0.908`, `53.6%` exceed `35` words vs. LIMA's `13.0%`, and acceptance stalls at **`56 / 96` prompts after `1,104` rollouts and `474.5 s`** because all 4 explorers crowd into the same surrealist corner).

Conversely, running pure **Layer-10 inverse-Jacobian steering** ([Part 2]({% post_url 2026-12-20-l10-part-2-causal-steering-and-cross-talk %})) with zero external topic bank (`l10_only_no_bank`) locks onto LIMA's macro length and manifold (`9D W1 = 0.392 σ`, median `13.0` words), but narrows vocabulary (`648` unique content stems, `85.4%` nearest-neighbor collisions).

---

## 2. Pairing Layer-10 Coordinates with DPP Repulsion (`-8 GB` VRAM)

**NorthernStar** uses Layer 10 to enforce the macro *measure* (target distribution + word-length profile) and DataVOYAGER's Schur complement to enforce micro *topical* spread—on a **single `Qwen/Qwen3.5-4B` backbone (`~7.8 GB` BF16)**:

1. **Zero extra embedding model:** Stock DataVOYAGER loads a separate `Qwen3-Embedding-4B` (`~8 GB` VRAM) just to build its RBF matrix. NorthernStar runs one truncated 20-layer pass (`layers[0..19]`): `layers[10]` yields the length-deconfounded `z1..z6` coordinates, and `layers[19]` unit-normalized mean states (the same hidden states used for dense retrieval in [SGF Part 4]({% post_url 2026-12-15-semantic-gravity-fields-dense-retrieval-past-native-length %})) feed VOYAGER's `0.7 * RBF + 0.3 * Jaccard` kernel directly.
2. **Coordinate-residual (`Δz`) textual gradients:** Instead of asking the refiner to guess in prose why candidates failed `τ`, NorthernStar passes the measured Layer-10 residual `Δz = z_target - z_obs` plus over-used vocabulary bans, split into separate personal/first-person (`z4 > 0.10`) and institutional/technical (`z4 <= 0.10`) single-use spark pools.
3. **`4.1 µs` C99 pre-gate + sequential within-wave DPP:** `c99/trit_router_81.c` ([Part 3]({% post_url 2026-12-20-l10-part-3-four-microsecond-router %})) drops opposite-pole `Low ↔ High` misfires on CPU before GPU encoding, and Hungarian matches are gated *sequentially* in ascending cost order against live-updated `K_A^(-1)` and rare-stem sets:

```python
# Live within-wave DPP Schur-complement + rare-stem gate across sorted Hungarian matches
for r_i, c_j in sorted(zip(row_ind, col_ind), key=lambda rc: float(cost[rc[0], rc[1]])):
    max_cos = float(np.max(acc_embs19 @ cand_emb)) if acc_embs19 else 0.0
    stem_clash = any(len(cand_stems & prev_s) >= 2 for prev_s in acc_stem_sets)
    k_wA = kernel.cross_vector(anchor_samples, anchor_embs19, cand_txt, cand_emb)
    if max_cos <= 0.755 and not stem_clash and schur_marginal_gain(K_A_inv, k_wA) >= tau:
        accept_and_update_dpp_anchors(cand_txt, cand_emb)
```

---

## 3. What Broke in `v1` on a Manual Skim—and the Frozen `LIMA-test` Scoreboard

All synthesis arms were calibrated strictly on `LIMA-train` (`N = 1,030`) and evaluated against locked-out **`LIMA-test` (`N = 300`)** alongside a random 96-row human `LIMA-train` draw (the finite-sample `N = 96` noise floor):

| Arm (`N = 96`, `0` external topic seeds) | Wall Time | 9D `W1` ↓ | 6D Sem `W1` ↓ | `z4` `W1` ↓ | `9×9` Corr MAE ↓ | Median Words | Within-Quad DPP LogDet ↑ | NN Collision (`cos > 0.78`) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Human `LIMA-train` 96-row floor* | — | *`0.312 σ`* | *`0.286 σ`* | *`0.483 σ`* | *`0.109`* | *`15.0`* | *`-0.3608`* | *`65.6%`* |
| `unsteered_llm` (`T = 0.90`) | `17.3 s` | `0.640 σ` | `0.451 σ` | `0.504 σ` | `0.224` | `29.0` | `-0.6027` | `97.9%` |
| `stock_voyager` (`56/96` stalled) | `474.5 s` | `0.968 σ` | `0.891 σ` | `0.948 σ` | `0.144` | `37.0` | `-0.5152` | `100.0%` |
| `l10_only_no_bank` | `65.1 s` | `0.392 σ` | `0.412 σ` | `0.422 σ` | `0.129` | `13.0` | `-0.4603` | `85.4%` |
| `northernstar v1` *(before skim fixes)* | `76.5 s` | `0.393 σ` | `0.366 σ` | `0.922 σ` | `0.121` | `12.0` | `-0.3971` | `43.8%` |
| **`northernstar v2` *(after skim fixes)*** | **`254.0 s`** | **`0.326 σ`** | **`0.318 σ`** | **`0.396 σ`** | **`0.097`** | **`13.0`** | **`-0.3184`** | **`16.7%`** |

`v1` looked strong on summary metrics (`6D W1 = 0.366 σ`, collisions halved to `43.8%`), but reading all 96 rows exposed three concrete bugs:

1. **Few-shot echoing & same-wave cousins:** `v1`'s textual-gradient prompt contained four illustrative topic examples (`"PostgreSQL deadlock vacuum tuning"`, `"municipal zoning variance"`), and 40 rollouts in a wave shared 6 sparks while checking DPP only *between* waves—letting 3 PostgreSQL-vacuum and 2 lubrication-viscosity cousins slip through in the same batch. Removing all topic examples, issuing single-use sparks, and updating DPP anchors *sequentially inside each wave* cut collisions from `43.8%` → **`16.7%`** (zero topic nouns repeat more than 4 times across all 96 rows).
2. **Institutional skew on `z4` (`0.922 σ` → `0.396 σ`):** Asking generically for *"real-world micro-topic domains"* skewed toward enterprise/factory subjects. Splitting explorer pools by `z4`'s sign restored everyday first-person household, parenting, dog-training, and interpersonal questions.
3. **Ultra-short poetic fragments:** Tightening `<= 10`-word slots to require an explicit question or request signal eliminated stray fragments while keeping authentic 5-word queries (*"How to fold clothes neatly?"*, *"how to sue for discrimination"*, *"How can I reduce aerodynamic drag?"*).

In `v2`, `9D W1` (`0.326 σ`) sits within **`0.014 σ` of actual human `LIMA-train` draws (`0.312 σ`)**, `9×9` correlation MAE hits **`0.097`** (human floor `0.109`), and within-quadrant DPP volume (`-0.3184`) exceeds both every synthetic baseline and raw human LIMA (`-0.3608`, where `wikiHow` titles clump).

---

## 4. Running NorthernStar on Any Custom Seed Set

`NorthernStar` is packaged as a standalone CLI (`pip install -e .`) that fits **either** the pre-calibrated 6D L10 basis or a brand-new `K`-axis length-deconfounded Layer-10 Varimax + Löwdin subspace from any `50–1,000+` seed prompts:

```bash
# Fit a length-deconfounded Layer-10 manifold + Lowdin steering profile to your own seeds
northernstar fit --seeds my_seeds.jsonl --mode custom-subspace --axes 5 -o my_profile.npz

# Synthesize 500 de-duplicated prompts (+ optional cell-routed completions) and audit W1 + DPP
northernstar generate --profile my_profile.npz --n 500 --with-completions -o synth.jsonl
northernstar audit --candidates synth.jsonl --profile my_profile.npz
```

*(Follow-up: in [Variance-Sorted Residuals and the 16D Layer-10 Prompt Atlas]({% post_url 2026-12-21-variance-sorted-residuals-and-16d-l10-prompt-atlas %}), we audit all `2,560` channels of Layer 10 on CPU, uncover `10` additional orthogonal axes in `ch[64..2559]` that triple held-out `LIMA-test` variance coverage, and fold them into a `7.5 µs` C99 pre-gate and `NorthernStar v0.2.0`.)*
