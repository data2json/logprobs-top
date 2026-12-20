---
layout: post
title: "L10 Part 1: What Layer 10 Encodes, and Three Ways Length Fools You"
subtitle: "1,891 position-by-layer sweeps, 11 failed regexes, and a position-0 attention sink across five datasets."
date: 2026-12-20 05:25:00 +0000
tags: [l10, interpretability, lima, qwen, residual-stream]
---

In an [earlier field-notes digest]({% post_url 2026-12-13-layer10-attention-sink-mirage-and-manifold-steering %}), we summarized how a single channel at Layer 10 of `Qwen/Qwen3.5-4B` (`Ch 261`) mimicked a "procedural planning" cluster before turning out to be an inverse-length (`1/W`) attention sink. That short note skipped most of the actual experiments—and several wrong turns—that got us to Layer 10 in the first place.

This is Part 1 of a five-part deep dive into the full Layer-10 (`L10`) research corpus: how we searched `1,891` `(position, layer)` slices on `Qwen3.5-4B`, why raw early-layer residual states beat vocabulary-projected Jacobian-Lens concepts for prompt clustering, why hand-written regexes failed to replicate `11` of `12` neural channels, three separate ways prompt length fooled our regressions (plus an OLS design-matrix bug), and how those channels behave across `20,833` prompts spanning LIMA, UltraFeedback, GSM8K, Alpaca, and OpenThoughts.

- **Code, calibration matrices & raw logs:** [github.com/data2json/qwen-l10](https://github.com/data2json/qwen-l10/tree/blog-2026-12-20-part1)
- **Dataset (`1,330` LIMA 15D/6D/4D coordinates + `19,503` OOD projections):** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)

---

## 1. Why We Landed at Layer 10 (`1,891` Position × Layer Sweeps)

`Qwen/Qwen3.5-4B` has 32 layers (`d = 2560`) arranged in a `3:1` hybrid pattern: three recurrent Gated-DeltaNet blocks followed by one full-attention block. `layers[10]` sits at the top of the early structural trunk (`layers[0..10]`), right before the mid-network reasoning blocks (`layers[11..21]`) and upper readout blocks (`layers[22..31]`).

We did not start at Layer 10. We started at the top of the network (`L22–L30`) with the **Jacobian-Lens** (`unembed(J_l h_p)`), expecting vocabulary-space concept vectors to cluster prompts cleanly by domain and task.

They didn't. On a 40-prompt balanced probe across 8 categories, projecting the last prompt token through the lens grouped prompts by **trailing surface punctuation**: an ellipses cluster (`......`), a question-mark cluster (`?`), an interrogative-word cluster (`why / What / How`), and a `wikiHow` `Tips / Strategies` cluster. Running PCA directly on raw residual vectors (with no vocabulary projection) beat the 64D SVD concept vectors by more than `0.21` silhouette points:

| Representation (`Qwen3.5-4B`) | Slice | Dim | Items | Best Silhouette | Explained Var |
|---|---|---:|---:|---:|---:|
| Jacobian-Lens concept vectors + SVD | `mid × high (L22–30)` | 64 | 40 | `0.385` | `0.645` |
| Raw residual activations + PCA | `last × high (L22–30)` | 10 | 40 | `0.374` | `0.708` |
| Raw residual activations + PCA | `first × high (L22–30)` | 10 | 40 | `0.539` | `0.833` |
| Raw residual activations + PCA | `mid × high (L22–30)` | 5 | 40 | `0.603` | `0.442` |
| **Raw residual activations + PCA** | **`first × low (L0–10)`** | **5** | **170** | **`0.675`** | **`0.321`** |
| Raw residual activations + PCA | `first × mid (L11–21)` | 5 | 170 | `0.584` | `0.254` |
| Raw residual activations + PCA | `first × high (L22–30)` | 5 | 170 | `0.414` | `0.223` |

When we expanded to a 170-prompt `3 × 3` grid (`first / mid / last` position × `low L0–10 / mid L11–21 / high L22–30`), `first × low (L0–10)` won (`0.675`), while `first × high (L22–30)` came in dead last (`0.414`). By the upper layers, position 0 is already rotating toward next-token output prediction rather than summarizing prompt framing.

To see what was happening token by token across the full `GAIR/lima` training split (`N = 1,030` across 6 sources: `stackexchange` 400, `authors` 200, `wikihow` 200, `writingprompts` 150, `nlp` 50, `multi_turn` 30), we cached raw `2,560`-dim states for all tokens across 31 layers (`21.6 GB` on disk) and ran two sweeps (`scripts/position_layer_variance.py`, `logs/cache_inter_source.txt`, `logs/cache_controlled_1891.txt`):

1. **Inter-source variance across `36 positions × 31 layers` (`1,116` active cells):** For each `(position, layer)` pair, we measured what fraction of total activation variance (`BtwFrac`) is explained by the 6 source centroids.
2. **Raw `2,560`-dim KMeans purity across `61 positions × 31 layers` (`1,891` cells).**

The position curve in `logs/cache_inter_source.txt` was lopsided:

| Token Position | Surviving Prompts (`n`) | Sources Present | Mean `BtwFrac` (`L0–30`) | Top `PC1` Driver |
|---:|---:|---:|---:|---|
| **`0`** | `1,030` | `6` | **`0.227`** *(`0.294` at `L10`, `0.309` at `L15`)* | `wikihow` |
| **`1`** | `1,030` | `6` | **`0.173`** | `wikihow` |
| `2` | `1,030` | `6` | `0.061` | `wikihow` |
| `3` | `1,030` | `6` | `0.036` | `wikihow` |
| **`4`** | `1,030` | `6` | **`0.029`** | `wikihow` |
| `10` | `982` | `6` | `0.064` | `wikihow` |
| `30` | `806` | `5` *(0 `wikihow`)* | `0.031` | `authors` |
| `110` | `528` | `5` | `0.015` | `authors` |
| `210` | `200` | `3` | `0.026` | `nlp` |

Between-source variance drops **`7.8×` between token 0 (`0.227`) and token 4 (`0.029`)**. And the `1,891`-cell KMeans log exposed two separate measurement traps in raw per-position clustering:

- **Early-token prefix concentration:** At `Pos 1 × L11`, all `200 / 200` `wikiHow` prompts landed inside a single `213`-item cluster (`wikihow: 200, stackexchange: 8, authors: 5`) because almost every `wikiHow` title starts with `"How to ..."` and ends within `8–19` tokens. Past position 20, `wikiHow` disappears completely from the denominator.
- **Late-token survivorship bias:** The highest raw cluster purities in the entire `1,891`-cell grid showed up around `Pos 320 × L30` (`purity = 0.857`). That looked exciting until we checked `n`: only `56` long prompts in LIMA even reach token 320 (`48` from `nlp` Natural Instructions and `8` from `authors`), so predicting the majority source alone gives `48 / 56 = 85.7%`.

Mean-pooling across all prompt tokens at **`layers[10]`** solved the variable-length indexing problem while staying at the top of the `L0–10` structural trunk:

```python
# Attention-masked mean-pooled Layer-10 activation (d = 2560)
h10 = captured["h10"].to(torch.float32)              # [batch, seq_len, 2560]
mask = attention_mask.unsqueeze(-1).to(torch.float32)
mean_h10 = (h10 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
```

What we missed at the time was what averaging a huge `Pos 0` state (`BtwFrac = 0.294` at `L10`) over `T` tokens does when `T` varies from `8` to `400`.

---

## 2. Testing 15 Layer-10 Features Against Hand-Written Regexes

From the `(1,330, 2,560)` mean-pooled Layer-10 matrix (`1,030` train + `300` test), we assembled a 15-feature candidate taxonomy:

- **12 single Layer-10 channels:** `Ch 0` (`meta_prompt_length`), `Ch 2` (`domain_programming_technical`), `Ch 3` (`axis_quantitative_analytical`), `Ch 7` (`axis_formal_vs_personal`), `Ch 14` (`domain_health_safety`), `Ch 19` (`axis_inquiry_vs_creative`), `Ch 29` (`axis_creative_vs_instructional`), `Ch 46` (`axis_general_vs_specific`), `Ch 47` (`format_tech_howto`), `Ch 55` (`domain_lifestyle_domestic`), `Ch 59` (`axis_technical_vs_interpersonal`), and `Ch 261` (`format_procedural_instructional`).
- **2 PCA composites** over 6 creative/stylistic channels (`[39, 1538, 2472, 334, 1010, 17]`): `meta_query_complexity` and `axis_abstract_vs_practical`.
- **1 surface roleplay score** (`format_roleplay_framing`, sparse regex count over persona/constraint phrases such as `"act as"`, `"imagine you"`, `"in N words"`—nonzero on `54.0%` of `writingprompts`, `20.0%` of `authors`, `3.5%` of `stackexchange`, and `2.5%` of `wikihow`).

Before trusting single residual channels, we checked whether they were just expensive keyword detectors. We wrote multi-pattern regex batteries for the raw channels (`scripts/regex_validation.py`, `logs/regex_validation.json`) and compared each channel's top-quartile firing rate (`~25%` by P75 calibration) against regex match rates and Pearson `r`:

| Layer-10 Channel | Initial Label | Activation High% | Regex Match% | Pearson *r* | Source Agree |
|---:|---|---:|---:|---:|---:|
| **`Ch 261`** | `wikihow_procedural` (`format_procedural_instructional`) | `25.1%` | `24.6%` | **`+0.874`** | `2/4` |
| `Ch 2` | `code_technical` (`domain_programming_technical`) | `24.9%` | `40.4%` | `+0.376` | `3/4` |
| `Ch 3` | `math_science` (`axis_quantitative_analytical`) | `24.7%` | `4.0%` | `+0.313` | `2/4` |
| `Ch 47` | `direct_question` (`format_tech_howto`) | `24.8%` | `46.6%` | `+0.176` | `1/4` |
| `Ch 0` | `prompt_length` (`meta_prompt_length`) | `25.1%` | `10.9%` | `+0.148` | `3/4` |
| `Ch 14` | `safety_health` (`domain_health_safety`) | `25.2%` | `4.8%` | `+0.144` | `3/4` |
| `Ch 29` | `writing_prompts` (`axis_creative_vs_instructional`) | `25.1%` | `5.5%` | `+0.103` | `1/4` |
| `Ch 55` | `wikihow_lifestyle` (`domain_lifestyle_domestic`) | `24.9%` | `7.4%` | `+0.053` | `2/4` |
| `Ch 46` | `travel` (`axis_general_vs_specific`) | `25.2%` | `3.6%` | `-0.071` | `2/4` |
| `Ch 59` | `relationships` (`axis_technical_vs_interpersonal`) | `24.9%` | `9.4%` | `-0.143` | `2/4` |
| `Ch 19` | `how_to_format` (`axis_inquiry_vs_creative`) | `25.1%` | `28.8%` | `-0.214` | `1/4` |

`10` of the `11` tested raw channels failed regex replication (`r = -0.214` to `+0.376`):

- Keyword regexes were either far too narrow (`Ch 3`'s math/physics regex matched only `4.0%` of prompts, missing analytical prompts on quantum teleportation, discrete Fourier transforms, and architectural geometry that contained no explicit equation keywords) or far too broad (`Ch 47`'s trailing-`?` question check hit `46.6%` of LIMA).
- Several early human labels were outright wrong: `Ch 19` negatively correlated with `"how to"` (`r = -0.214`) because it actually separated factual/technical inquiry from fictional narrative; `Ch 46` (`r = -0.071` with travel keywords) measured broad vs. niche specificity.

Only **`Ch 261`** matched regex cleanly (`r = +0.874` against `^How to` / `^How do I`). At the time, we took that as confirmation that `Ch 261` was our best-validated feature. In reality, being easily replaced by a prefix check on 10-word titles was a warning sign.

---

## 3. Three Ways Prompt Length Fooled Us (Plus an OLS Bug)

Auditing the 15 features between August and November uncovered three distinct length confounds—two linear, one hyperbolic—and a classic regression bug.

### Fool #1: `Ch 17` ("Stylistic Complexity") Was `100%` Linear Length
Our initial thresholds on `Ch 17` (`[0.75, -0.15]`) came from inspecting extreme examples rather than empirical percentiles. Because `Ch 17`'s actual range on LIMA was `[-0.218, +1.252]` (`P25 = -0.081`, `P75 = +0.196`), those static cutoffs put `92.1%` of the dataset in `mid` and `1.3%` in `high`. Once recalibrated, `Ch 17` correlated with raw prompt length at `r = 0.732`—and its partial correlation after controlling linearly for prompt length dropped to **`0.000`**. We dropped `Ch 17` as a standalone channel.

### Fool #2: The Creative Channels (`[39, 1538, 2472, 334, 1010]`) & the OLS Dummy Trap
Taking `PC1` across the 5 creative channels explained `46.3%` of their variance, but correlated with prompt length at **`r = 0.629` (`p = 6.35e-106`)**: multi-paragraph technical prompts fired higher on "creativity" than short story prompts simply because they were longer.

Our first attempt to clean those channels regressed out *both* `prompt_len` and one-hot `source` indicators (`wikihow`, `writingprompts`, `stackexchange`, `authors`) before running PCA. That produced a broken score where `wikiHow` tied `WritingPrompts`—because OLS residuals `e = y - X(X^T X)^(-1) X^T y` satisfy `X^T e = 0` identically, zeroing out every true difference in source means by construction. Regressing out **only** `prompt_len` (`r = 0.0000` with length) while leaving source variation intact separated creative/speculative prompts (`writingprompts` mean `+0.105`, `stackexchange` `+0.061`) from concrete procedural ones (`wikihow` `-0.224`).

### Fool #3: Why Linear Length Checks Missed `Ch 261`—and the 5-Dataset `1/W` Curve
Even after fixing those two linear confounds, we kept `Ch 261` (`format_procedural_instructional`) for two months. It only correlated at `r = -0.294` (cosine) with `Ch 0` (`meta_prompt_length`), so linear length checks left most of its variance untouched.

Meanwhile, `Ch 261` dominated the geometry of the 15D space:
- In our `15 × 15` z-scored cosine audit (`scripts/orthogonality_audit.py`), only **6 of 105 pairs** exceeded `|cos| > 0.35`, and **`Ch 261` accounted for 4 of the 6** (`-0.535` with `meta_query_complexity`, `-0.509` with `domain_programming_technical`, `-0.502` with `axis_abstract_vs_practical`, `-0.376` with `axis_quantitative_analytical`).
- In nearest-centroid Voronoi partitioning on `LIMA-train`, `Ch 261` isolated `wikiHow` with **`93.5%` self-purity** (`inter/intra` distance ratios up to `1.34×`), leading us to write up a false "two-layer" theory claiming `wikiHow` occupied a discrete categorical planning axis outside a continuous content manifold.

The crack showed up when we ran an out-of-distribution test on **UltraFeedback** (`HuggingFaceH4/ultrafeedback_binarized`, `test_sft`, `N = 1,000`, `scripts/ood_generalization.py`):

| Dimension (`Qwen3.5-4B` Layer 10, `LIMA` vs. `UltraFeedback` `N = 1,000`) | KS *D* | Cohen's *d* | OOD Verdict |
|---|---:|---:|---|
| `axis_inquiry_vs_creative` (`Ch 19`) | `0.048` | `+0.017` | Stable |
| `axis_general_vs_specific` (`Ch 46`) | `0.074` | `+0.032` | Stable |
| `axis_abstract_vs_practical` (PCA) | `0.098` | `0.000` | Stable |
| `axis_creative_vs_instructional` (`Ch 29`) | `0.124` | `+0.227` | Stable |
| `meta_prompt_length` (`Ch 0`) | `0.140` | `+0.144` | Stable |
| `format_roleplay_framing` (regex) | `0.155` | `+0.319` | Moderate shift |
| `axis_technical_vs_interpersonal` (`Ch 59`) | `0.161` | `-0.303` | Moderate shift |
| `axis_formal_vs_personal` (`Ch 7`) | `0.175` | `-0.468` | Moderate shift |
| `format_tech_howto` (`Ch 47`) | `0.175` | `-0.439` | Moderate shift |
| `axis_quantitative_analytical` (`Ch 3`) | `0.194` | `+0.259` | Moderate shift |
| `meta_query_complexity` (PCA) | `0.259` | `+0.541` | Moderate shift |
| **`format_procedural_instructional` (`Ch 261`)** | **`0.359`** | **`-0.817`** | **Fails (`KS > 0.30`)** |

`11` of `12` tested dimensions passed `KS D < 0.30`. The lone failure was `Ch 261`, whose mean dropped in half from `2.088` on LIMA to `1.080` on UltraFeedback. And when we projected `18,473` additional prompts from **Alpaca**, **GSM8K**, and **OpenThoughts** (`ood_projections` config in [essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)), `Ch 261` varied by **`10.4×`** across datasets—monotonically tracking how short each dataset's prompts were:

| Dataset (`Qwen3.5-4B` Layer 10) | Prompts (`N`) | Prompt Length Regime | `Ch 2` (`prog_tech`) | `Ch 261` Mean | `meta_query_complexity` |
|---|---:|---|---:|---:|---:|
| **Alpaca** | `10,000` | Short single-sentence instructions | `+0.035` | **`+2.334`** | `+1.957` |
| **GAIR/LIMA (`train`)** | `1,030` | Mixed (`20%` `8–19`-token `wikiHow` titles) | `+0.097` | **`+2.088`** | `+1.651` |
| **UltraFeedback (`test_sft`)** | `1,000` | Medium multi-clause instructions | — | **`+1.080`** | — |
| **GSM8K (`train`)** | `7,473` | Multi-sentence grade-school math stories | `+0.141` | **`+0.715`** | `+1.561` |
| **OpenThoughts** | `1,000` | Long competitive math & coding specs | **`+0.625`** | **`+0.224`** | **`+3.446`** |

Notice the math mechanically linking Section 1 to that table. When a transformer concentrates a nearly constant attention-sink vector `h_{10,0}` on token 0 (`BtwFrac = 0.294` at `Pos 0 × L10`), the mean-pooled activation across `T` tokens is:

```text
mean_h10 = (1 / T) * h_{10, 0}  +  (1 / T) * sum_{t = 1}^{T - 1} h_{10, t}
```

The position-0 sink contributes **`O(1/T)`**—not `O(T)`—to the mean. A linear check against word count `W` gives `r(W) = -0.581` (`R² = 0.34`), missing nearly two-thirds of a hyperbolic `1/W` curve. Regressing all 15 features on the 4-term surface length basis `[1, W, log(1+W), 1/W]` (`scripts/build_orthogonal_axes.py`, fit strictly on `LIMA-train` `N = 1,030`) exposed `Ch 261` immediately:

| Layer-10 Feature | `r(W)` | `r(log W)` | `r(1/W)` | `r("How to")` | `R²_length` | Action |
|---|---:|---:|---:|---:|---:|---|
| **`format_procedural_instructional` (`Ch 261`)** | `-0.5806` | `-0.8716` | **`+0.9591`** | `+0.7166` | **`0.9234`** | **Drop** (`92.3%` `1/W` sink) |
| `meta_prompt_length` (`Ch 0`) | `+0.2731` | `+0.3612` | `-0.3853` | `-0.0722` | `0.1531` | **Drop** (track `W` explicitly) |
| `meta_query_complexity` (PCA) | `+0.3366` | `+0.4831` | `-0.5333` | `-0.5597` | `0.2856` | Residualize & keep |
| `domain_programming_technical` (`Ch 2`) | `+0.3156` | `+0.4864` | `-0.4785` | `-0.3432` | `0.2752` | Residualize & keep |
| `axis_abstract_vs_practical` (PCA) | `+0.2421` | `+0.4214` | `-0.5086` | `-0.3981` | `0.2630` | Residualize & keep |
| Remaining 10 semantic dims | `-0.27..+0.13` | `-0.32..+0.17` | `-0.18..+0.34` | `-0.27..+0.30` | `0.0085–0.1237` | Residualize & keep |

`92.34%` of `Ch 261`'s variance on LIMA is explained by prompt length alone (`r(1/W) = +0.9591`).

---

## 4. Deconfounded 6D & 4D Varimax Coordinates (and Locked-Out `LIMA-test` Poles)

Once we residualize `[1, W, log(1+W), 1/W]` out of the 13 semantic features on `LIMA-train` and drop `Ch 0` and `Ch 261`, `wikiHow`'s `93.5%` Voronoi island disappears (`93.5% -> 61.0%` in clean 13D, `52.0%` in 6D, `43.5%` in 4D, with every inter/intra-source centroid distance ratio `< 1.0`).

To turn those 13 correlated, length-free residuals into orthogonal coordinates without leaking test statistics, `scripts/build_orthogonal_axes.py` fits eigendecomposition and whitened Varimax rotation strictly on `LIMA-train` (`N = 1,030`) and projects locked-out `LIMA-test` (`N = 300`):

```python
# 1. Fit [1, W, log(1+W), 1/W] OLS strictly on LIMA-train (N = 1,030)
Z_len_tr = np.column_stack([np.ones(N_tr), w_tr, np.log1p(w_tr), 1.0 / np.maximum(w_tr, 1.0)])
beta_len, *_ = np.linalg.lstsq(Z_len_tr, Xz_tr, rcond=None)

# 2. Residualize train & locked-out test, drop Ch 0 & Ch 261, re-standardize on train
S_tr = (Xz_tr - Z_len_tr @ beta_len)[:, keep_idx]
S_te = (Xz_te - Z_len_te @ beta_len)[:, keep_idx]
Sz_tr = (S_tr - S_tr.mean(0)) / (S_tr.std(0) + 1e-12)
Sz_te = (S_te - S_tr.mean(0)) / (S_tr.std(0) + 1e-12)

# 3. Whitened PCA (top K Kaiser eigenvalues > 1.0) + orthogonal Varimax rotation R
loadings_rot, R = varimax(evecs[:, :k] * np.sqrt(evals[:k]))
W_scores = (evecs[:, :k] / np.sqrt(evals[:k])) @ R   # Cov(Sz_tr @ W_scores) == I_k
z_tr, z_te = Sz_tr @ W_scores, Sz_te @ W_scores
```

That produces two nested coordinate systems stored in `data/orthogonal_axes_transform.json`:

1. **Canonical 6D Basis (`K = 6`):** All 6 eigenvalues exceed the Kaiser `1.0` threshold (`1.96, 1.82, 1.65, 1.47, 1.10, 1.05`), explaining **`69.48%`** of clean 13D variance (`10.4%–13.6%` per axis), with exact `I_6` covariance on train (`max |r| = 0.0000`) and **`max |r| = 0.1445`** on locked-out `LIMA-test` (`N = 300`).
2. **Compact 4D Basis (`K = 4`):** Explains **`52.99%`** of clean variance (`max |r| = 0.1169` on `LIMA-test`) and populates **`81 / 81` (`100.0%`)** of its `3^4` ternary `Low / Mid / High` (`P25 / P75`) cells in train—with **`300 / 300` (`100.0%`)** of unseen `LIMA-test` prompts landing inside populated cells. (Parts 3–5 use this 81-cell lattice for zero-VRAM routing.)

Inspecting the **unfiltered extreme poles on locked-out `LIMA-test` (`N = 300`)** shows both what the 6D coordinate system gets right on unseen prompts and one edge case worth flagging:

| 6D Orthogonal Axis (`Var%`) | Lowest Unseen `LIMA-test` Prompt (`z` score, `W`) | Highest Unseen `LIMA-test` Prompt (`z` score, `W`) |
|---|---|---|
| **`z1` `imaginative_vs_practical`** (`13.6%`) | `-2.54` (`W=10`): *"How to best apply snow chains to my Honda CR-V?"* | `+3.32` (`W=18`): *"Imagine you are a time traveler from the year 3000..."* *(and `+3.70` at `W=2`: *"Does P=NP?"* — see note)* |
| **`z2` `code_solving_vs_humanities_lore`** (`12.6%`) | `-2.80` (`W=9`): *"What flavours would go well with sweet potato gnocchi?"* | `+3.01` (`W=13`): *"Solve for x in the equation 3x + 10 = 5(x - 2)."* |
| **`z3` `algorithmic_vs_interpersonal`** (`11.3%`) | `-2.38` (`W=22`): *"My sister's landlord is raising her rent because she has now become disabled..."* | `+2.48` (`W=12`): *"Write a program to find the nth Fibonacci number using dynamic programming."* |
| **`z4` `everyday_personal_vs_institutional_rules`** (`11.0%`) | `-2.49` (`W=5`): *"Why did Apollo 13 fail?"* / `-2.45` (`W=24`): *"Can a company ask you to leave..."* | `+3.11` (`W=6`): *"what color goes best with teal?"* |
| **`z5` `phenomena_curiosity_vs_document_drafting`** (`10.6%`) | `-2.86` (`W=6`): *"Plan a three-day trip to Seattle"* / `-2.84` (`W=23`): *"Use an appropriate format to structure a formal letter of recommendation..."* | `+2.93` (`W=10`): *"Why do most plastics turn white when you bend them?"* |
| **`z6` `formal_math_verification_vs_informal_howto`** (`10.4%`) | `-2.15` (`W=11`): *"What's the best way to learn how to make latte art?"* | `+5.71` (`W=5`): *"Does Crimea belong to Russia?"* / `+4.15` (`W=8`): *"Who was the president in France in 1250?"* |

Two honest observations from those unseen test tails:
1. **`z1` has a 2-word `1/W` leverage outlier:** The single highest `z1` score on `LIMA-test` isn't a story prompt—it is `"Does P=NP?"` (`W = 2`, `z1 = +3.70`), sitting just above `"Imagine you are a time traveler from the year 3000..."` (`W = 18`, `z1 = +3.32`). At `W = 2`, `1/W = 0.50` sits at the extreme leverage boundary of the `[1, W, log(1+W), 1/W]` OLS fit while `axis_abstract_vs_practical` also loads `+0.72` on `z1`. In Part 2 we'll see `z1` is also the one axis that resists linear residual steering during generation.
2. **`z6`'s positive pole captures crisp binary/factual verification as well as formal math:** Alongside geometry problems (`"If a square has a diagonal of length 10, what is its area?"`, `+4.01`), `z6` fires strongly on short binary or false-premise verification questions (`"Who was the president in France in 1250?"`, `+4.15`), matching the Natural Instructions (`nlp`, train mean `+1.09`) verification tasks in LIMA.

---

## Next in the Series

Finding six orthogonal directions in `R^2560` does not prove the model *uses* them causally—or that steering along one leaves the other five alone during autoregressive decoding.

In **[Part 2]({% post_url 2026-12-20-l10-part-2-causal-steering-and-cross-talk %})**, we truncate `Qwen3.5-4B` to an 11-layer early-exit encoder (`r > 0.9993` parity), lift `z1..z6` into a symmetric Löwdin steering basis `U_sem`, test why steering Layer 10 fails to move output verbosity (`<3%` word shift), measure the asymmetric `6 × 6` generative cross-talk Jacobian, and compare closed-loop inverse-Jacobian synthesis (`2,000` examples) against discrete MILP-balanced `j2` conditioning.
