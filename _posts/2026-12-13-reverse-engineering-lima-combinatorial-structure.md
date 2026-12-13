---
layout: post
title: "Reverse-Engineering LIMA's Combinatorial Structure"
date: 2026-12-13 00:01:00 +0000
tags: [datasets, lima, post-training, series]
---

*Part 1 of a 7-part series of field notes from an ongoing experiment directory on small-model post-training, residual-stream geometry, and bare-metal inference.*

---

Everyone who has worked on post-training knows the [LIMA](https://arxiv.org/abs/2305.11206) headline: **1,000 carefully curated examples** can beat models trained on millions. Fewer people stop to ask what the *joint distribution* of those 1,000 examples actually looks like.

Most summaries treat `GAIR/lima` as six scraped buckets—Stack Exchange STEM (200), Stack Exchange non-STEM (200), wikiHow (200), Reddit WritingPrompts (150), manual author prompts (200), and Natural Instructions (50)—plus 30 multi-turn dialogues and 13 safety examples. That tells you *where* the data came from, not *what* structural space it spans.

If you want to synthesize or sample a LIMA-faithful dataset without just re-scraping the same websites, you run straight into a combinatorial wall: even a modest 7-variable taxonomy of prompt and response properties has **5,832 cells** (`6 × 6 × 3 × 2 × 3 × 3 × 3`). With `N = 1,000` examples, a naive cross-product looks hopelessly sparse.

So we tested whether LIMA's 5,832-cell space is actually a dense tangle of arbitrary correlations—or whether it factorizes cleanly.

It factorizes. And along the way, comparing the scraped community split (`Comm_800`) against the human-authored split (`Auth_200`) exposed a glaring curation artifact that almost everyone mistakes for a real semantic law.

---

## The 7-Variable Space (and Testing All 21 Pairs)

We annotated the 1,000 single-turn LIMA examples (`Single_1000` = `Comm_800` + `Auth_200`) across 7 core structural/semantic variables plus an epistemic tail (`E`):

- **`D` (`domain`, 6 levels):** STEM/tech, humanities/culture, lifestyle/practical, creative/fiction, etc.
- **`T` (`task_intent`, 6 levels):** factual/analytical explanation, procedural how-to, creative generation, etc.
- **`S` (`speech_act`, 3 levels):** `interrogative_question` (`66.6%`), `imperative_directive` (`17.7%`), `declarative_or_scenario` (`15.7%`).
- **`W` (`world_frame`, 3 levels):** real-world, hypothetical/counterfactual, fictional.
- **`F` (`resp_struct`, 3 levels):** prose, structured list/steps, code/mixed.
- **`P` (`perspective`, 2 levels):** `first_person_situational` (`35.6%`) vs. `impersonal_general` (`64.4%`).
- **`L` (`resp_len`, 3 levels):** concise (`<1,200` chars), standard (`1,200–4,096` chars), longform (`>4,096` chars).
- **`E` (`epistemic`):** `94%` direct answerable + `6%` safety refusal / capability abstention / false-premise / assistant meta.

Then we ran χ² contingency tests across **all 21 pairs** of the 7 core variables—separately on `Comm_800` (community-scraped) and `Auth_200` (human-authored).

That split is the key move. In `Comm_800`, *almost every pair* looks wildly significant (`p < 1e-20`) because website identity confounds everything. In `Auth_200`, the noise disappears and the real structure snaps into focus:

| Variable Pair | `Comm_800` *p*-val (*V*) | `Auth_200` *p*-val (*V*) | `Single_1000` *p*-val (*V*) | Verified Role |
|---|---:|---:|---:|---|
| `task_intent × resp_struct` | `1.5e-243` (`0.852`) | **`<1e-12` (`0.694`)** | `8.7e-274` (`0.807`) | **Compatibility Law #4** |
| `domain × resp_struct` | `1.7e-98` (`0.552`) | **`<1e-12` (`0.592`)** | `4.7e-126` (`0.555`) | **Compatibility Law #4** |
| `domain × task_intent` | `1.4e-126` (`0.411`) | **`<1e-12` (`0.397`)** | `4.4e-154` (`0.402`) | **Compatibility Law #1** |
| `task_intent × world_frame` | `3.9e-157` (`0.690`) | **`5.4e-09` (`0.384`)** | `2.5e-168` (`0.638`) | **Compatibility Law #3** |
| `task_intent × speech_act` | `2.8e-112` (`0.588`) | **`6.4e-09` (`0.383`)** | `5.0e-109` (`0.518`) | **Compatibility Law #2** |
| `speech_act × resp_len` | `1.1e-53` (`0.398`) | **`0.665` (`0.077`)** | `1.8e-45` (`0.328`) | **Orthogonal** |
| `domain × resp_len` | `1.4e-29` (`0.318`) | **`0.610` (`0.143`)** | `8.4e-26` (`0.268`) | **Orthogonal** |
| `world_frame × resp_struct` | `2.0e-54` (`0.401`) | **`0.578` (`0.085`)** | `2.3e-49` (`0.342`) | **Orthogonal** |
| `perspective × resp_len` | `8.4e-27` (`0.387`) | **`0.403` (`0.095`)** | `3.4e-25` (`0.336`) | **Orthogonal** |
| `world_frame × resp_len` | `1.3e-34` (`0.321`) | **`0.335` (`0.107`)** | `3.3e-20` (`0.221`) | **Orthogonal** |
| `speech_act × resp_struct` | `1.4e-43` (`0.359`) | **`0.167` (`0.127`)** | `1.4e-35` (`0.291`) | **Orthogonal** |
| `domain × perspective` | `5.5e-27` (`0.408`) | **`0.100` (`0.215`)** | `3.4e-18` (`0.302`) | **Orthogonal** |
| `domain × world_frame` | `1.1e-20` (`0.272`) | **`0.064` (`0.209`)** | `6.3e-23` (`0.254`) | **Orthogonal** |
| `task_intent × perspective` | `1.1e-54` (`0.573`) | **`0.059` (`0.231`)** | `3.3e-44` (`0.462`) | **Orthogonal** |
| `speech_act × world_frame` | `8.1e-89` (`0.510`) | **`0.053` (`0.153`)** | `6.8e-68` (`0.400`) | **Orthogonal** |
| `speech_act × perspective` | `3.1e-04` (`0.142`) | `0.035` (`0.183`) | **`0.382` (`0.044`)** | **Exact Orthogonal (`Single_1000`)** |
| `task_intent × resp_len` | `4.0e-185` (`0.747`) | **`0.015` (`0.235`)** | `2.9e-180` (`0.659`) | **WikiHow cap artifact** |

Look at that table. Only **four** compatibility laws (spanning the five significant pairs above—Law #4 covers both `task_intent × resp_struct` and `domain × resp_struct`) survive in human-authored data, every single one anchored on `task_intent` (`T`) and `domain` (`D`). Everything else is independent.

---

## The Exact Factorization: 4 Compatibility Laws × 3 Independent Axes

Instead of a 5,832-parameter lookup table, LIMA's joint distribution factorizes into a tiny DAG:

```text
P(D, T, S, W, F, P, L, E)
  = [ P(D) · P(T | D) · P(S | T) · P(W | T) · P(F | T, D) ]   <-- 4 Compatibility Laws
  × [ P(P) · P(L) · P(E) ]                                    <-- 3 Independent Marginals
```

*(with one obvious boundary override: `L = concise` when `E` is a safety refusal, capability abstention, or assistant-meta response).*

How well does this factorized model reconstruct the actual empirical cell counts across all 35 three-way marginal tables and the full 5,832-cell 7-way tensor?

| Evaluation Split & Model | Full 7-Way Pearson *r* | Full 7-Way Cosine | Mean 3-Way *r* (35 tables) | Median 3-Way *r* | Mean 3-Way TV Dist |
|---|---:|---:|---:|---:|---:|
| **`Auth_200`** (strict orthogonal `P(P), P(L)`) | **0.7059** | **0.7105** | **0.9618** | **0.9650** | **0.112** *(noise floor)* |
| **`Single_1000`** (strict orthogonal `P(L)`) | 0.5780 | 0.5812 | 0.8799 | 0.8895 | 0.176 |
| **`Single_1000`** (adding WikiHow `P(L | T)`) | **0.8569** | **0.8577** | **0.9585** | **0.9949** | **0.095** |

On human-authored `Auth_200`, the strictly factorized model hits **`mean 3-way r = 0.9618`** (`median 0.9650`) and a total variation distance of **`0.112`**—right at the finite-sample noise floor for `N = 200`.

Even on the full `Single_1000` dataset, look at `Speech Act × Perspective` (`p = 0.382`, Cramér's `V = 0.044`):

| Speech Act \ Perspective | `first_person_situational` (`35.6%`) | `impersonal_general` (`64.4%`) | Row Sum |
|---|---:|---:|---:|
| `interrogative_question` (`66.6%`) | **247** *(indep: 237.1)* | **419** *(indep: 428.9)* | **666** |
| `imperative_directive` (`17.7%`) | **58** *(indep: 63.0)* | **119** *(indep: 114.0)* | **177** |
| `declarative_or_scenario` (`15.7%`) | **51** *(indep: 55.9)* | **106** *(indep: 101.1)* | **157** |
| **Col Sum** | **356** | **644** | **1,000** |

The observed counts sit within a few examples of exact outer-product independence.

---

## The Curation-Cap Artifact Everyone Mistakes for Signal

Notice the one place where `Single_1000` diverged from the strictly orthogonal model: `task_intent × resp_len` (`p = 4.0e-185`, `V = 0.747` in `Comm_800`).

If you only looked at `Single_1000`, you would conclude that procedural "how-to" tasks inherently require longform (`>4,096`-char) answers while technical Q&A is medium-length.

That is completely false. It is a **scraping filter artifact**:

- When the LIMA authors mined **Stack Exchange** (400 examples), they enforced a hard automatic filter: reject answers shorter than `1,200` chars or **longer than `4,096` chars** (`3 / 400` exceed `4,096c`).
- When they mined **wikiHow** (200 examples), they kept the full article body with **no upper character cap** (`163 / 200` exceed `4,096c`).

As a result, **162 of the 174 `>4,096`-char answers in `Single_1000` (`93.1%`)** come from a single cell: `procedural_howto` (`wikiHow`). Once you look at human-authored `Auth_200`, `resp_len` is completely decoupled from `domain` (`p = 0.61`), `speech_act` (`p = 0.66`), `perspective` (`p = 0.40`), and `world_frame` (`p = 0.33`).

Adding that single `P(L | T)` edge back into the model explains almost the entire gap between `Single_1000` and `Auth_200`—jumping full 7-way `r` from `0.5780` to **`0.8569`** and median 3-way `r` to **`0.9949`**.

---

## From 5,832 Cells to 368 Active Targets

Once you strip out the wikiHow length-cap artifact and enforce the 4 compatibility laws, the seemingly intractable 5,832-cell space collapses:

- **Total theoretical 7-way cells:** `5,832`
- **Active cells (`target_count ≥ 0.5` per `1,000`):** **`368` cells**, capturing **`840.7 / 1,000`** expected samples (with incompatible combinations getting exact weight `0`, and the remaining `159.3` spread across valid tail cells).
- **Clean orthogonal marginals across all 368 active cells:**
  - `perspective`: `36%` first-person situational / `64%` impersonal
  - `resp_len`: `30%` concise (`<1,200c`) / `50%` standard (`1,200–4,096c`) / `20%` longform (`>4,096c`)
  - `epistemic`: `94%` direct answerable / `6%` safety, abstention, false-premise, and meta tail

That gives us a clean, de-confounded combinatorial blueprint for *what* a LIMA-scale dataset should contain—without hardcoding Stack Exchange's `4,096`-char ceiling into our post-training distribution.

---

### Next in the Series

In **Part 2**, we take these exact same LIMA prompts and run them through `Qwen3.5-4B`'s Layer-10 residual stream. We'll see how our *own* first activation-space analysis fell for an even sneakier `wikiHow` mirage—a `1/W` short-prompt attention sink (`Ch 261`, `R² = 0.923`) masquerading as a "planning reasoning mode"—and how removing it reveals a single continuous 6D manifold we can steer directly with inverse-Jacobian control.
