---
layout: post
title: "Introducing FlintStone-4B: A 5-LoRA Synthetic Pre-Training Data Forge on One RTX 4090"
subtitle: "Reproducing PleiAs SYNTH's 6-axis query priors and stenographic reasoning on Qwen3.5-4B—and extending it with causal RLVR Q -> I -> A blueprint planning (94.16% GSM8K), live vLLM logprob entropy tags, and 1-token corpus triage."
date: 2026-12-27 03:20:00 +0000
tags: [flintstone, synth, pretraining, rlvr, grpo, qwen, vllm, release]
---

Earlier this week we released **[KeyStone-0.8B](https://logprobs.top/2026/12/introducing-keystone-08b-single-pass-verifiers/)** to turn multi-rubric verification into a single `1.96 GiB` forward pass, and used it on Christmas Eve to push [`Qwen3.5-0.8B` from `53.5%` to `67.6%` on GSM8K](https://logprobs.top/2026/12/all-i-wanted-for-xmas-was-to-touch-the-frontier/).

Today we're releasing the data-generation half of that stack: **FlintStone-4B**—an Apache-2.0 suite of **5 co-resident LoRA adapters** on [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) plus a standalone `vLLM` CLI that synthesizes, verifies, and publishes pre-training corpora end-to-end on a single `24 GiB` GPU.

Motivated by [PleiAs](https://huggingface.co/PleIAs)'s [***It's All Training***](https://arxiv.org/abs/2609.37891) ([**SYNTH**](https://huggingface.co/datasets/PleIAs/SYNTH) / [**BAGUETTOTRON**](https://huggingface.co/PleIAs/Baguettotron), NeurIPS 2026)—which collapses pre-, mid-, and post-training into one verified synthetic next-token stream—**FlintStone** reproduces SYNTH's 6-axis constraint-prior query generator (`80% positive / 10% negative / 5% absurd / 5% ambiguous` across 15 languages) and 7 stenographic task adapters, then extends them with **Causal RLVR `Q → I → A` Blueprint Planning (`94.16%` GSM8K)**, **20-domain frontier reasoning (`97.73%` `OpenFrontier-10K` QAG)**, **container-free standalone answering**, and **1-token Platt-calibrated corpus triage**.

> **Foundational Credit — PleiAs *It's All Training* (NeurIPS 2026):** FlintStone is an independent open-source (`Apache-2.0`) reproduction and `Q → I → A` RLVR extension of the synthetic pre-training auxiliary pipeline introduced in [***It's All Training*** (`arXiv:2609.37891`)](https://arxiv.org/abs/2609.37891), alongside the [**`PleIAs/SYNTH`**](https://huggingface.co/datasets/PleIAs/SYNTH) corpus (`CC-BY-4.0`) and the [**`PleIAs/Baguettotron`**](https://huggingface.co/PleIAs/Baguettotron) / [**`baguettotron-600m`**](https://huggingface.co/PleIAs/baguettotron-600m) / [**`Baguettotron-MoE`**](https://huggingface.co/PleIAs/Baguettotron-MoE) model suite.

- **Hugging Face Collection (5 LoRAs + Sample Corpus):** [huggingface.co/collections/essobi/flintstone-5-lora-synthetic-pre-training-data-forge](https://huggingface.co/collections/essobi/flintstone-5-lora-synthetic-pre-training-data-forge-6b30812b3195a1105bd601c2)
- **GitHub Repository & CLI (`Apache-2.0`):** [github.com/data2json/FlintStone](https://github.com/data2json/FlintStone)
- **End-to-End Sample Pre-Training Corpus (`CC-BY-4.0`):** [huggingface.co/datasets/essobi/FlintStone-Sample-Corpus](https://huggingface.co/datasets/essobi/FlintStone-Sample-Corpus)

---

## The 5-Adapter FlintStone-4B Scoreboard

Every FlintStone adapter targets `Qwen/Qwen3.5-4B`'s language-model projections (`self_attn`, `linear_attn` Gated DeltaNet, and `mlp`) with **zero tokenizer vocabulary modifications**, so stock `vLLM` (`--enable-lora --max-lora-rank 64 --language-model-only`) hot-swaps all 5 stages inside one engine process:

| Stage | Adapter Repo | Role | Rank | Size | Holdout Benchmark Highlights |
| :-: | :--- | :--- | :-: | :-: | :--- |
| **0** | [`FlintStone-4B-Query`](https://huggingface.co/essobi/FlintStone-4B-Query) | 6-axis SYNTH constraint-prior query generator (`80/10/5/5` grounding, 15 languages) | `r=32` | `233 MB` | **`55.83%`** 4-class strict holdout yield (**`5.0×`** on `ambiguous`, `60.0%` `negative`, `70.0%` `absurd`) |
| **1** | [`FlintStone-4B-Instruct`](https://huggingface.co/essobi/FlintStone-4B-Instruct) | Causal RLVR-GRPO blind blueprint planner (`(<TEXT>, Q) → I` & `Q → I`, `k-DPP`) | `r=64` | `233 MB` | **`94.16%`** GSM8K (`k-DPP k=3`); **`92.57%`** greedy `k=1` in **`475.6` CoT tokens** (`-37.1%` tokens) |
| **2A** | [`FlintStone-4B-Reasoning`](https://huggingface.co/essobi/FlintStone-4B-Reasoning) | 20-domain SYNTH + `OpenFrontier-10K` stenographic `<think>` + live logprob `⟨H≈X.X⟩` solver | `r=64` | `233 MB` | **`97.73%`** `OpenFrontier-10K` QAG (`86/88`); **`93.10%`** 1-stage GSM8K; **`77.86%`** 7-task SYNTH `hard_ok` |
| **2B** | [`FlintStone-4B-Answer`](https://huggingface.co/essobi/FlintStone-4B-Answer) | Container-free 15-language `<TEXT>`-grounded responder (`(<TEXT>, Q, I) → A`) | `r=32` | `117 MB` | **`95.83%`** verdict-gated `hard_ok` on 120-row 15-lang holdout; **`5×` lower** technical container leak |
| **3** | [`FlintStone-4B-Verdict`](https://huggingface.co/essobi/FlintStone-4B-Verdict) | 1-token Platt-calibrated `Yes`/`No` corpus quality & grounding filter | `r=16` | `117 MB` | **`0.8058` AUROC**, `0.0718` Brier, `0.0600` ECE (**`95.8–96.7%`** kept `hard_ok` at 20% abstention) |

---

## Three Mechanisms Under the Hood

### 1. Stock-Tokenizer Stenography + Live `vLLM` Shannon Entropy (`⟨H≈X.X⟩`)

Adding custom reasoning control tokens to a pretrained model's tokenizer forces an embedding and LM-head resize—which immediately breaks stock `vLLM` multi-LoRA serving because every adapter would need its own untied `modules_to_save` head.

Instead, `FlintStone-4B-Reasoning` encodes structured English reasoning trees inside `<think>...</think>` using single-codepoint Unicode operators already native to Qwen3.5's `248,320` vocabulary:

- **Tree & logical flow:** `├─`, `└─` (sub-step decomposition), `→` (derivation), `↺` (backtrack/refine), `∴` (final commitment before `</think>`)
- **Epistemic markers:** `●` (verified/certain), `◐` (partial/hedged), `○` (missing/unrecorded), `⚠` (false premise or cross-passage conflict)
- **Verification & live branch entropy:** `□` (to check), `⊡` (checked), `✓` (confirmed), and `⟨H≈X.X⟩`

Crucially, models left to free-generate `⟨H≈0.2⟩` text tokens will happily hallucinate plausible-looking numbers. During synthesis, FlintStone requests `logprobs=20` from `vLLM`, computes the **actual renormalized top-20 token Shannon entropy (in nats)** across every generated token, and splices the true empirical branch entropy `⟨H≈X.X⟩` directly onto each decision node (`├─`, `└─`, `↺`, `⚠`, `→`).

Across our 20-domain Stage-2 blend—7 SYNTH task adapters (`memorization`, 10-passage `<source N>` `rag`, 5-way `mcq`, `def solve():` `arithmetic`, `editing`, `creative_writing`, `conversation`) plus all 11 domains of [`essobi/OpenFrontier-10K`](https://huggingface.co/datasets/essobi/OpenFrontier-10K) (`kernel`, `terminal_code`, `cyber`, `ml_math`, `long_context` DAG BFS, `ai_research`, `ai_ml_research`, `engineering_swe`, `omniscience_cal`, `calibration_style`, `low_refusal_aligned`)—`FlintStone-4B-Reasoning` hit **`97.73%` (`86/88`)** reference QAG accuracy on the unseen `OpenFrontier-10K` holdout (up from `53.41%` on base `Qwen3.5-4B`) and compressed GSM8K CoT traces **`4.76×`** (`800.1 → 168.1` tokens at `86.96%` accuracy, or **`93.10%`** in full scratchpad mode with zero RL).

---

### 2. Causal RLVR on Blueprint `I`: `94.16%` on GSM8K in `37%` Fewer CoT Tokens

Rather than running expensive RLVR over 800-token reasoning traces, we asked a simpler question: **can we run GRPO exclusively on a 50-token intermediate plan `I` (`Q → I → A`), using the downstream deterministic outcome of `A` as the verifiable reward?**

In our Phase-4 training loop, `FlintStone-4B-Instruct` oversamples `M = 9` candidate English `self_instruction` blueprints per problem (`447` frontier-hard GSM8K + `OpenFrontier` `\boxed{}` items paired with `178` anchors), prunes them to `G = 6` structurally distinct plans via **Cholesky Greedy MAP `k-DPP`**, filters out any spoiler plan via a zero-LLM regex guard (blocking `\boxed{}`, code fences, solved `a op b = c` equations, and leaked gold scalars including sentence-final `72.` variants), and hands surviving plans to a **frozen, greedy (`T = 0.0`) `FlintStone-4B-Reasoning` solver**.

Because the solver is deterministic at `T = 0.0` and backprop only touches the `~51` tokens of `I` (anchored via `beta = 0.035` `k3` KL), **100% of within-group reward variance is pure causal credit for the blueprint**—completing 30 GRPO steps in ~25 minutes on a single RTX 4090 and lifting disjoint `val64` accuracy from `71.88% → 89.06%` (`+17.18 pts`) while shrinking blueprints by `41.6%` (`87.2 → 50.9` tokens).

On the full **1,319-question GSM8K `test` split**:

| Pipeline / Configuration (`Qwen/Qwen3.5-4B`) | Stage 1 (`I`) Sampling | Stage 2 (`A`) Sampling | GSM8K `test` Acc | `</think>` Closed | Mean CoT Tokens |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` (Frozen Base) | — | Greedy `T=0.0` | `89.39%` (`1,179`) | `79.23%` | `800.1` |
| Direct CoT RLVR Baseline | — | Greedy `T=0.0` | `90.07%` (`1,188`) | `89.61%` | `618.5` |
| Pre-RLVR `Q → I → A` (`v7` Planner) | Greedy `T=0.0` | Greedy `T=0.0` | `87.79%` (`1,158`) | `84.46%` | `604.4` |
| **FlintStone `Q → I → A` (Stochastic `k=1`)** | `T=0.7, top_p=0.80, pp=1.5` | `T=0.6, top_p=0.95, pp=0.0` | **`92.34%` (`1,218`)** | **`92.20%`** | **`482.7`** |
| **FlintStone `Q → I → A` (Greedy `k=1`)** | Greedy `T=0.0` | Greedy `T=0.0` | **`92.57%` (`1,221`)** | **`92.65%`** | **`475.6` (`-37.1%`)** |
| **FlintStone `Reasoning` (1-Stage `Q → A`)** | — | Greedy `T=0.0` | **`93.10%` (`1,228`)** | `86.28%` | `756.2` |
| **FlintStone `Q → I → A` (`k-DPP k=3` Maj Vote)** | `M=5 → k-DPP k=3` | Greedy `T=0.0` | **`94.16%` (`1,242`)** | **`93.25%`** | **`492.2`** |

**Bonus inference lesson from sweeping Qwen3.5's official sampling presets:** On Christmas Eve we showed `presence_penalty=1.5` breaks GRPO *training* importance ratios. Sweeping all four official Qwen3.5 sampling presets across `n = 1,319` GSM8K items at *inference* exposed a second trap: **`presence_penalty=1.5` works well on short JSON blueprints `I` and non-thinking answers (`91.74%` in `275.3` tokens), but costs `-3.6` to `-8.5` accuracy points on long `<think>` math derivations** (`90.22%` with `precise_coding` `pp=0.0` vs. `84.61%` with `thinking_general` `pp=1.5`) because a flat presence penalty actively taxes re-using digits, variable names, and operators across multi-step algebra. Pair **`I = instruct_general` (`pp=1.5`)** with **`A = precise_coding` (`T=0.6, pp=0.0`)** or greedy decoding.

---

### 3. Killing `"According to the Provided Text"` Without Shocking the Policy

Synthetic pre-training corpora distilled from `<TEXT>` passages suffer from a notorious tell: whenever a model abstains on a `negative` or `ambiguous` query, it blames `"the provided text"` or `"the passage"`—teaching the pre-trained student to hallucinate invisible documents in open-book chat.

When we audited our early `89.17%` `hard_ok` blind GRPO planner (`v6b_step30`) across 120 holdout rows, **87.5% (`35 / 40`)** of container-phrase leaks in the 4B answerer traced directly to priming inside `lora_instruct`—including `10 / 10` leaky `negative` rows. Yet `lora_instruct` emitted container nouns on `71.7%` of all rollouts, half of which the answerer ignored cleanly (`95.8%` `hard_ok`). Slapping a hard `R = 0.0` ban on instruction container nouns at step 1 would have wiped out three-quarters of valid rollouts.

Instead, we used a **tiered Step-4 survivor ladder** inside `hard_ok == 1` (`-0.08` for instruction container nouns, `-0.20` for answer container nouns, floored at `0.05` so any grounded pass still outranks a hallucination), paired with entity-scoped speech acts (`"State upfront in first person which queried metric you lack..."`), `k-DPP` token-0 `grounding_mode` counterfactual branching, and `FlintStone-4B-Answer` RPO-DPO—cutting technical `<TEXT>` container leaks **`5×` (`25.0% → 5.0%`)** while lifting 15-language Wikipedia verdict-gated `hard_ok` to **`95.83%`**.

---

## End-to-End Quick Start: Pull 5 LoRAs, Synthesize, and Publish to Hugging Face

The standalone [`FlintStone`](https://github.com/data2json/FlintStone) package ships with all 6-axis SYNTH priors, 7 SYNTH task templates, `k-DPP` + Platt calibration, shared-GPU VRAM auto-tuning, and a 24-domain starter seed bank so it runs out-of-the-box with zero external files:

```bash
git clone https://github.com/data2json/FlintStone.git
cd FlintStone
pip install -e ".[gpu]"

# Pulls all 5 essobi/FlintStone-4B-* LoRAs from Hugging Face Hub,
# runs all 3 tracks (synth_steno, grounded_qia, standalone_qia) in one vLLM engine,
# writes Zstandard Parquet + Dataset Card, and uploads to Hugging Face Datasets:
flintstone generate \
  --mode all \
  --num-records 48 \
  --out-dir ./runs/flintstone_corpus \
  --push-to-hub <your-hf-username>/my-flintstone-corpus
```

Or launch an OpenAI-compatible multi-LoRA `vLLM` server with all 5 adapters hot-mounted on `:8000`:

```bash
flintstone serve --port 8000
```

To verify the release end-to-end, we ran `flintstone generate --mode all --num-records 36 --push-to-hub essobi/FlintStone-Sample-Corpus` resolving every weight directly from Hugging Face Hub:

- **Published Dataset (`CC-BY-4.0`):** [`essobi/FlintStone-Sample-Corpus`](https://huggingface.co/datasets/essobi/FlintStone-Sample-Corpus) (`12 synth_steno` + `12 grounded_qia` + `12 standalone_qia`)
- **Container-Phrase-Free Rate:** **`100.0%`** (`0 / 36` leaks across English, Spanish, and Greek rows)
- **Stenographic & Live Entropy Telemetry:** `mean_steno_score = 0.8729`, `mean_token_entropy_nats = 0.4446` nats (`100%` stamped with empirical `⟨H≈X.X⟩` tags)
- **Stage-3 `FlintStone-4B-Verdict` Gate:** `mean_verdict_p_hard_ok = 0.9979`

All 5 model repositories, the CLI, and the sample corpus are live today under **Apache-2.0** / **CC-BY-4.0**.
