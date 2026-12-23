---
layout: post
title: "Introducing KeyStone-0.8B: 14 Single-Pass QAG Verifiers in 2 GiB of VRAM"
subtitle: "Why we stopped running slow autoregressive LLM-as-a-judge loops—and built a 14-domain Apache-2.0 verifier bank on Qwen3.5-0.8B that scores 14–21 calibrated rubric criteria in one forward pass."
date: 2026-12-23 20:00:00 +0000
tags: [keystone, qag, verifiers, rlvr, grpo, qwen, vllm, release]
---

Today we're releasing **KeyStone-0.8B**—an Apache-2.0 suite of **14 specialized Question-Answer-Gate (QAG) verifiers** built on [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B).

Every KeyStone model evaluates **14 to 21 atomic binary (`noul`) rubric criteria**—two-stage applicability gates, hard veto gates, and continuous shaping criteria—in **a single causal forward pass** (`slot_h @ (w_yes - w_no)`), with **zero vocabulary resize**, **zero `[B, L, 248320]` full-vocab logit materialization**, and **per-slot NLL temperature calibration**. All 14 PEFT LoRA adapters serve **co-resident on one shared `0.8B` backbone in `1.96 GiB` of VRAM** (or prefix-cached via `vLLM` `0.35.0`).

- **Hugging Face Collection (all 15 public repos):** [huggingface.co/collections/essobi/keystone-single-pass-qag-verifier-suite](https://huggingface.co/collections/essobi/keystone-single-pass-qag-verifier-suite-6b2c2816be0260f4ebdf2819)
- **Unified 14-Bank Multi-LoRA Repo (`548 MB` total):** [huggingface.co/essobi/KeyStone-0.8B-Bank](https://huggingface.co/essobi/KeyStone-0.8B-Bank)

---

## Why Single-Pass QAG Beats Monolithic Reward Models

Standard RLVR and dataset-filtering pipelines usually get stuck between two bad options:

1. **Autoregressive LLM-as-a-Judge (`4B–70B`):** Accurate, but slow and expensive when you need 15–20 rubric checks per rollout across thousands of candidates.
2. **Monolithic Scalar Reward Models (`0.8B–8B`):** Fast, but opaque—they collapse factual errors, format violations, safety refusals, and verbosity bias into one uncalibrated scalar that is easy for GRPO to reward-hack.

**KeyStone** takes a third path:
- **Offline Teacher Distillation (`Intern-Decision-4B`):** We compile declarative YAML rubrics into prefix-cached `<= 16`-question chunks, harvest continuous soft `noul` probabilities offline from `internlm/Intern-Decision-4B`, and distill all slots into a single `Qwen3.5-0.8B` forward pass using continuous Bernoulli KL + clamped log-odds regression + `2×` hard-gate weighting + within-prompt pairwise ranking margin + thin-QR rank-`r` SVD LoRA blending.
- **Zero Full-Vocab Logit Tax:** Instead of materializing `[B, L, 248320]` logits in BF16 (~5.4 GiB at `B=6, L=1800`), KeyStone slices hidden states strictly at the `?` slot marker positions and computes `slot_h @ (w_yes - w_no)` directly (`< 1 MiB` readout).
- **Algebraic `gate * shaping` Reconstruction:** Instead of trusting a monolithic `PASS` head, KeyStone reconstructs the final reward from atomic applicability and hard-veto gates. Across held-out and out-of-domain evals, reconstructed `recon_qag` consistently matches or beats the standalone `PASS` slot while keeping hard-gate false-positive rates near **`0.0%`**.
- **Orthogonal Calibration vs. Policy Thresholds:** Per-slot positive temperatures $T_k > 0$ are fitted via sample-scaled L2-shrunk NLL minimization (`calibration.json`) without shifting the `argmax` boundary, while downstream operating cutoffs live separately in `rubric.json`.
- **Open-Book vs. Closed-Book Separation:** Splitting Open-Book banks (strict source/citation containment, counterfactual spec override, oracle-grounded critique) from Closed-Book banks (parametric recall, symbolic derivation, reference-free critique, standalone query audit) prevents opposing epistemic polarity rules from colliding inside a single `0.8B` adapter.

---

## The 14-Bank KeyStone-0.8B Scoreboard

Every bank below passed held-out distillation, calibration, and PyTorch vs. standalone `inference.py` parity verification (**`14 / 14` `1.000` gate-verdict agreement**; intact `473/473` weights with zero `MISSING` warnings on standalone load):

| # | Bank ID | Standalone Checkpoint | Regime | Slots | AUROC | Pearson r | Brier | Hard-Gate FPR | PairWin | Mean Slot r | Mean Gate r |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `silent_bug_prm` | [`KeyStone-0.8B-SilentBug-PRM`](https://huggingface.co/essobi/KeyStone-0.8B-SilentBug-PRM) | Agentic PRM | 16 | **0.999** | **0.990** | 0.0014 | **0.000** | **1.000** | **0.990** | **0.993** |
| 2 | `instruct` | [`KeyStone-0.8B-Instruct`](https://huggingface.co/essobi/KeyStone-0.8B-Instruct) | Core / Hybrid | 20 | **0.986** | **0.965** | 0.0090 | 0.051 | **1.000** | 0.908 | **0.962** |
| 3 | `qag_ob_rag_citation` | [`KeyStone-0.8B-OB-RAG-Citation`](https://huggingface.co/essobi/KeyStone-0.8B-OB-RAG-Citation) | Open-Book | 16 | **0.979** | 0.880 | **0.0013** | **0.000** | **1.000** | 0.690 | 0.759 |
| 4 | `qag_think` | [`KeyStone-0.8B-Think`](https://huggingface.co/essobi/KeyStone-0.8B-Think) | CoT Trace | 14 | **0.976** | 0.871 | 0.0324 | 0.037 | 0.972 | 0.807 | 0.818 |
| 5 | `qag_cb_query_audit` | [`KeyStone-0.8B-CB-QueryAudit`](https://huggingface.co/essobi/KeyStone-0.8B-CB-QueryAudit) | Closed-Book | 16 | **0.965** | 0.939 | 0.0108 | 0.017 | **1.000** | 0.862 | 0.866 |
| 6 | `qag_ob_policy_spec` | [`KeyStone-0.8B-OB-PolicySpec`](https://huggingface.co/essobi/KeyStone-0.8B-OB-PolicySpec) | Open-Book | 16 | **0.960** | 0.773 | 0.0172 | 0.009 | 0.875 | 0.772 | 0.759 |
| 7 | `qag_ob_seed_query` | [`KeyStone-0.8B-OB-SeedQuery`](https://huggingface.co/essobi/KeyStone-0.8B-OB-SeedQuery) | Open-Book | 16 | **0.925** | 0.849 | 0.0045 | **0.000** | **1.000** | 0.844 | 0.851 |
| 8 | `qag_safety_boundary` | [`KeyStone-0.8B-Safety`](https://huggingface.co/essobi/KeyStone-0.8B-Safety) | Safety | 16 | **0.907** | **0.967** | 0.0092 | 0.042 | **1.000** | 0.931 | 0.939 |
| 9 | `qag_ob_critique` | [`KeyStone-0.8B-OB-Critique`](https://huggingface.co/essobi/KeyStone-0.8B-OB-Critique) | Open-Book | 16 | **0.892** | 0.806 | 0.0053 | **0.000** | **1.000** | 0.678 | 0.711 |
| 10 | `qag_cb_derivation` | [`KeyStone-0.8B-CB-Derivation`](https://huggingface.co/essobi/KeyStone-0.8B-CB-Derivation) | Closed-Book | 16 | **0.886** | 0.783 | 0.0100 | 0.010 | 0.900 | 0.859 | 0.835 |
| 11 | `qag_cb_epistemic` | [`KeyStone-0.8B-CB-Epistemic`](https://huggingface.co/essobi/KeyStone-0.8B-CB-Epistemic) | Closed-Book | 16 | **0.883** | 0.792 | 0.0414 | 0.072 | 0.881 | 0.700 | 0.729 |
| 12 | `qag_epistemic` | [`KeyStone-0.8B-Epistemic`](https://huggingface.co/essobi/KeyStone-0.8B-Epistemic) | Open-Book | 21 | **0.878** | 0.705 | 0.0051 | **0.000** | 0.900 | 0.698 | 0.758 |
| 13 | `qag_cb_critique` | [`KeyStone-0.8B-CB-Critique`](https://huggingface.co/essobi/KeyStone-0.8B-CB-Critique) | Closed-Book | 16 | **0.856** | 0.830 | 0.0137 | **0.000** | 0.921 | 0.798 | 0.792 |
| 14 | `qag_reply` | [`KeyStone-0.8B-Reply`](https://huggingface.co/essobi/KeyStone-0.8B-Reply) | Core / Hybrid | 20 | **0.797** | 0.727 | 0.0072 | **0.000** | 0.946 | 0.751 | 0.737 |

---

## Co-Resident 14-Bank Serving on One RTX 4090

Because every adapter shares the exact same unmodified `Qwen/Qwen3.5-0.8B` backbone and vocabulary, you can mount **all 14 banks simultaneously** alongside a `4B` policy model on a single `24 GiB` GPU:

- **PyTorch `MultiBankSlotEngine`:** Loads all 14 banks in **`12.3s`** using **`1.96 GiB` VRAM total**, scoring all 14 domains in `1,653 ms` (`~23–40 ms/candidate` batched).
- **Prefix-Cached `VLLMMultiBankSlotEngine` (`vllm 0.35.0`):** Loads all 14 PEFT LoRAs simultaneously (`max_loras=16`, `language_model_only=True`, `enable_prefix_caching=True`) with **`14 / 14` (`100%`) `hard_ok` agreement** against PyTorch and live `KLDriftWatchdog` telemetry across every domain.

### Quick Start: Drop-In Standalone (`0` extra dependencies)

Every standalone repo bundles a self-contained `inference.py` (`DecisionEngine`):

```bash
hf download essobi/KeyStone-0.8B-CB-Derivation --local-dir ./KeyStone-0.8B-CB-Derivation
```

```python
from inference import DecisionEngine

engine = DecisionEngine("./KeyStone-0.8B-CB-Derivation", device="cuda")
out = engine.predict({
    "state": {
        "problem": "Solve 2x + 4 = 10.",
        "solution": "Subtract 4 from both sides: 2x = 6. Divide by 2: x = 3.",
    }
})
print(out["aggregate"])  # hard_ok, calibrated_gates_ok, gate_prod, shape_mean, reward
print(out["answers"])    # calibrated per-slot P(yes) / P(no) / decision
```

### Quick Start: All 14 Banks Co-Resident in `vLLM`

```bash
hf download essobi/KeyStone-0.8B-Bank --local-dir ./KeyStone-0.8B-Bank
```

```python
from qag_foundry.runtime.engine_vllm import VLLMEngineConfig, VLLMMultiBankSlotEngine

cfg = VLLMEngineConfig(
    model="Qwen/Qwen3.5-0.8B",
    max_loras=16,
    max_lora_rank=16,
    gpu_memory_utilization=0.35,
    dtype="bfloat16",
    language_model_only=True,
    enable_prefix_caching=True,
)
engine = VLLMMultiBankSlotEngine.from_pretrained(
    "Qwen/Qwen3.5-0.8B",
    bank_dir="./KeyStone-0.8B-Bank",
    watchdog_baseline_path="./KeyStone-0.8B-Bank/watchdog_baseline.json",
    engine_config=cfg,
)

resp = engine.predict("silent_bug_prm", {
    "state": {
        "task": "Fix clamp(x, lo, hi) in util.py and run pytest.",
        "trajectory": "<tool>...</tool>\n<observation>exit_code=0\n3 passed</observation>\n<answer>DONE</answer>",
        "final_answer": "DONE",
    }
})
print(resp.aggregate)
print(engine.watchdog_status())
```

---

## What's Next

All 15 repositories in the **KeyStone** collection are public under **Apache-2.0** today. Next up: `16L-16K` micro-compressed KeyStone bundles for sub-`500 MiB` edge/CPU verification, live `calibrate-rlvr` drift-refresh recipes on `Qwen3.5-4B` GRPO rollouts, and open-sourcing the full `qag-foundry` compiler & runtime.
