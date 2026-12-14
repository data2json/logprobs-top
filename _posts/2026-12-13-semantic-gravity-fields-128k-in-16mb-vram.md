---
layout: post
title: "128K Context in 16.6 MB of VRAM: Clean-Room Semantic Gravity Fields on Qwen3.5-0.8B"
date: 2026-12-13 20:55:00 +0000
tags: [sgf, kv-cache, long-context, qwen, triton, inference]
---

We built a clean-room PyTorch implementation of **Semantic Gravity Fields (SGF)** ([github.com/data2json/sgf](https://github.com/data2json/sgf/tree/blog-2026-12-13)) — based on Curtis Siemens's [*Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*](https://arxiv.org/abs/2612.17084v1) — and ran it on an **unmodified `Qwen/Qwen3.5-0.8B`** on a single RTX 4090 with `flash-linear-attention` Triton kernels.

**What "clean-room" means here:** The paper specifies the resident tier layout, pre-RoPE centroid algebra, bounded frame mapper, and shared-weight KV rehydration protocol, while withholding exact slot budgets, the pairwise merge-cost function, the orbital write gate, and the recall scorer. Our slot budgets (`S = 1,024`) were derived from the paper's reported frame/byte tables, and the merge cost, surprisal gate, and two-stage recall scorer are our own clean-room approximations. These numbers validate our clean-room implementation rather than reproducing the paper's exact method.

The headline numbers on `Qwen/Qwen3.5-0.8B`:

- **Resident KV cache footprint:** **`16.63 MB`** total across all 6 global full-attention layers.
- **128K streaming flat-VRAM test (`test_flat_vram.py`, orbital off, 131,072 tokens):** Passed the `±0.5 MB` plateau assertion from 8K to 128K tokens with finite logits and non-looping greedy continuation.
- **128K chat-template + Instruct sampling run (`scripts/eval_chat_template.py`, `seed=42`, 5 synthetic probes, `n = 1` each):** `128,012` tokens before probes (`128,040–128,148` during probes), **`0.000 MB`** VRAM drift (11K → 128K), **`192.9 KB`** SQLite WAL, **5/5** orbital recall hits, and **4/5** exact clean answers (zero looping, clean `<|im_end|>`).
- **Automated end-to-end suite (`tests/test_end_to_end_niah.py`, raw completion + greedy, 4 probes, `n = 1` each):** **`0.006 MB`** VRAM drift (after first filler block → end of stream) at both ~28K (28,177–28,283 tokens) and ~112K (112,140–112,230 tokens), **4/4** orbital recall hits, and **3/4** substring answer matches. *(Each drift baseline above is from a separate run.)*
- **Zero prompt injection, zero fine-tuning, zero external embedding models, zero vector DBs.**

---

## 1. Why `Qwen3.5` + SGF Is a Natural Match

`Qwen/Qwen3.5-0.8B` is a hybrid architecture: 24 layers alternating 3 **Gated DeltaNet** (`linear_attention`) layers with 1 global **`full_attention`** layer (`[3, 7, 11, 15, 19, 23]`, `num_key_value_heads = 2`, `head_dim = 256`, `partial_rotary_factor = 0.25`).

The 18 Gated DeltaNet layers already have fixed-size recurrent/conv states. Only the 6 global full-attention layers grow linearly with sequence length. By subclassing `transformers`' `DynamicCache`, `SGFCache` leaves all 18 linear-attention layers untouched on their native fixed-size buffers and attaches a pre-allocated `SGFFieldLayer` **only** to those 6 global layers.

Each global layer gets a fixed canonical frame of **`S = 1,024` non-anchor slots per KV head**:

| Tier | Budget | Role |
|---|---:|---|
| **Anchor (`A`)** | `len(sys_prompt)` | Exact leading system prefix; never merged or evicted |
| **Gist Wells (`N_wells`)** | `384` | Pre-RoPE mass-weighted centroids representing compressed global history |
| **Recalled Pool (`R_max`)** | `192` | Turn-ephemeral rehydrated KV blocks placed immediately behind `bridge` |
| **Bridge (`B`)** | `64` | Tokens shifted out of `window` awaiting optional sink-filtering and batch absorption |
| **Window (`W`)** | `384` | Most recent contiguous exact tokens |

*(Note: sink filtering is implemented and unit-tested in `field.py`, but `enable_sink_filter=False` was used in all live `Qwen/Qwen3.5-0.8B` model runs.)*

---

## 2. Resident Field: Pre-Allocated GPU Geometry

Every buffer in `SGFFieldLayer` is pre-allocated once at init (`kappa`, `nu`, `mass`, `pos`, `attn_ema`, `monopoly_steps`, `topic_id`, `codebook`, `valid_mask`, plus fixed `anchor`, `recalled`, `bridge`, and `window` rings).

The core `SGFFieldLayer` kernels (`absorb_tokens`, `get_gist_frame_positions`, `get_gist_logit_bias`, and `update_monopoly`) use fixed-shape masks and `argsort`-based free-slot selection instead of `nonzero()`, and pass `torch.cuda.set_sync_debug_mode("error")` with zero host-device syncs. *(That sync-debug test does not cover `SGFCache.update()` or the full decode loop; Stage 2 recall scoring and greedy token decoding do call `.item()`.)*

- **Exact Float-Position RoPE (`rope.py`):** Angle products `positions * inv_freq` are accumulated in `float64` before casting `cos`/`sin` to `float32`, preventing phase drift up to `t = 10^7` while respecting `Qwen3.5`'s `partial_rotary_factor = 0.25` (round-trip max error `< 1e-5` in `fp32` and `< 5e-3` in `bf16` on unit-scale keys).
- **Disjoint Batch Merging (`field.py`, `heuristics.py`):** Pairwise merge costs `C(i, j)` combine cosine distance, mass penalty `λ_mass · ln(1 + M_i · M_j)`, active-attention protection `λ_attn · (α_i + α_j)`, and online EMA topic-codebook mismatch `λ_topic · I[τ_i ≠ τ_j]`. Merged wells conserve total non-sink mass `∑ M_i` (verified over 1,000 consecutive absorptions), apply sharpness preservation when `M_heavy / M_young ≥ 16`, and inject `+ln(M_i)` additive attention logit bias on valid gist slots (`-inf` on empty slots).
- **Vectorized Monotonic Gap Frame (`torch.cummax`):** Active wells are projected from true age onto `[g_far, g_near]` and spaced with an `O(n)` `torch.cummax` pass guaranteeing `g_far ≤ x_0 < ... < x_{n-1} ≤ g_near` and `min(x_{i+1} - x_i) ≥ gap - 1e-5`, fuzzed up to `L = 10^7`.

---

## 3. Orbital Memory & Shared-Weight KV Rehydration

Compressing long streams into 384 gist centroids keeps a bounded compressed summary of older history, but exact passkeys and variable assignments need lossless recall — **without** pasting recalled text into the user prompt.

1. **Continuous Surprisal Gate (`orbital_store.py`, `runner.py`):** During `feed_chunks`, we compute exact `fp32` token NLLs (`F.cross_entropy(logits.float(), targets, reduction="none")`) and carry `prev_last_logit` across chunk boundaries so token `0` of every chunk `> 0` gets an exact surprisal score. High-surprisal statements pass into a `≤ 4 MB` RAM inverted index + LRU backed by SQLite3 WAL; low-surprisal prose filler is dropped.
2. **Stage 1 Bounded Multi-Hop Closure (`orbital_recall.py`):** Query tokens score the RAM inverted index by IDF (skipping anything already exact in `window`), then run up to 5-hop closure across shared `entity_keys` and `(entity, attribute)` `supersedes_id` chains, paging any disk-evicted payloads back from SQLite.
3. **Stage 2 Unpadded Shared-Weight KV Rehydration:** Each candidate is re-prefilled from position `0` as `[anchor_ids] + [preceding_128tok_ids] + [record_markup_ids]` using the **same loaded model weights** and a fresh ephemeral `DynamicCache` — never mutating the live `SGFCache` or live Gated DeltaNet recurrent states, and never using left-padding (which causes recurrent drift in `flash-linear-attention`). We slice only the `record_markup_ids` span on the 6 global layers, invert local scratch RoPE, rerank via a global-layer query-key dot-product probe + IDF/recency tie-breaker, and pack selected blocks **chronologically** into `[recalled pool]`.

---

## 4. End-to-End Probe Results (`Qwen/Qwen3.5-0.8B`)

The end-to-end suite (`tests/test_end_to_end_niah.py`) runs **4 synthetic probes (`n = 1` sample per probe)** at ~28K tokens (28,177–28,283 total tokens) and ~112K tokens (112,140–112,230 total tokens). `answer_match` checks whether the expected string appears anywhere in the 24-token greedy continuation (several continuations emit the right answer and then loop into repeated question text).

| Stream Length | `orbital_recall_hit_rate` | `answer_match` (4 probes) | `niah_single` | `niah_multikey` | `vt_5hop`\* | `competing_update` | Resident VRAM | VRAM Drift | SQLite Size |
|---|---:|---:|---|---|---|---|---:|---:|---:|
| **~28K** (28.2K tok) | **100%** (4/4) | 75% (3/4) | Recall ✓ / Ans ✓ (`739104`) | Recall ✓ / Ans ✓ (`582910`) | Recall ✓ / Ans ✓ (`847291`)\* | Recall ✓ / Ans ✗ | 16.63 MB | 0.006 MB | 269.4 KB |
| **~112K** (112.2K tok) | **100%** (4/4) | 75% (3/4) | Recall ✓ / Ans ✓ (`739104`) | Recall ✓ / Ans ✓ (`582910`) | Recall ✓ / Ans ✓ (`847291`)\* | Recall ✓ / Ans ✗ | 16.63 MB | 0.006 MB | 253.3 KB |

Two important caveats on those numbers:

- **\*5-hop variable tracking shortcut:** At ~28K, only `V1`, `V2`, and `V5` landed in `[recalled pool]` — the chain was broken, yet the model still answered `847291` because it was the only number present among those three records. At ~112K all five hops were recalled, but the same single-number shortcut applies. A fair multi-hop test needs competing distractor variable chains with different values.
- **Competing update (`ALPHA111` → `BETA999`):** Under raw completion prompts + greedy decoding, Stage 1 + Stage 2 retrieved **both** the initial (`ALPHA111`) and updated (`BETA999`) records and placed them chronologically in `[recalled pool]`, yet the unmodified 0.8B base model still answered with the older value `ALPHA111`.

### Follow-Up: Qwen3.5 Chat Template + Instruct Sampling (`scripts/eval_chat_template.py`, `seed=42`)

Setup: single sampled run per probe (`n = 1`, `seed = 42`), using Qwen3.5's native `<|im_start|>...<|im_end|>` chat template (non-thinking mode) and its recommended Instruct general sampling preset (`temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, repetition_penalty=1.0`).

The post-answer looping and `competing_update` miss didn't recur with the chat template and Instruct sampling:

- At **~18K tokens** (3 probes): `niah_single` → `'739104'`, `niah_multikey` → `'582910'`, `competing_update` → `'BETA999'` (all clean `<|im_end|>` termination).
- At **~21K tokens** (interleaved `V1..V5 = 847291` and `W1..W5 = 319042`):
  - `vt_5hop_V5` (21,171 tok): `'V5 = 847291.'` — all 5 `V1..V5` hops were recalled along with `W2..W5` (missing `W1`, so `847291` was still the only number in `[recalled pool]`).
  - `vt_5hop_W5` (21,203 tok): `'W5 = 319042.'` — genuinely contested: all 5 `W1..W5` hops were recalled **alongside `V1 = 847291`**, and the model resolved `W5` to `319042` with clean `<|im_end|>` termination.
- At **128K tokens** (`128,012` tokens before probes, `128,040–128,148` during probes; `16.63 MB` resident VRAM, **`0.000 MB`** VRAM drift from 11K → 128K, `192.9 KB` SQLite WAL; 5 probes):
  - **Orbital recall hit rate:** **100% (5/5)** — every probe recalled its full target span (including all 5 hops `V1..V5` for `V5` and all 5 hops `W1..W5` for `W5`).
  - **Exact clean answers (4/5, zero looping, clean `<|im_end|>`):** `niah_single` → `'739104'` ✓, `niah_multikey` → `'582910'` ✓, `competing_update` → `'BETA999'` ✓, `vt_5hop_V5` → `'847291'` ✓, `vt_5hop_W5` → `'847291'` ✗.
  - On `vt_5hop_W5`, all 5 `W1..W5` hops were recalled *without* `V1`, so `319042` was the only number in `[recalled pool]` yet the 0.8B model still answered `847291` — likely carry-over from its immediately preceding `vt_5hop_V5` turn in the live `window` (untested). Consequently, 5-hop tracking is not demonstrated at 128K.

---

## 5. Four Subtle Bugs Caught Along the Way

1. **Unbounded-regime `recalled_len` rotary collision:** When `L ≤ A + S` and `recalled_len > 0`, placing `recalled` at `A` without shifting `bridge`/`window` by `+r` caused rotary positions to collide. Tracking `recalled_len` in `get_seq_length()` and shifting `bridge`/`window` during read assembly fixed it.
2. **Dead `update_monopoly()` in live inference:** Unit tests passed, but `SGFCache` wasn't calling `layer.update_monopoly()` during real forward passes. Adding a 1-token last-query softmax probe (`< 200 KB` scratch) wired live `attn_ema` and monopoly release into every step.
3. **Dense-mask backend guard:** `SGFCache` relies on a dense 4D additive mask (`+ln(M_i)` for active wells, `-inf` for empty slots). `attach_to_model()` now explicitly guards against `flash_attention_2/3` so masks are never silently dropped.
4. **Consecutive vs. distributed VT surprisal:** Planting `V1..V5` back-to-back in one block made `V3 = V2`, `V4 = V3`, `V5 = V4` too predictable (`< 2.8` nats) for the surprisal gate; separating the 5 hops with filler brought all 5 hops into `[recalled pool]` at ~112K (subject to the single-chain caveat above).
