---
layout: post
title: "Semantic Gravity Fields in vLLM: The Speed Climb, and the Bugs It Did Not Show"
date: 2026-12-14 07:20:00 +0000
tags: [sgf, vllm, kv-cache, long-context, qwen, triton, inference]
---

In the [first post]({% post_url 2026-12-13-semantic-gravity-fields-128k-in-16mb-vram %}) we ran a clean-room implementation of **Semantic Gravity Fields (SGF)** through Hugging Face `transformers`. This one covers moving it into **vLLM** as a `CUSTOM` attention backend: what got faster, what broke, and what still isn't there.

Model and hardware are unchanged: an unmodified `Qwen/Qwen3.5-0.8B` on a single RTX 4090. Code and benchmark logs are in [github.com/data2json/sgf](https://github.com/data2json/sgf/tree/blog-2026-12-14).

---

## 1. What the vLLM Path Is

- **Resident field (`vllm_backend.py`):** pre-allocated `anchor + gist + recalled + bridge + window` buffers with `+ln(M_i)` attention in a Triton kernel. The anchor defaults to 64 tokens.
- **Orbital recall (`vllm_runner.py`):** the same store and two-stage selection as before, with recalled records rehydrated through the loaded weights into the recalled pool. Nothing is added to the prompt text.

It is not at parity with the Hugging Face runner:

- **No surprisal gating.** `LLM.generate()` doesn't give us per-token logits over the document body, so admission relies on the structured-payload gate.
- **One recall request at a time.** Capture and injection require a single-request batch and `VLLM_ENABLE_V1_MULTIPROCESSING=0`.
- **Finished requests aren't freed.** The attention backend gets no completion callback, so slots are reclaimed by LRU eviction. A paused live request can be evicted, and then fails with a state-desync error.
- **Prefix caching must be off.** A cache hit would skip tokens SGF never saw, so the backend refuses to start with it on.

---

## 2. The Speed Climb

Workload: `vllm bench throughput`, 8 prompts of 2,048 input and 64 output tokens, eager mode. Stock vLLM with `FLASH_ATTN` reached **12,141 tok/s** on it. Each change was kept only if total tok/s went up.

| Step | Change | Total tok/s | % of stock |
|---:|---|---:|---:|
| 0 | Baseline | 2,803 | 23.1% |
| 1 | Single-block absorb kernel (**discarded**: register spill, idle SMs) | 2,797 | 23.0% |
| 2 | Multi-SM Triton absorb and disjoint merge | 3,876 | 31.9% |
| 3 | Persistent decode tail ring, lazy writeback | 4,086 | 33.7% |
| 4 | One fused decode kernel for mixed bridge lengths | 6,067 | 50.0% |
| 5 | Strided bf16 attention and fused monopoly kernels | 6,444 | 53.1% |
| 6 | Fused frame mapper and gist RoPE + bias | 7,378 | 60.8% |
| 7 | Fused Q+K delta-RoPE, mixed prefill/decode batching | 8,054 | 66.3% |
| 8 | Batched multi-request prefill and merge | **10,044** | **82.7%** |

The biggest single jump (+48.5%, step 4) came from removing Python work. Staggered prefill left concurrent requests with different bridge lengths, and handling them in one kernel eliminated roughly 3,000 per-request calls.

SGF is still slower than stock here. At 2,048 input tokens there is little memory to save, so this measures overhead. It also measures **speed only**: the loop had no recall or answer-quality check.

After the safety and recall fixes, we re-ran the same workload at commit `1af4324`: **10,215 tok/s** total (309.6 output tok/s, 4.84 req/s), or 84.1% of the stock figure.

---

## 3. Bugs That a Throughput Number Doesn't Show

1. **Silent context loss.** A full slot pool evicted the least recently used request even if it was still running, then carried on with only its new tokens. A token-count mismatch did the same. Both now raise.
2. **Prefix-cache hits.** Skipped tokens never reached the field. The backend now refuses to start with prefix caching enabled.
3. **Recall that could leak between requests.** The first version staged recalled memory in one per-layer variable that any request could consume. Concurrent batches now raise.
4. **Rotated keys on long single-chunk prompts.** With recalled memory present, the bulk-prefill shortcut removed RoPE from position 0 although the keys had been shifted by the recalled length. Every stored key would have been rotated, while the first output token still looked right. The original test used 32 tokens and never reached that path; the new one uses 640 and compares stored keys with the true ones.

All four were found by reading the code. The practical lesson: make state mismatches fail loudly, and test each ingest path by length, not only by output shape.

---

## 4. Recall in vLLM: Lost in the Middle

One passkey is planted mid-document among templated telemetry lines that vary by entry number, subsystem and location. Each pair is run with orbital memory off and on (commit `1af4324`, `n = 1` each).

| Document | Orbital | Total tokens | Latency | Answer | Result |
|---|:---:|---:|---:|---|:---:|
| 37K | off | 37,013 | 1.27 s | `128` | miss |
| 37K | on | 37,019 | 2.25 s | `MID-CODE-5519` | **pass** |
| 128K | off | 127,895 | 4.28 s | `479` | miss |
| 128K | on | 127,902 | 7.75 s | `DEEP-ORBIT-9921` | **pass** |

In both pairs the resident field alone loses the passkey, and orbital memory brings the span back into the recalled pool without adding any text to the prompt. Recall costs time: these requests took about 1.8x as long with it on.

This shows recall of a retrievable fact, and no more than that. It is one synthetic passkey per size, it stands out lexically from the filler, and it says nothing about questions that need the whole middle of a document, such as summaries.

---

## 5. What's Next

- Release finished requests instead of relying on eviction.
- Real surprisal scores on the vLLM path.
- Recall with more than one request in flight.
- A quality gate alongside tok/s in the optimization loop.
