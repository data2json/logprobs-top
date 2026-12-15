---
layout: post
title: "One Million Tokens on a 262K Model: What SGF Recalls, and What It Misses"
date: 2026-12-15 02:35:00 +0000
tags: [sgf, kv-cache, long-context, qwen, memory, evaluation]
---

The [first post]({% post_url 2026-12-13-semantic-gravity-fields-128k-in-16mb-vram %}) ran our clean-room **Semantic Gravity Fields (SGF)** to 128K tokens. The [second]({% post_url 2026-12-14-semantic-gravity-fields-in-vllm %}) moved it into vLLM. This one covers the Hugging Face path at 1M tokens and its recall on formats we had not tuned for.

Same setup: an unmodified `Qwen/Qwen3.5-0.8B` on a single RTX 4090. All needles are synthetic and every probe is greedy, one sample each.

Code and benchmark logs: [github.com/data2json/sgf](https://github.com/data2json/sgf/tree/blog-2026-12-15).

> **Update, 2026-12-15:** later baselines at 128K weaken the results below. See [the update at the end](#update-128k-baselines-and-ablations).

---

## 1. A Million Tokens

We streamed 65,536 distinct sentences, 1,048,576 tokens in total, which is 4x the model's native 262,144-position limit.

| Tokens | SGF cache | PyTorch allocated drift from 16K | Stream tok/s |
|---|---:|---:|---:|
| 16K to 1M | 16.63 MB | within -0.014 MB | 12,770 to 14,569 |

The global-attention cache stays at 16.63 MB and RoPE positions stay bounded. The SQLite store grew to about 10 MB.

Across 10 probes whose facts had left the live window:

| Orbital memory | Span recalled | Correct answer |
|---|:---:|:---:|
| off | 0/10 | 0/10 |
| on | **10/10** | **9/10** |

The oldest fact was 1,016,576 tokens back. The miss is a five-hop variable chain: all five hops were recalled, and the model answered `4`, lifted from `V5 = V4`, instead of following the chain.

These probes were in use while we developed retrieval, so treat this as a demonstration that the mechanism holds at length, not as a measure of generalization.

---

## 2. A Conversation Paged to Disk

A 38-turn conversation of 262,302 cumulative tokens, with the in-RAM record payload capped at 64 KB. Six query turns asked for facts that had to be paged back from SQLite, including one from the first turn, updated values, and a five-hop chain spread across turns. All six were answered correctly. This suite was also visible during development.

---

## 3. Testing on Formats We Had Not Tuned For

**First attempt: 18/24.** We wrote eight new fact formats over different filler text, three value seeds each, at 128K. Six formats passed every time and two failed every time. Both failures were our bugs:

- A synthetic end-of-document frequency summary was stored at the current position, so selection discarded it as "still in the live window".
- In `reg_a2 = reg_a1.` the trailing period stayed attached to the right-hand side, and the identifier pattern rejected lowercase names with underscores. The five-hop chain never linked.

After fixing both, the same 24 trials passed 24/24. That is a regression result, not a generalization result: the fixes came from those failures.

**Second attempt: 15/18.** So we wrote six more formats with the source frozen, and report the first run.

| Format | Recalled | Correct answer |
|---|:---:|:---:|
| Quoted radio speech | 3/3 | 3/3 |
| Parenthetical badge number | 3/3 | 3/3 |
| Calendar date of an event | 3/3 | 3/3 |
| Narrative correction of a value | 3/3 | 3/3 |
| Three-hop alias chain in prose | 3/3 | 2/3 |
| Three facts, one question | 3/3 | 1/3 |
| **Total** | **18/18** | **15/18** |

The right records reached the model every time. One miss is the model failing to follow an alias chain. The other two are our harness: answers were capped at 40 tokens and were cut off while listing the third tag. We leave them counted as misses.

---

## 4. What This Does and Does Not Show

**It shows** that specific, retrievable facts can be brought back from far outside the window with a fixed-size attention cache.

**It does not show:**

- Questions that need the whole middle of a document, such as summaries.
- Reliable multi-step reasoning. In both chain misses, every hop was recalled and the model still answered wrong.
- Behavior on other models, or on real documents and conversations.
- That six or eight hand-written formats cover how facts appear in practice.

---

## Update: 128K Baselines and Ablations

After publishing, we ran the comparisons this post was missing, at 131,072 tokens: stock full attention, SGF without the gist wells, and plain prompt RAG. We added five questions paraphrased away from the wording of their facts, and used new filler made of numbered archive entries. Each probe was run once, on one seed, with the code at commit `789cd00` ([logs](https://github.com/data2json/sgf/blob/blog-2026-12-15-update/benchmarks/ablations_128k_log.md)).

| Mode | Exact (5) | Paraphrased (5) | Total | Cache |
|---|:---:|:---:|:---:|---:|
| Stock full attention | 3 | 3 | **6/10** | 1,536 MB |
| SGF, full | 1 | 0 | 1/10 | 16.63 MB |
| SGF without gist wells, with orbital memory | 1 | 0 | 1/10 | 16.63 MB |
| Plain prompt RAG | 0 | 0 | 0/10 | 16.63 MB |
| SGF with orbital memory off | 0 | 0 | 0/10 | 16.63 MB |

What changes:

- **At 128K, full attention is clearly better.** Its 1.5 GB cache fits easily on a 24 GB card, and it ingested at a comparable speed (12.1K vs 15.2K tok/s).
- **Recall depended on the filler.** With numbered background lines, SGF missed exact probes of the kind that passed in sections 1 and 3. The scores in those sections reflect filler that made the planted facts stand out.
- **Paraphrased questions fail.** Retrieval matches words, so it scored 0/5 when the question did not reuse the fact's wording.
- **The gist wells add nothing to recall here.** Removing them gives the same 1/10 and speeds ingestion from 15.2K to 22.2K tok/s.

On real text with orbital memory off, the gist wells improved perplexity only slightly over the window alone: 3.175 vs 3.249 on Python code (full attention 2.154), and 12.54 vs 12.72 on technical prose (full attention 8.39). That closes about 3.5 to 6% of the gap to full attention. The window-only run also attends to fewer tokens than SGF does, so a window with SGF's full 1,024 slots is the fair comparison, and we have not run it yet.

So the claim in section 4 is narrower than it reads. Facts can come back from far outside the window when their wording is distinctive and the question reuses it. On this test, the compression itself contributed little.

