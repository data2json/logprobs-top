---
layout: post
title: "SGF Part 4: Dense Retrieval, Frozen Tests, and Results Past 262K"
date: 2026-12-15 04:50:00 +0000
tags: [sgf, kv-cache, long-context, qwen, retrieval, evaluation]
---

The [update to Part 3]({% post_url 2026-12-15-semantic-gravity-fields-one-million-tokens %}#update-128k-baselines-and-ablations) ended badly for our clean-room **Semantic Gravity Fields (SGF)**. At 128K, stock full attention scored 6/10 against SGF's 1/10. Retrieval matched words, so it failed every paraphrased question, and the gist wells added nothing to recall.

This post covers what we changed, the frozen tests we ran afterwards, and what happens past the model's native 262,144 positions. Same setup as before: an unmodified `Qwen/Qwen3.5-0.8B` on a single RTX 4090, greedy decoding.

Code and benchmark logs: [github.com/data2json/sgf](https://github.com/data2json/sgf/tree/blog-2026-12-15-part4).

---

## 1. Retrieval From the Model's Own Hidden States

Before changing SGF, we tested whether the model's hidden states work as sentence embeddings. Mean-pooling layer 19 over each sentence put the target in the top 5 for all 10 probes on the failing 128K corpus, paraphrased ones included. Adjacent filler lines were near-duplicates in that space (mean cosine 0.968), while planted facts stood apart (mean 0.733).

So we changed two things, with no extra model:

- **Retrieval:** dense cosine search over those vectors, combined with the old lexical score.
- **Admission:** a sentence enters memory only if it is not a near-duplicate of the sentences just before it. The old gate used token surprisal, which fired on every numbered filler line.

On the same 10 probes, SGF went from 1/10 to 8/10. That number doesn't count as a result: we chose layer 19 and the novelty threshold by looking at that corpus.

---

## 2. Frozen Test at 128K

We then wrote new probes on new filler, froze the code, and ran once. Each mode got the same memory budget: 1,024 slots besides the anchor. Three seeds over six question templates make 18 trials, though effectively that's six distinct questions.

| Mode | Paraphrased (12) | Exact (6) | Total | Cache | Query time |
|---|:---:|:---:|:---:|---:|---:|
| Stock full attention | 8 | 3 | 11/18 | 1,536 MB | 0.25 s |
| SGF | 6 | 6 | **12/18** | 16.6 MB | 1.49 s |
| 832-token window + orbital memory | 5 | 6 | 11/18 | 16.6 MB | 1.39 s |

At 128K, SGF is roughly even with full attention, using a cache 92x smaller. Full attention handles paraphrases better and answers about 6x faster. SGF's lead comes entirely from a four-hop chain, where retrieval gives the model only the relevant lines and full attention scored 0/3.

The gist wells added one trial over an equal-budget window, which is within noise. On real text with orbital memory off, the equal-budget window had *lower* perplexity than SGF: 2.99 against 3.18 on Python code, and 12.11 against 12.56 on technical prose (full attention: 2.15 and 8.39).

---

## 3. Past the Native Length: 512K and 1M

At 128K, full attention is affordable. The case for a fixed-size cache has to come from longer inputs, so we ran a second frozen test at 524,288 and 1,048,576 tokens: 2 seeds over 8 new templates at each length, 16 trials per mode.

The baselines:

- **Stock attention extended with YaRN** (factor 4), with no fine-tuning.
- **Plain dense RAG:** the same 832-token window, with the retrieved sentences pasted into the prompt as text.
- **832-token window + orbital memory:** retrieved sentences rehydrated as KV, without gist wells.

| Mode | 512K | 1M |
|---|:---:|:---:|
| SGF | **8/16** | **7/16** |
| 832-token window + orbital memory | 5/16 | **7/16** |
| Plain dense RAG | 3/16 | 5/16 |
| Stock + YaRN | 3/16 | out of memory |

What this shows:

- **Rehydrated KV beat pasted text.** Plain RAG and the gist-free window found the right sentences equally often (14/16 at each length), but the model answered better when they arrived as KV in the recalled pool than as prompt text.
- **Both orbital modes beat YaRN at 512K,** while plain RAG tied it. At 1M, YaRN ran out of memory in our Hugging Face setup on 24 GB, even with 512-token chunks. By our estimate the KV cache alone would be about 12 GB, so this is likely a prefill-memory limit in our setup rather than a hard one.
- **The gist wells are unresolved.** SGF led the equal-budget window by 3 at 512K and tied at 1M: 15/32 against 12/32 overall.
- **The model is now the bottleneck.** Retrieval found the right records in 27 to 28 of 32 trials, but correct answers were 12 to 15. Most misses are the 0.8B model not extracting the answer from a record it was given.

Absolute accuracy is under half, and each template ran on two seeds.

---

## 4. Where This Leaves SGF

- **What works:** a fixed-size attention cache plus retrieval from the model's own hidden states, with retrieved sentences rehydrated as KV. Past the native length it beat both untuned YaRN and pasting the same sentences into the prompt.
- **What doesn't yet:** the gist wells, the compression at the center of the paper. They lose on perplexity at equal memory, tie at 128K and 1M, and lead only at 512K.
- **What it costs:** queries are about 6x slower than full attention at 128K, and ingest is slower than with the gist-free window.

Next we want to run the same frozen test on a larger model, since most remaining misses are reading failures, and to test whether the 512K gist lead holds up with more seeds.
