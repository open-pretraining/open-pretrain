---
title: "Tokenizers by the Numbers: BPE vs. SuperBPE vs. Raw Bytes (BLT & H-Net)"
subtitle: "Compression ratios, vocabulary scaling laws, the embedding parameter tax, and the 2025–2026 push beyond subwords."
series: "By the Numbers (Part 3 of 5)"
date: 2026-12-22
---

# Tokenizers by the Numbers: BPE vs. SuperBPE vs. Raw Bytes (BLT & H-Net)

> *Offline standalone edition — for the full interactive SVG labs, blueprints, and quizzes, see the canonical guides at [openpretrain.ai/guides/](https://openpretrain.ai/guides/).*

Tokenization is the quietest compute multiplier in LLM pretraining. Every 20% reduction in tokens per megabyte directly shortens sequences, cuts quadratic attention FLOPs by ~36%, shrinks KV caches, and accelerates inference—without changing a single layer of your Transformer.

---

## 1. Tokenizer Constants at a Glance

| Metric | Typical Number | Paper / Evidence |
|---|---|---|
| **GPT-2 / 50k BPE compression** | **~3.7–3.9 bytes / token** | Baseline English prose |
| **Modern 128k–256k BPE compression** | **~4.1–4.5 bytes / token** | Llama 3 (128k), Qwen3 (151k), Gemma 3 (262k) |
| **SuperBPE (200k superwords)** | **up to 33% fewer tokens** (~5.5–6.2 B/tok) | `2503.13423`: **+4.0% avg across 30 tasks (+8.2% MMLU)**, **-27% inference FLOPs** |
| **Code & non-Latin fertility penalty** | **1.5× – 4× more tokens/char** | `2402.01035`: Poorly trained BPE inflates non-English costs massively |
| **Byte Latent Transformer (BLT)** | **Dynamic 4.5–8 bytes / patch** | `2412.09871`: Matches BPE up to 8B / 4T bytes with **up to 50% fewer inference FLOPs** |
| **H-Net (Learned Dynamic Chunking)** | **Matches 2× larger BPE Transformer** | `2507.07955`: End-to-end differentiable hierarchy on raw bytes |

---

## 2. The Vocabulary Scaling Law & The Embedding Tax

Zero-based token IDs fit in `uint16` through a vocabulary of 65,536 entries. The trainer defaults to `uint32` for larger vocabularies. Use the same storage type for training and validation.

Every vocabulary entry costs $d_{\text{model}}$ weights in the token embedding table—and **$2 \cdot d_{\text{model}}$** weights when embeddings and the LM head are untied:

$$N_{\text{emb}} = \begin{cases} V \cdot d_{\text{model}} & \text{(tied, typical at } N \le 2\text{B)} \\ 2 \cdot V \cdot d_{\text{model}} & \text{(untied, typical at } N \ge 7\text{B)} \end{cases}$$

Look at how dramatically the **embedding parameter tax** shifts with scale:

| Model | $V$ | $d_{\text{model}}$ | Tied? | Embedding Params | % of Total Model |
|---|---:|---:|---|---:|---:|
| **Nano 124M** | 50,304 | 768 | Yes | 38.6M | **31.2%** |
| **Nano 124M w/ 256k vocab!** | 262,144 | 768 | Yes | 201.3M | **70.2%** (huge waste!) |
| **Gemma 3 1B** | 262,144 | 1,152 | Yes | 302.0M | **30.2%** |
| **Llama 3 8B** | 128,256 | 4,096 | No | 1.05B | **13.1%** |
| **Llama 3 70B** | 128,256 | 8,192 | No | 2.10B | **3.0%** |
| **DeepSeek-V3 671B** | 128,000 | 7,168 | No | 1.84B | **0.27%** |

*Scaling Laws with Vocabulary* (`arXiv:2407.13623`) formalized this trade-off across 33M–3B models and 500B characters: **optimal vocabulary size scales monotonically with compute budget**, and most earlier LLMs (like Llama 2's 32k vocab) were severely under-parameterized in their vocabulary.

---

## 3. Why BPE Hits a Wall—and the Three 2025–2026 Escapes

Standard Byte-Pair Encoding (`1508.07909`) runs a regex pre-tokenizer that splits on whitespace before merging frequent byte pairs. That creates three structural bottlenecks:
1. **Wasted capacity on single words:** High-frequency multi-word expressions (`"in order to"`, `"for i in range("`) always burn 3–5 separate tokens.
2. **Character blindness:** Subwords break spelling, counting letters, morphological languages, and noisy inputs.
3. **Uniform compute allocation:** The Transformer spends identical FLOPs predicting the trivial last 4 letters of `"internationalization"` as predicting the pivotal next step in a math proof.

### Escape 1: SuperBPE (`arXiv:2503.13423`)
Instead of throwing out BPE, **SuperBPE** uses a two-stage curriculum: train standard whitespace-bounded BPE up to vocabulary size $t$, then **turn off the whitespace split** and keep merging up to $V = 200\text{k}$ to learn multi-word "superwords".
- **Result at 8B scale (FLOP-matched):** **33% fewer tokens** per document, **+4.0% absolute gain across 30 downstream tasks** (**+8.2% on MMLU**), and **27% less inference compute**.

### Escape 2: Byte Latent Transformer — BLT (`2412.09871`) & Fast BLT (`2605.08044`)
Meta's **BLT** deletes the tokenizer completely:
- A tiny local byte-level model computes next-byte entropy; whenever entropy spikes (hard/unpredictable bytes), BLT starts a new **dynamic patch**.
- A heavy latent Transformer processes the patches—naturally spending more FLOPs on math/code and coasting over boilerplate prose.
- Scales to **8B parameters / 4T bytes**, matching BPE Transformers while unlocking up to **50% inference FLOP savings** via larger patches and dramatically better character/noise robustness.
- **Fast BLT (`2605.08044`, May 2026)** adds block-wise diffusion (`BLT-D`) and self-speculation (`BLT-S`) to eliminate byte-by-byte autoregressive decoding latency.

### Escape 3: H-Net (`arXiv:2507.07955`)
**H-Net** replaces heuristic entropy thresholds with an **end-to-end differentiable dynamic chunking layer** learned jointly with the language model. Even a single hierarchical stage on raw bytes outperforms BPE Transformers, and multi-stage H-Nets match BPE Transformers **twice their parameter count** on data scaling.

---

## Primary References (Archived in `papers/02-tokenizers/`)
- BPE (`1508.07909`), Tokenizer Choices for Pretraining (`2402.01035`), Scaling Laws with Vocabulary (`2407.13623`), Byte Latent Transformer (`2412.09871`), SuperBPE (`2503.13423`), H-Net (`2507.07955`), Fast Byte Latent Transformer (`2605.08044`).

---

<!-- Generated bibliography -->
<p><em>The tokenizer has divided the committee. It started with the word “committee.”</em></p>
<p>Research credit belongs to the original authors linked below. Maintained by <a href="https://tryardent.com">Ardent</a>. <a href="https://openpretrain.ai/guides/tokenizers/">Interactive Guides</a> · <a href="https://openpretrain.ai/guides/#verification">Disclosure and checks</a> · <a href="https://openpretrain.ai/sitemap/">Site map</a> · <a href="https://openpretrain.ai/manifesto/">Manifesto</a> · <a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>
<details><summary>Sources on arXiv (7)</summary>
<ol>
<li>Rico Sennrich, Barry Haddow, Alexandra Birch (2015). <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units (arXiv 1508.07909)</a></li>
<li>Gautier Dagan, Gabriel Synnaeve, Baptiste Rozière (2024). <a href="https://arxiv.org/abs/2402.01035">Getting the most out of your tokenizer for pre-training and domain adaptation (arXiv 2402.01035)</a></li>
<li>Chaofan Tao et al. (2024). <a href="https://arxiv.org/abs/2407.13623">Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies (arXiv 2407.13623)</a></li>
<li>Artidoro Pagnoni et al. (2024). <a href="https://arxiv.org/abs/2412.09871">Byte Latent Transformer: Patches Scale Better Than Tokens (arXiv 2412.09871)</a></li>
<li>Alisa Liu et al. (2025). <a href="https://arxiv.org/abs/2503.13423">SuperBPE: Space Travel for Language Models (arXiv 2503.13423)</a></li>
<li>Sukjun Hwang, Brandon Wang, Albert Gu (2025). <a href="https://arxiv.org/abs/2507.07955">Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (arXiv 2507.07955)</a></li>
<li>Julie Kallini et al. (2026). <a href="https://arxiv.org/abs/2605.08044">Fast Byte Latent Transformer (arXiv 2605.08044)</a></li>
</ol>
</details>
<!-- Generated bibliography -->
We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.
