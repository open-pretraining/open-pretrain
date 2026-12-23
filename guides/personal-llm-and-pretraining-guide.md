# PersonalLLM (`arXiv:2409.20296`) & How Modern LLM Pretraining Actually Works

> **Companion research note:** This document is a standalone research note accompanying the canonical interactive guides at [openpretrain.ai/guides/post-training-and-personal-llms/](https://openpretrain.ai/guides/post-training-and-personal-llms/) and [openpretrain.ai/guides/personalization/](https://openpretrain.ai/guides/personalization/).
>
> **Purpose:** This note does two things:
> 1. Separates the **reported empirical findings** of **PersonalLLM** ([arXiv:2409.20296](https://arxiv.org/abs/2409.20296), Zollo et al., ICLR 2025) from a **proposed single-user workflow** and concrete evaluation plan.
> 2. Traces the stages of pretraining and post-training from data preparation through personalization.

---

## Part 1: What PersonalLLM (`arXiv:2409.20296`) Actually Is

First, an important distinction: **PersonalLLM is not a pretraining recipe.** It is a **benchmark, dataset, and personalization framework** for adapting an *already-trained* LLM to idiosyncratic individual preferences—without collapsing everyone into a single "average human" reward model.

### The Core Problem It Solves
Standard RLHF (InstructGPT, Anthropic HH-RLHF, etc.) trains one monolithic reward model on pairs where there is an obvious right and wrong answer (helpful vs. unhelpful, safe vs. toxic). That produces a generic, population-average assistant.

Real personalization happens in the space of **many equally high-quality answers** where different people genuinely disagree:
- Direct, terse engineering prose vs. thorough tutorial explanations
- Dry skepticism vs. enthusiastic brainstorming
- Code-first vs. theory-first answers
- Cultural, political, aesthetic, and tone preferences that are hard to articulate in a system prompt

### How the PersonalLLM Paper Builds Its Testbed
1. **10,402 open-ended prompts** (9,402 train / 1,000 test), filtered to $\le 2{,}400$ characters from Anthropic HH-RLHF (`helpful-base`: 4,797; `helpful-online`: 3,320), NVIDIA HelpSteer (1,290), and RewardBench subsets (AlpacaEval, MT-Bench, LLMBar, XSTest).
2. **8 frontier-quality responses per prompt** generated via OpenRouter ($T = 1.0$, max 512 tokens) from:
   - GPT-4o, GPT-4-Turbo, Claude 3 Opus, Claude 3 Sonnet, Gemini 1.5 Pro, Command-R-Plus, Llama 3 70B Instruct, and Mixtral 8×22B.
   - Because *all 8* responses are strong, preference differences reflect **taste**, not obvious quality gaps.
3. **10 diverse open-source RewardBench reward models** score every `(prompt, response)` pair (built on Llama-3, Mistral, Gemma, Pythia, and DeBERTa backbones, scored deterministically at batch size 1).
4. **Simulated "users" as weighted reward ensembles:**
   $$R_i(x, y) = \sum_{b=1}^{10} w_{bi} \cdot \text{RM}_b(x, y), \qquad w_i \sim \text{Dirichlet}(\alpha)$$
   With $\alpha = 0.05$, sampling $w_i$ yields arbitrarily many distinct "personalities" with rich latent tastes.

### Reported Findings From PersonalLLM (`arXiv:2409.20296`)

Everything in this subsection is **reported** in Zollo et al. (`2409.20296`) under its simulated multi-user testbed:

- **Persona prompting is surprisingly homogeneous:** Prompting a reward model with 500 PersonaHub demographic personas gives the single top answer a majority vote on ~90% of prompts, and $\ge 5$ distinct answers get a vote on only ~30% of prompts. PersonalLLM's reward ensembles drop the majority-vote rate to ~50% and double answer diversity (~60% of prompts have $\ge 5$ distinct winners).
- **Surprisingly representative of real humans:** On OpinionQA, PersonalLLM's simulated population hits a **0.839** representativeness score (outperforming GPT-3.5/AI21 baselines on **59 of 60** demographic groups) without demographic stereotyping.
- **Subjectivity varies by prompt:** Regression over semantic/syntactic features shows users aren't just splitting on length or bullet points; subjective prompts (*imagine, opinion, poem*) have far higher preference entropy than factual ones (*who, when, where*)—so a personal LLM must learn both *how* and *when* to personalize.
- **Counterintuitive ICL finding (`Llama-3-8B-Instruct`):**
  - **Winning-Only in-context examples beat Winning + Losing examples** in the paper's `Llama-3-8B-Instruct` experiments. Instruction-tuned models can struggle to contrast negative examples cleanly in-context and accidentally absorb traits from the losing text.
  - However, when *only* losing examples are shown, labeling them accurately as "Disliked" outperforms mislabeling them as "Liked"—so the model does extract some negative signal.
- **Cross-user meta-learning (cold start):** Representing a user as the mean embedding difference $\frac{1}{m}\sum (\text{emb}(y_{\text{win}}) - \text{emb}(y_{\text{lose}}))$ (using `stella_en_400M_v5`), finding the top-20 nearest users in a 10,000-user database, and retrieving top-3 prompt-similar winning responses beats naive Self-ICL—but only modestly, showing that **personalization algorithms are still early and wide open**.

---

### A Single-User Workflow Worth Testing (Proposal)

> **Boundary note:** PersonalLLM (`2409.20296`) studies multi-user cold start across 10,000 simulated users—it does **not** run single-user fine-tuning ablations or prove a minimum pair count. The steps below are a **practitioner proposal** motivated by the paper's findings, not results reported by the authors.

1. **Test skipping demographic persona prompts:** Rather than relying on generic demographic framing ("you are talking to a startup CTO"), test explicit task instructions and real exemplars of your preferred style.
2. **Log real preference pairs from your own usage:** When you regenerate, heavily edit an output, or pick between two completions from different models, save `(prompt, chosen, rejected)`. Treat sample size (e.g., **200, 500, or 1,000** high-signal pairs) as an experimental variable rather than assuming a fixed threshold will generalize to your domain.
3. **Experiment with a lightweight personal reward proxy:** Score your logged pairs with 5–10 open reward models (or fit a small LoRA classifier) and solve for a personal weight vector $w$ to test **Best-of-N** reranking or synthetic data filtering. Check held-out ranking accuracy before trusting it for filtering.
4. **Compare Winning-Only ICL/RAG against weight-space preference tuning:** Winning-Only ICL requires **no additional training**, though retrieval and extra prompt tokens still incur inference latency and token cost on every request. Compare it against LoRA/QLoRA gradient updates (**DPO** `2305.18290`, **KTO** `2402.01306`, **SimPO** `2405.14734`, **GAP-DPO** `2610.00061`, or **Personalized GRPO** `2603.10009`) that can use negative/contrastive pairs directly.

#### Evaluation Plan (Before Calling Any Adapter "Better")
- **Blind A/B win rate on held-out prompts:** Freeze a held-out prompt set before training (e.g., 50–100 prompts never seen in ICL retrieval or DPO pairs). Randomize A/B presentation order and score blind against the unadapted (or system-prompted) baseline.
- **Wilson 95% lower confidence bound (LCB):** Don't trust raw win percentages on small samples. Compute the 95% Wilson LCB on your win rate—for example, **35/50 wins (70.0% raw)** has a **95% Wilson LCB of 56.2%**, whereas **40/50 (80.0%)** gives **67.0%**. Wait until the LCB clears 50% (and your practical switching margin) before shipping.
- **Prompt-type stratification (subjective vs. factual):** Split evaluation prompts into *subjective* (tone, writing, brainstorming, design trade-offs) and *factual/verifiable* (coding, math, extraction, QA). Verify that style gains on subjective prompts do not cause regressions on factual accuracy.
- **Style-collapse checks:** Audit outputs for length drift (always terse or always verbose), repetitive structural templates, sycophancy, and instruction override failures (confirming the model still obeys when you explicitly ask for a format *different* from your usual preference).

#### Illustrative Cost Model: Single-User QLoRA + DPO (`modeled`)

The table below gives an **illustrative cost model** (not measured benchmarks) for fine-tuning an **8B dense base model** with **4-bit NF4 QLoRA (`2305.14314`) + BF16 LoRA rank $r=16$** (~42M trainable params, ~84 MB BF16 adapter on disk) using **DPO (`2305.18290`)** for **3 epochs** at **`seq_len = 2,048`** combined tokens per preference pair (chosen + rejected). Compute is modeled at ~$8N$ FLOPs/token (policy forward + backward + frozen reference forward) with conservative QLoRA utilization: **1× RTX 4090** (330 TF BF16, 25% MFU, **$0.45/hr**), **1× A100-40GB** (312 TF BF16, 30% MFU, **$1.20/hr**), and **1× H100-80GB** (989 TF BF16, 30% MFU, **$2.50/hr**).

| Pair Count | Total Tokens (3 epochs × 2,048) | Modeled FLOPs ($8ND$) | 1× RTX 4090 ($0.45/hr) | 1× A100-40GB ($1.20/hr) | 1× H100-80GB ($2.50/hr) |
|---:|---:|---:|---:|---:|---:|
| **200 pairs** | 1.23M | $7.86 \times 10^{16}$ | ~16 min (**$0.12**) | ~14 min (**$0.28**) | ~4.4 min (**$0.18**) |
| **500 pairs** | 3.07M | $1.97 \times 10^{17}$ | ~40 min (**$0.30**) | ~35 min (**$0.70**) | ~11 min (**$0.46**) |
| **1,000 pairs** | 6.14M | $3.93 \times 10^{17}$ | ~79 min (**$0.60**) | ~70 min (**$1.40**) | ~22 min (**$0.92**) |

*Add 5–15 minutes of fixed startup, model-download, checkpointing, and held-out evaluation overhead per run (typically $0.10–$0.75 on a rented single GPU). Real wall-clock time varies with gradient checkpointing, sequence packing, and framework kernels; measure throughput on your own machine before budgeting larger sweeps.*

---

## Part 2: How Modern LLM Pretraining Actually Works (End-to-End)

The following diagram shows seven stages of building a language model.

```text
[1. Raw Web/Code/Math/Books]
        │  dedup, quality classifiers, synthetic rewrites, domain mixing
        ▼
[2. Tokenizer] ──► BPE / SuperBPE (or byte-level BLT / H-Net) ──► integer token IDs
        │
        ▼
[3. Architecture] ──► Embeddings ──► L × (RMSNorm → RoPE + GQA/MLA + QK-Norm → RMSNorm → SwiGLU / MoE) ──► LM Head
        │
        ▼
[4. Pretraining Loop] ──► Cross-Entropy Loss (Next-Token + optional MTP)
        │                 AdamW or Muon/SOAP + WSD LR schedule + BF16/FP8/FP4
        │                 FlashAttention-3/4 + FSDP/ZeRO + 3D Parallelism
        ▼
[5. Mid-Training / Annealing] ──► LR decays to ~0 on ultra-high-quality math/code/synthetic/long-context data
        │
        ▼
[6. Post-Training & RL] ──► SFT ──► Preference Alignment (DPO/SimPO/KTO) ──► Verifiable RL (GRPO/DAPO)
        │
        ▼
[7. Personalization] ──► Continued pretraining on personal corpus + LoRA/QLoRA + Personal DPO/KTO + Winning-Only ICL
```

### Stage 1: Pretraining Data
- **Raw crawl is mostly noise.** FineWeb (`2406.17557`), DCLM (`2406.11794`), Dolma (`2402.00159`), and Nemotron-CC (`2412.02595`) describe filtering and deduplication strategies. Test each change against the same held-out data before assigning it a compute gain.
- **The modern pipeline:** URL filtering → text extraction → language ID → heuristic filters → exact + fuzzy (MinHash LSH) deduplication → **model-based quality scoring** (e.g., FineWeb-Edu / DCLM fastText classifiers) → **synthetic rephrasing** (Nemotron-CC, Phi-1 `2306.11644`).
- **Two-stage curriculum (Annealing / Mid-training):** Popularized by MiniCPM (`2404.06395`), Llama 3 (`2407.21783`), and OLMo 2/3 (`2501.00656`, `2512.13961`). Train most tokens at constant LR on broad web data, then during the final 5–15% of tokens, anneal LR linearly/cosine to zero while shifting the mixture to ultra-clean math, code, QA, synthetic textbooks, and long-context documents.
- **Data mixing laws:** Use small proxy models (`DoReMi` `2305.10429`, `Data Mixing Laws` `2403.16952`) to tune domain weights before spending big compute.

### Stage 2: Tokenizers (Compression vs. Embedding Overhead)
- **Standard BPE (`1508.07909`, `2402.01035`):** Merges frequent byte pairs up to vocabulary size $V$. Today's frontier models use $V \approx 100\text{k}–256\text{k}$ (Llama 3: 128k, DeepSeek-V3: 128k, Qwen3: 151k, Gemma 3: 256k), following `Scaling Laws with Vocabulary` (`2407.13623`): larger models deserve larger vocabularies.
- **Rule of thumb:** ~3.8–4.2 English characters per token (~0.75 words/token) for modern 128k BPE.
- **Where the frontier is moving (2025–2026):**
  - **SuperBPE (`2503.13423`):** Relaxes the whitespace split partway through tokenizer training to learn multi-word "superwords", cutting token counts by up to **33%** and boosting 8B model benchmarks by +4–8% at fixed compute.
  - **Tokenizer-free models:** **Byte Latent Transformer (`2412.09871`, `2605.08044`)** groups raw bytes dynamically by next-byte entropy; **H-Net (`2507.07955`)** learns hierarchical chunking end-to-end inside the network.

### Stage 3: Modern Transformer Architecture (What Everyone Actually Uses in 2026)
Almost no one trains the 2017 vanilla Transformer anymore. The modern consensus block:
- **Pre-Norm with RMSNorm (`1910.07467`)** instead of Post-LayerNorm (faster, no mean subtraction).
- **QK-Norm (`2302.05442`, used in OLMo 2/3, Gemma 3, Qwen3):** Normalizes $Q$ and $K$ before dot-product attention to kill attention logit blowups and loss spikes.
- **RoPE (`2104.09864`) + YaRN (`2309.00071`):** Relative rotary embeddings enabling smooth context extension from 4K → 128K+.
- **Attention KV-Cache Compression:**
  - **GQA (`2305.13245`):** Share K/V heads across groups of Q heads (Llama 3, Qwen3, OLMo 3).
  - **MLA (`2405.04434`, DeepSeek-V2/V3):** Low-rank joint compression of K and V into a tiny latent vector—slashing KV cache by >90% while beating standard MHA.
  - **Hybrid Sliding-Window + Global Attention:** Gemma 3 (`2503.19786`) uses a **5:1 local-to-global** layer ratio.
- **SwiGLU MLP (`2002.05202`):** Gated 3-matrix feed-forward block with intermediate width $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$.
- **Fine-Grained MoE (`2401.06066`, `2412.19437`, `2507.20534`):** Decouples *total knowledge capacity* ($N_{\text{total}}$) from *per-token FLOPs* ($N_{\text{active}}$). DeepSeek-V3 runs 671B total / 37B active; Kimi K2 runs 1T total / 32B active, using auxiliary-loss-free load balancing.
- **Multi-Token Prediction (`2404.19737`, DeepSeek-V3):** Predict $t+1, t+2, \dots$ simultaneously for denser training signal and built-in speculative decoding.
- **Residual stream innovations (`2512.24880` mHC):** DeepSeek's late-2025 Manifold-Constrained Hyper-Connections widen the residual stream while projecting mixing matrices onto doubly stochastic manifolds (Sinkhorn-Knopp) to preserve identity-mapping stability.

### Stage 4: Optimizers, Schedules & Low Precision
- **AdamW (`1711.05101`)** was king for a decade, storing 2 FP32 moments per parameter (12 bytes/param for master weights + $m$ + $v$).
- **Muon (`2502.16982`, `2505.02222`, `2507.20534`, `2607.20548`) & SOAP (`2409.11321`):** Muon approximates the polar factor $UV^\top$ of 2D weight updates using 5 steps of a quintic Newton-Schulz polynomial (strongly compressing the singular-value spread without snapping all singular values strictly to 1). Moonlight reported **~2× compute efficiency over AdamW** in its compute-optimal scaling experiments. Measure the effect on your own training setup. Kimi K2 (`2507.20534`) scaled it to **1T parameters / 15.5T tokens** with **MuonClip (QK-clip)** and zero loss spikes.
- **μP (`2203.03466`):** Scales initialization and per-layer learning rates with width so hyperparameters tuned on a 40M proxy model transfer zero-shot to a 10B+ run.
- **WSD Schedule (`2404.06395`):** Warmup → Constant Stable plateau → Short Decay. Unlike Cosine decay, you don't have to guess the total token budget upfront—you can branch off checkpoints and anneal anytime.
- **Low-Precision Training (`2310.18313`, `2412.19437`, `2505.19115`):** BF16 was 2023; **FP8** (with fine-grained tile/block scaling, as in DeepSeek-V3) became standard on H100/H800 in 2024–2025; **FP4** (`2505.19115`) is pushing Blackwell-era training to 4-bit GEMMs.

### Stage 5: Scaling Laws (Chinchilla vs. Reality in 2026)
- **Chinchilla (`2203.15556`):** Minimizing *training* loss for a fixed compute budget $C \approx 6ND$ says train **$D \approx 20N$** tokens (~20 tokens per parameter).
- **Inference-Optimal Overtraining (`2401.00448`):** Real models are served millions of times. Training a smaller model far past Chinchilla pays off enormously at inference time:
  - Llama 3 8B (`2407.21783`): **15.6T tokens** = **1,950 tokens per parameter (~97.5× the 20-token Chinchilla baseline)** (using the rounded ~15T figure gives 1,875 tokens/param, ~93.8× Chinchilla)
  - SmolLM2 1.7B (`2502.02737`): **11T tokens** = **6,470 tokens/param** (~323× Chinchilla!)
  - Qwen3 (`2505.09388`): **36T tokens** across 0.6B–235B.
- **Data-Constrained Scaling (`2305.16264`, `2605.01640`):** Repeating unique data up to ~4 epochs incurs negligible degradation; beyond that, diminishing returns kick in fast unless you inject high-quality synthetic variations.
- **Precision Scaling (`2411.04330`):** Overtrained models suffer *more* from post-training quantization because more information is packed per parameter!

### Stage 6: Kernels & Distributed Systems
- **FlashAttention 1–4 (`2205.14135`, `2307.08691`, `2407.08608`, `2603.05451`):** Tiled SRAM attention eliminating $O(S^2)$ HBM materialization; FA3 exploits Hopper TMA/FP8 asynchrony, FA4 targets Blackwell asymmetric hardware pipelines.
- **3D Parallelism + FSDP/ZeRO (`1910.02054`, `2104.04473`, `2205.05198`, `2410.06511`):**
  - **DP / FSDP (ZeRO-3):** Shard weights, gradients, and optimizer states across GPUs.
  - **TP (Tensor Parallelism):** Split matrix multiplies inside a single NVLink node (typically 8 GPUs).
  - **PP (Pipeline Parallelism):** Split layers across nodes with interleaved 1F1B / DualPipe schedules.
  - **CP (Context Parallelism / Ring Attention `2310.01889`):** Split long sequences across GPUs.

### Stage 7: Post-Training & Verifiable RL (The Next Frontier Block)
- **SFT:** Teaches chat format, tool use, and style on 10k–1M curated conversations.
- **Offline Preference Alignment:** **DPO (`2305.18290`)**, **SimPO (`2405.14734`)**, **KTO (`2402.01306`)**, **ORPO (`2403.07691`)** align style and judgment without training a separate reward model.
- **RLVR (RL with Verifiable Rewards):** **GRPO (`2402.03300`)**, **DeepSeek-R1 (`2501.12948`)**, **DAPO (`2503.14476`)**, and **Dr. GRPO (`2503.20783`)** drop the critic network entirely, sample a group of completions per prompt, score them against deterministic verifiers (code tests, math checkers), and reinforce the winners—inducing self-correction and long chain-of-thought reasoning.

---

## Part 3: Decision Matrix for Building *Your* Personal LLM

Since you're still deciding on hardware/setup, here are the four realistic paths—and why **Path D (Hybrid)** usually gives the best learning-to-utility ratio:

| Path | What You Actually Train | Hardware & Cost | What You Learn | Useful as Daily Driver? |
|---|---|---|---|---|
| **A. Nano From-Scratch (Educational)** | 50M–150M param Transformer (RoPE, SwiGLU, GQA, QK-Norm, Muon) on 1B–3B tokens of FineWeb-Edu | Local Apple Silicon Mac (overnight–2 days) or 1× H100 ($10–$50) | **Hands-on practice with the core training loop**: tokenizer, data loader, loss curves, LR schedules, Muon vs. AdamW, FlashAttention, and scaling laws | No (coherently writes paragraphs, not an assistant) |
| **B. Small From-Scratch (Chinchilla–Overtrained)** | 500M–1.5B param model on 15B–100B tokens (FineWeb-Edu + code + synthetic) | 8× H100/H200 node for 1–5 days (~$400–$3,000) | Full distributed training (FSDP/TorchTitan), FP8, WSD annealing, mid-training, real eval tracking | Niche / local autocomplete / fast router |
| **C. Personalize an Open-Weight Base Model** | Start from Qwen3-8B/32B, Llama-3-8B, or OLMo-2/3-7B → Continued pretraining on personal corpus + QLoRA SFT + KTO/DPO/GAP-DPO on your preferences + PersonalLLM Winning-Only ICL | 1× 24–80GB GPU or Apple Silicon (MLX) ($5–$100) | Personalization, preference alignment, reward modeling, catastrophic forgetting trade-offs | **Yes — genuinely useful daily personal model** |
| **D. Hybrid (Recommended)** | **Weekend 1:** Train a 124M–300M model from scratch on FineWeb-Edu (compare AdamW vs Muon, track every FLOP & byte for your website).<br>**Weekend 2:** Take a strong 8B–32B open model and personalize it with your corpus + PersonalLLM preference loop + KTO/DPO LoRA. | ~$50–$250 total cloud GPU spend (or Mac + 1 rented H100) | **Both:** visceral understanding of pretraining *and* a genuinely useful personal LLM | **Yes** |

### Recommended Reading Order Inside This Library
1. **Start here for PersonalLLM:** `papers/09-personal-llm/2409.20296_personalllm.txt` → `2404.16019_prism-alignment-dataset.txt` → `2504.07070_survey-personalized-pluralistic-alignment.txt`
2. **Core pretraining intuition & numbers:** `05-scaling-laws/2203.15556_chinchilla-scaling-laws.txt` → `08-frontier-recipes/2502.02737_smollm2.txt` → `08-frontier-recipes/2501.00656_olmo-2.txt`
3. **Training efficiency studies:** `04-optimizers-and-precision/2502.16982_muon-is-scalable.txt` → `02-tokenizers/2503.13423_superbpe.txt` → `08-frontier-recipes/2412.19437_deepseek-v3.txt` → `08-frontier-recipes/2507.20534_kimi-k2.txt`
4. **Hardware reality:** `06-kernels-and-systems/2205.14135_flashattention.txt` → `06-kernels-and-systems/2410.06511_torchtitan.txt`

---

<!-- Generated bibliography -->
<p><em>Your model may learn your preferences. It will still suggest a meeting at 8 a.m.</em></p>
<p>Research credit belongs to the original authors linked below. Maintained by <a href="https://tryardent.com">Ardent</a>. <a href="https://openpretrain.ai/guides/">Interactive Guides</a> · <a href="https://openpretrain.ai/guides/#verification">Disclosure and checks</a> · <a href="https://openpretrain.ai/sitemap/">Site map</a> · <a href="https://openpretrain.ai/manifesto/">Manifesto</a> · <a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>
<details><summary>Sources on arXiv (67)</summary>
<ol>
<li>Rico Sennrich, Barry Haddow, Alexandra Birch (2015). <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units (arXiv 1508.07909)</a></li>
<li>Ilya Loshchilov, Frank Hutter (2017). <a href="https://arxiv.org/abs/1711.05101">Decoupled Weight Decay Regularization (arXiv 1711.05101)</a></li>
<li>Samyam Rajbhandari et al. (2019). <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054)</a></li>
<li>Biao Zhang, Rico Sennrich (2019). <a href="https://arxiv.org/abs/1910.07467">Root Mean Square Layer Normalization (arXiv 1910.07467)</a></li>
<li>Noam Shazeer (2020). <a href="https://arxiv.org/abs/2002.05202">GLU Variants Improve Transformer (arXiv 2002.05202)</a></li>
<li>Deepak Narayanan et al. (2021). <a href="https://arxiv.org/abs/2104.04473">Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv 2104.04473)</a></li>
<li>Jianlin Su et al. (2021). <a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding (arXiv 2104.09864)</a></li>
<li>Greg Yang et al. (2022). <a href="https://arxiv.org/abs/2203.03466">Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (arXiv 2203.03466)</a></li>
<li>Jordan Hoffmann et al. (2022). <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models (arXiv 2203.15556)</a></li>
<li>Vijay Korthikanti et al. (2022). <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)</a></li>
<li>Tri Dao et al. (2022). <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv 2205.14135)</a></li>
<li>Mostafa Dehghani et al. (2023). <a href="https://arxiv.org/abs/2302.05442">Scaling Vision Transformers to 22 Billion Parameters (arXiv 2302.05442)</a></li>
<li>Sang Michael Xie et al. (2023). <a href="https://arxiv.org/abs/2305.10429">DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining (arXiv 2305.10429)</a></li>
<li>Joshua Ainslie et al. (2023). <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (arXiv 2305.13245)</a></li>
<li>Tim Dettmers et al. (2023). <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs (arXiv 2305.14314)</a></li>
<li>Niklas Muennighoff et al. (2023). <a href="https://arxiv.org/abs/2305.16264">Scaling Data-Constrained Language Models (arXiv 2305.16264)</a></li>
<li>Rafael Rafailov et al. (2023). <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model (arXiv 2305.18290)</a></li>
<li>Suriya Gunasekar et al. (2023). <a href="https://arxiv.org/abs/2306.11644">Textbooks Are All You Need (arXiv 2306.11644)</a></li>
<li>Tri Dao (2023). <a href="https://arxiv.org/abs/2307.08691">FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv 2307.08691)</a></li>
<li>Bowen Peng et al. (2023). <a href="https://arxiv.org/abs/2309.00071">YaRN: Efficient Context Window Extension of Large Language Models (arXiv 2309.00071)</a></li>
<li>Hao Liu, Matei Zaharia, Pieter Abbeel (2023). <a href="https://arxiv.org/abs/2310.01889">Ring Attention with Blockwise Transformers for Near-Infinite Context (arXiv 2310.01889)</a></li>
<li>Houwen Peng et al. (2023). <a href="https://arxiv.org/abs/2310.18313">FP8-LM: Training FP8 Large Language Models (arXiv 2310.18313)</a></li>
<li>Nikhil Sardana et al. (2023). <a href="https://arxiv.org/abs/2401.00448">Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (arXiv 2401.00448)</a></li>
<li>Damai Dai et al. (2024). <a href="https://arxiv.org/abs/2401.06066">DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models (arXiv 2401.06066)</a></li>
<li>Luca Soldaini et al. (2024). <a href="https://arxiv.org/abs/2402.00159">Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (arXiv 2402.00159)</a></li>
<li>Gautier Dagan, Gabriel Synnaeve, Baptiste Rozière (2024). <a href="https://arxiv.org/abs/2402.01035">Getting the most out of your tokenizer for pre-training and domain adaptation (arXiv 2402.01035)</a></li>
<li>Kawin Ethayarajh et al. (2024). <a href="https://arxiv.org/abs/2402.01306">KTO: Model Alignment as Prospect Theoretic Optimization (arXiv 2402.01306)</a></li>
<li>Zhihong Shao et al. (2024). <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (arXiv 2402.03300)</a></li>
<li>Jiwoo Hong, Noah Lee, James Thorne (2024). <a href="https://arxiv.org/abs/2403.07691">ORPO: Monolithic Preference Optimization without Reference Model (arXiv 2403.07691)</a></li>
<li>Jiasheng Ye et al. (2024). <a href="https://arxiv.org/abs/2403.16952">Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance (arXiv 2403.16952)</a></li>
<li>Shengding Hu et al. (2024). <a href="https://arxiv.org/abs/2404.06395">MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (arXiv 2404.06395)</a></li>
<li>Fabian Gloeckle et al. (2024). <a href="https://arxiv.org/abs/2404.19737">Better &amp; Faster Large Language Models via Multi-token Prediction (arXiv 2404.19737)</a></li>
<li>DeepSeek-AI et al. (2024). <a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (arXiv 2405.04434)</a></li>
<li>Yu Meng, Mengzhou Xia, Danqi Chen (2024). <a href="https://arxiv.org/abs/2405.14734">SimPO: Simple Preference Optimization with a Reference-Free Reward (arXiv 2405.14734)</a></li>
<li>Jeffrey Li et al. (2024). <a href="https://arxiv.org/abs/2406.11794">DataComp-LM: In search of the next generation of training sets for language models (arXiv 2406.11794)</a></li>
<li>Guilherme Penedo et al. (2024). <a href="https://arxiv.org/abs/2406.17557">The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (arXiv 2406.17557)</a></li>
<li>Jay Shah et al. (2024). <a href="https://arxiv.org/abs/2407.08608">FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv 2407.08608)</a></li>
<li>Chaofan Tao et al. (2024). <a href="https://arxiv.org/abs/2407.13623">Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies (arXiv 2407.13623)</a></li>
<li>Aaron Grattafiori et al. (2024). <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models (arXiv 2407.21783)</a></li>
<li>Nikhil Vyas et al. (2024). <a href="https://arxiv.org/abs/2409.11321">SOAP: Improving and Stabilizing Shampoo using Adam (arXiv 2409.11321)</a></li>
<li>Thomas P. Zollo et al. (2024). <a href="https://arxiv.org/abs/2409.20296">PersonalLLM: Tailoring LLMs to Individual Preferences (arXiv 2409.20296)</a></li>
<li>Wanchao Liang et al. (2024). <a href="https://arxiv.org/abs/2410.06511">TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training (arXiv 2410.06511)</a></li>
<li>Tanishq Kumar et al. (2024). <a href="https://arxiv.org/abs/2411.04330">Scaling Laws for Precision (arXiv 2411.04330)</a></li>
<li>Dan Su et al. (2024). <a href="https://arxiv.org/abs/2412.02595">Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (arXiv 2412.02595)</a></li>
<li>Artidoro Pagnoni et al. (2024). <a href="https://arxiv.org/abs/2412.09871">Byte Latent Transformer: Patches Scale Better Than Tokens (arXiv 2412.09871)</a></li>
<li>DeepSeek-AI et al. (2024). <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report (arXiv 2412.19437)</a></li>
<li>Team OLMo et al. (2024). <a href="https://arxiv.org/abs/2501.00656">2 OLMo 2 Furious (arXiv 2501.00656)</a></li>
<li>DeepSeek-AI et al. (2025). <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv 2501.12948)</a></li>
<li>Loubna Ben Allal et al. (2025). <a href="https://arxiv.org/abs/2502.02737">SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model (arXiv 2502.02737)</a></li>
<li>Jingyuan Liu et al. (2025). <a href="https://arxiv.org/abs/2502.16982">Muon is Scalable for LLM Training (arXiv 2502.16982)</a></li>
<li>Alisa Liu et al. (2025). <a href="https://arxiv.org/abs/2503.13423">SuperBPE: Space Travel for Language Models (arXiv 2503.13423)</a></li>
<li>Qiying Yu et al. (2025). <a href="https://arxiv.org/abs/2503.14476">DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv 2503.14476)</a></li>
<li>Gemma Team et al. (2025). <a href="https://arxiv.org/abs/2503.19786">Gemma 3 Technical Report (arXiv 2503.19786)</a></li>
<li>Zichen Liu et al. (2025). <a href="https://arxiv.org/abs/2503.20783">Understanding R1-Zero-Like Training: A Critical Perspective (arXiv 2503.20783)</a></li>
<li>Essential AI et al. (2025). <a href="https://arxiv.org/abs/2505.02222">Practical Efficiency of Muon for Pretraining (arXiv 2505.02222)</a></li>
<li>An Yang et al. (2025). <a href="https://arxiv.org/abs/2505.09388">Qwen3 Technical Report (arXiv 2505.09388)</a></li>
<li>Brian Chmiel et al. (2025). <a href="https://arxiv.org/abs/2505.19115">FP4 All the Way: Fully Quantized Training of LLMs (arXiv 2505.19115)</a></li>
<li>Sukjun Hwang, Brandon Wang, Albert Gu (2025). <a href="https://arxiv.org/abs/2507.07955">Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (arXiv 2507.07955)</a></li>
<li>Kimi Team et al. (2025). <a href="https://arxiv.org/abs/2507.20534">Kimi K2: Open Agentic Intelligence (arXiv 2507.20534)</a></li>
<li>Team Olmo et al. (2025). <a href="https://arxiv.org/abs/2512.13961">Olmo 3 (arXiv 2512.13961)</a></li>
<li>Zhenda Xie et al. (2025). <a href="https://arxiv.org/abs/2512.24880">mHC: Manifold-Constrained Hyper-Connections (arXiv 2512.24880)</a></li>
<li>Ted Zadouri et al. (2026). <a href="https://arxiv.org/abs/2603.05451">FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv 2603.05451)</a></li>
<li>Jialu Wang et al. (2026). <a href="https://arxiv.org/abs/2603.10009">Personalized Group Relative Policy Optimization for Heterogenous Preference Alignment (arXiv 2603.10009)</a></li>
<li>Justin Lovelace et al. (2026). <a href="https://arxiv.org/abs/2605.01640">Prescriptive Scaling Laws for Data Constrained Training (arXiv 2605.01640)</a></li>
<li>Julie Kallini et al. (2026). <a href="https://arxiv.org/abs/2605.08044">Fast Byte Latent Transformer (arXiv 2605.08044)</a></li>
<li>Mikail Khona et al. (2026). <a href="https://arxiv.org/abs/2607.20548">SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales (arXiv 2607.20548)</a></li>
<li>Ruoming Jin et al. (2026). <a href="https://arxiv.org/abs/2610.00061">Gradient-Aligned Pair Selection for Personalized Preference Optimization (arXiv 2610.00061)</a></li>
</ol>
</details>
<!-- Generated bibliography -->
We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.
