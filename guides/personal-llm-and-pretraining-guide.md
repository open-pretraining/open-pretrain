# PersonalLLM (`arXiv:2409.20296`) & How Modern LLM Pretraining Actually Works

> **Purpose:** This guide does two things:
> 1. Unpacks **PersonalLLM** ([arXiv:2409.20296](https://arxiv.org/abs/2409.20296), Zollo et al., ICLR 2025) from the actual paper—what it is, what it isn't, and how its findings translate to training *your* personal LLM.
> 2. Walks end-to-end through the **modern LLM pretraining & post-training stack**—covering every layer Anthropic's Dec 2026 safeguards target (data, tokenizers, architectures, optimizers, scaling laws, kernels, and RL)—so you have the complete mental model and a concrete decision matrix for your own build.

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

### Key Empirical Findings From the Paper
- **Persona prompting is surprisingly homogeneous:** Prompting a reward model with 500 PersonaHub demographic personas gives the single top answer a majority vote on ~90% of prompts, and $\ge 5$ distinct answers get a vote on only ~30% of prompts. PersonalLLM's reward ensembles drop the majority-vote rate to ~50% and double answer diversity (~60% of prompts have $\ge 5$ distinct winners).
- **Surprisingly representative of real humans:** On OpinionQA, PersonalLLM's simulated population hits a **0.839** representativeness score (outperforming GPT-3.5/AI21 baselines on **59 of 60** demographic groups) without demographic stereotyping.
- **Subjectivity varies by prompt:** Regression over semantic/syntactic features shows users aren't just splitting on length or bullet points; subjective prompts (*imagine, opinion, poem*) have far higher preference entropy than factual ones (*who, when, where*)—so a personal LLM must learn both *how* and *when* to personalize.
- **Counterintuitive ICL finding (Llama-3-8B-Instruct):**
  - **Winning-Only in-context examples beat Winning + Losing examples.** Current instruction-tuned LLMs struggle to contrast negative examples cleanly in-context and can accidentally absorb traits from the losing text.
  - However, when *only* losing examples are shown, labeling them accurately as "Disliked" outperforms mislabeling them as "Liked"—so the model does extract some negative signal.
- **Cross-user meta-learning (cold start):** Representing a user as the mean embedding difference $\frac{1}{m}\sum (\text{emb}(y_{\text{win}}) - \text{emb}(y_{\text{lose}}))$ (using `stella_en_400M_v5`), finding the top-20 nearest users in a 10,000-user database, and retrieving top-3 prompt-similar winning responses beats naive Self-ICL—but only modestly, proving that **personalization algorithms are still early and wide open**.

### How to Flip PersonalLLM for *Your* Single-User Personal LLM
The paper simulates 10,000 users to study multi-user cold start. For **one human (you)** building a personal LLM, the takeaways invert cleanly:
1. **Skip demographic persona prompts.** Telling a model "you are talking to a startup CTO" is weak and generic.
2. **Collect real preference pairs from your own usage.** Every time you regenerate, edit an output, or pick between two completions from different models (just like PersonalLLM's 8-model setup!), save `(prompt, chosen, rejected)`. Even **200–1,000 high-signal pairs** is enough to move a model sharply toward your taste.
3. **Fit a tiny personal reward proxy (the PersonalLLM equation in reverse):** Score your 200+ pairs with 5–10 open reward models (or train a small LoRA classifier) and solve for your personal weight vector $w$. Now you can automatically rank candidate generations (**Best-of-N**) or filter synthetic training data to match *your* taste!
4. **Use Winning-Only ICL/RAG at inference time, and DPO/SimPO/KTO/GAP-DPO in weight space.** In-context learning works best with positive exemplars of *your* preferred style; negative/contrastive signal works much better via gradient updates (DPO, KTO, SimPO, or 2026's **GAP-DPO** `2610.00061` / **Personalized GRPO** `2603.10009`).

---

## Part 2: How Modern LLM Pretraining Actually Works (End-to-End)

Everything Anthropic announced blocking or training-degrading maps 1-to-1 onto the seven stages of building an LLM from raw bytes to a deployed assistant:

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

### Stage 1: Pretraining Data (The Biggest Compute Multiplier)
- **Raw crawl is mostly noise.** FineWeb (`2406.17557`), DCLM (`2406.11794`), Dolma (`2402.00159`), and Nemotron-CC (`2412.02595`) show that **data filtering + deduplication + quality classifiers** routinely act as a **2×–5× compute multiplier** over raw Common Crawl.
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

### Stage 4: Optimizers, Schedules & Low Precision (2025–2026's Biggest Compute Multipliers)
- **AdamW (`1711.05101`)** was king for a decade, storing 2 FP32 moments per parameter (12 bytes/param for master weights + $m$ + $v$).
- **Muon (`2502.16982`, `2505.02222`, `2507.20534`, `2607.20548`) & SOAP (`2409.11321`):** The defining optimizer shift of 2025–2026. Muon applies Newton-Schulz orthogonalization to 2D weight updates, delivering **~2× compute efficiency over AdamW**, higher critical batch sizes, and lower optimizer memory. Kimi K2 (`2507.20534`) scaled it to **1T parameters / 15.5T tokens** with **MuonClip (QK-clip)** and zero loss spikes.
- **μP (`2203.03466`):** Scales initialization and per-layer learning rates with width so hyperparameters tuned on a 40M proxy model transfer zero-shot to a 10B+ run.
- **WSD Schedule (`2404.06395`):** Warmup → Constant Stable plateau → Short Decay. Unlike Cosine decay, you don't have to guess the total token budget upfront—you can branch off checkpoints and anneal anytime.
- **Low-Precision Training (`2310.18313`, `2412.19437`, `2505.19115`):** BF16 was 2023; **FP8** (with fine-grained tile/block scaling, as in DeepSeek-V3) became standard on H100/H800 in 2024–2025; **FP4** (`2505.19115`) is pushing Blackwell-era training to 4-bit GEMMs.

### Stage 5: Scaling Laws (Chinchilla vs. Reality in 2026)
- **Chinchilla (`2203.15556`):** Minimizing *training* loss for a fixed compute budget $C \approx 6ND$ says train **$D \approx 20N$** tokens (~20 tokens per parameter).
- **Inference-Optimal Overtraining (`2401.00448`):** Real models are served millions of times. Training a smaller model far past Chinchilla pays off enormously at inference time:
  - Llama 3 8B: **15T tokens** = **1,875 tokens/param** (~94× Chinchilla!)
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
| **A. Nano From-Scratch (Educational)** | 50M–150M param Transformer (RoPE, SwiGLU, GQA, QK-Norm, Muon) on 1B–3B tokens of FineWeb-Edu | Local Apple Silicon Mac (overnight–2 days) or 1× H100 ($10–$50) | **100% of pretraining mechanics**: tokenizer, data loader, loss curves, LR schedules, Muon vs AdamW, FlashAttention, scaling laws | No (coherently writes paragraphs, not an assistant) |
| **B. Small From-Scratch (Chinchilla–Overtrained)** | 500M–1.5B param model on 15B–100B tokens (FineWeb-Edu + code + synthetic) | 8× H100/H200 node for 1–5 days (~$400–$3,000) | Full distributed training (FSDP/TorchTitan), FP8, WSD annealing, mid-training, real eval tracking | Niche / local autocomplete / fast router |
| **C. Personalize an Open-Weight Base Model** | Start from Qwen3-8B/32B, Llama-3-8B, or OLMo-2/3-7B → Continued pretraining on personal corpus + QLoRA SFT + KTO/DPO/GAP-DPO on your preferences + PersonalLLM Winning-Only ICL | 1× 24–80GB GPU or Apple Silicon (MLX) ($5–$100) | Personalization, preference alignment, reward modeling, catastrophic forgetting trade-offs | **Yes — genuinely useful daily personal model** |
| **D. Hybrid (Recommended)** | **Weekend 1:** Train a 124M–300M model from scratch on FineWeb-Edu (compare AdamW vs Muon, track every FLOP & byte for your website).<br>**Weekend 2:** Take a strong 8B–32B open model and personalize it with your corpus + PersonalLLM preference loop + KTO/DPO LoRA. | ~$50–$250 total cloud GPU spend (or Mac + 1 rented H100) | **Both:** visceral understanding of pretraining *and* a genuinely useful personal LLM | **Yes** |

### Recommended Reading Order Inside This Library
1. **Start here for PersonalLLM:** `papers/09-personal-llm/2409.20296_personalllm.txt` → `2404.16019_prism-alignment-dataset.txt` → `2504.07070_survey-personalized-pluralistic-alignment.txt`
2. **Core pretraining intuition & numbers:** `05-scaling-laws/2203.15556_chinchilla-scaling-laws.txt` → `08-frontier-recipes/2502.02737_smollm2.txt` → `08-frontier-recipes/2501.00656_olmo-2.txt`
3. **2025–2026 "compute multipliers" (what Anthropic is scared of):** `04-optimizers-and-precision/2502.16982_muon-is-scalable.txt` → `02-tokenizers/2503.13423_superbpe.txt` → `08-frontier-recipes/2412.19437_deepseek-v3.txt` → `08-frontier-recipes/2507.20534_kimi-k2.txt`
4. **Hardware reality:** `06-kernels-and-systems/2205.14135_flashattention.txt` → `06-kernels-and-systems/2410.06511_torchtitan.txt`
