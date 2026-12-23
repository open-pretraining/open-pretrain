---
title: "LLM Pretraining by the Numbers"
subtitle: "Estimate training budgets with equations, worked examples and published runs."
date: 2026-12-22
---

# LLM Pretraining by the Numbers

> *Offline standalone edition — for the full interactive SVG labs, blueprints, and quizzes, see the canonical guides at [openpretrain.ai/guides/](https://openpretrain.ai/guides/).*

Modern large language models feel mysterious until you put them on a spreadsheet. Underneath the hype, pretraining an LLM is governed by a surprisingly small set of physical and mathematical laws: how many floating-point operations a matrix multiply takes, how many bytes an optimizer keeps in HBM, how fast a GPU moves bits across NVLink, and how many unique tokens exist on the public internet.

This guide combines reported results with back-of-the-envelope estimates. The [interactive budget calculator](index.html) uses the same 6ND approximation as the examples below. Estimates depend on hardware utilization, context length and the training recipe.

---

## 1. Numbers Every Pretraining Engineer Should Know

| Quantity | Rule of Thumb | Why It Matters |
|---|---|---|
| **English text → tokens** | **~3.8–4.2 chars / token** (~0.75 words) | 1M tokens ≈ 750K words ≈ 10 novels. **SuperBPE** cuts token count by up to **33%**. |
| **Raw text storage (1T tokens)** | **~4 TB** uncompressed UTF-8 (~2 TB as `uint16` token IDs) | A 15T-token corpus is ~30 TB of tokenized integers on disk. |
| **Training FLOPs** | **$C \approx 6 N_{\text{active}} D$** | $2N$ forward + $4N$ backward per token. |
| **Chinchilla compute-optimal ratio** | **$D \approx 20 N$** tokens | Minimum training loss per FLOP; almost nobody stops here anymore. |
| **2025–2026 overtraining ratio** | **$D \approx 200 N \text{ to } 6{,}500 N$** | Small models are aggressively overtrained to slash inference cost (SmolLM2 1.7B: 6,470 tok/param). |
| **Static training VRAM (AdamW + BF16)** | **~16 bytes / parameter** | 2B weights + 2B grads + 4B FP32 master + 8B AdamW states ($m, v$), *before* activations. |
| **Static training VRAM (Muon + BF16)** | **~12 bytes / parameter** | Removing the second moment saves 4 bytes per Muon weight. AdamW weights still use 16 bytes each. |
| **H100 SXM peak dense compute** | **989 TFLOPs/s** (BF16) / **1,979 TFLOPs/s** (FP8) | 80 GB HBM3 @ 3.35 TB/s; 700 W TDP; ~$2–$3/hr rented. |
| **B200 SXM peak dense compute** | **~2,250 TFLOPs/s** (BF16) / **~4,500 TFLOPs/s** (FP8) | 192 GB HBM3e @ 8 TB/s; ~1,000 W TDP; FP4 tensor cores unlock ~9 PFLOPs/s. |
| **Realistic cluster MFU** | **35% – 55%** | Model FLOPs Utilization: real useful FLOPs / hardware peak. |
| **Data repetition cliff** | **~4 epochs** | Repeating unique data up to ~4× loses almost nothing; diminishing returns accelerate sharply after. |
| **Large-cluster failure rate** | **~7.8 unexpected interruptions / day** | Llama 3 405B on 16K H100s saw **419** unexpected interruptions in 54 days (**78%** hardware). |
| **Post-training share of total compute** | **< 1% – 5%** (pre-RLVR) | DeepSeek-V3 spent **2,664K** GPU-hrs pretraining vs. **5K** GPU-hrs post-training (**0.18%**). |

---

## 2. Tokens & Data: Where the Bytes Come From

Before a single matrix multiply happens, raw internet text is filtered, deduplicated, mixed, and compressed into integer token IDs.

### Compression & Vocabulary Math
- A modern BPE tokenizer with vocabulary $V \in [100\text{k}, 256\text{k}]$ encodes English prose at roughly **4 bytes per token**:
  - **Llama 3 & DeepSeek-V3:** $V = 128{,}000$
  - **Qwen3:** $V = 151{,}669$ (119 languages)
  - **Gemma 3:** $V = 262{,}144$
- Larger vocabularies shorten sequences (fewer attention steps and faster inference) at the cost of a larger embedding matrix ($V \times d_{\text{model}}$). *Scaling Laws with Vocabulary* (`arXiv:2407.13623`) shows optimal $V$ grows steadily with compute budget.
- **SuperBPE (`arXiv:2503.13423`)** breaks the whitespace barrier to learn multi-word "superwords": at $V = 200\text{k}$, it encodes text with **up to 33% fewer tokens**, yielding **+4.0% average accuracy across 30 benchmarks (+8.2% MMLU)** at 8B scale while cutting inference compute by **27%**.
- **Tokenizer-free alternatives** like Meta's **Byte Latent Transformer (`arXiv:2412.09871`)** and **H-Net (`arXiv:2507.07955`)** operate directly on raw UTF-8 bytes, allocating shorter patches to high-entropy text (code, math) and longer patches to predictable prose.

### How Much Data Is Enough?
- **The public web is noisy:** Raw Common Crawl contains hundreds of trillions of tokens (*DCLM* `2406.11794` starts from 240T), but aggressive heuristic + MinHash deduplication + model-based quality filtering (*FineWeb* `2406.17557`, *Nemotron-CC* `2412.02595`) typically leaves **10T–30T high-value unique tokens**.
- **Quality beats raw volume:** Compare filtered and unfiltered text at the same budget on held-out data. The benefit depends on the domains and quality of the starting corpus.
- **The 4-epoch rule (`arXiv:2305.16264`, `2605.01640`):** Repeating clean data up to **4 epochs** behaves almost identically to fresh data; past ~4 epochs, extra copies contribute rapidly decaying value unless diversified with synthetic rewrites.
- **Two-stage curriculum (Annealing / Mid-training):** Modern runs don't use one static dataset. Using a **Warmup-Stable-Decay (WSD)** schedule (*MiniCPM* `2404.06395`):
  - **90–95% of tokens:** Constant learning rate on broad web + code + books.
  - **Final 5–10% of tokens:** Decay learning rate to ~0 while shifting the mixture to ultra-clean math, code, synthetic textbooks, and long-context documents (*SmolLM2* decays from 10T→11T; *Olmo 3* runs 5.9T pretraining + 100B Dolmino mid-training).

---

## 3. Anatomy of a Parameter: Where the Weights Live

A modern dense decoder-only Transformer (Llama 3 / Qwen3 / OLMo 3 style: **RMSNorm + RoPE + GQA + QK-Norm + SwiGLU**) has $L$ identical layers of hidden dimension $d$, feed-forward width $d_{\text{ff}} \approx \frac{8}{3}d$, $n_q$ query heads, and $n_{kv}$ key/value heads ($g = n_q / n_{kv}$).

Per layer, the parameter count is:

$$N_{\text{layer}} = \underbrace{2 d^2 \left(1 + \frac{1}{g}\right)}_{\text{Attention } (W_Q, W_K, W_V, W_O)} + \underbrace{3 d \cdot d_{\text{ff}}}_{\text{SwiGLU MLP } (W_{\text{gate}}, W_{\text{up}}, W_{\text{down}})} + \underbrace{O(d)}_{\text{RMSNorms}}$$

With $d_{\text{ff}} = \frac{8}{3}d$ and standard GQA ($g = 4$):
- **Attention:** $2.5\,d^2$ parameters per layer (~**24%** of layer weights)
- **SwiGLU MLP:** $8.0\,d^2$ parameters per layer (~**76%** of layer weights)
- **Total per layer:** $\approx 10.5\,d^2$ (for classic MHA where $g=1$, it's $12\,d^2$)
- **Embeddings + LM head:** $V \times d$ if tied (small models), or $2 V d$ if untied (large models).

### Concrete Parameter Budgets Across Scales

| Model Scale | $L$ | $d$ | $V$ | Embeddings | Transformer Layers | Active / Total Params |
|---|---:|---:|---:|---:|---:|---|
| **Nano (124M)** | 12 | 768 | 50k (tied) | 38.6M (31%) | 85.3M (69%) | **124M / 124M** |
| **Small (1.7B, SmolLM2)** | 24 | 2,048 | 49k (tied) | 100M (6%) | 1.6B (94%) | **1.7B / 1.7B** |
| **Mid (8B, Llama 3)** | 32 | 4,096 | 128k (untied) | 1.05B (13%) | 7.0B (87%) | **8.0B / 8.0B** |
| **Large (70B, Llama 3)** | 80 | 8,192 | 128k (untied) | 2.1B (3%) | 68.5B (97%) | **70.6B / 70.6B** |
| **Frontier MoE (DeepSeek-V3)** | 61 | 7,168 | 128k | 1.8B | 256 routed + 1 shared experts/layer | **37B / 671B** (5.5% active) |
| **Frontier MoE (Kimi K2)** | 61 | 7,168 | 160k | ~2.3B | 384 routed + 1 shared experts/layer | **32B / 1,000B** (3.2% active) |

Notice two things immediately:
1. At nano scale (124M), **a third of your parameters are just the vocabulary table**.
2. At frontier scale, **Mixture-of-Experts (MoE)** decouples *knowledge storage* (671B–1,000B total params) from *per-token compute* (32B–37B active params)—an ~**18×–31× sparsity ratio**.

---

## 4. The Compute Equation: $C \approx 6ND$ and Compute Multipliers

Every linear projection $y = xW$ with parameter count $P$ requires **$2P$ FLOPs** in the forward pass (1 multiply + 1 add per weight):
- **Forward pass:** $2 N_{\text{active}}$ FLOPs per token
- **Backward pass:** $4 N_{\text{active}}$ FLOPs per token ($2N$ for activation gradients + $2N$ for weight gradients)
- **Total training compute (excluding quadratic attention term at moderate context):**

$$C \approx 6 \cdot N_{\text{active}} \cdot D$$

*(Add $+ 12 \cdot L \cdot d \cdot S \cdot D$ for self-attention when sequence length $S$ becomes comparable to or larger than $d$, e.g. 32K–128K context extension. Add another $+2 N_{\text{active}} D$ if using full activation checkpointing/recomputation.)*

### What $6ND$ Looks Like in Practice

| Scale | Active Params ($N$) | Tokens ($D$) | Total FLOPs ($6ND$) | Relative to GPT-2 Small |
|---|---:|---:|---:|---:|
| **Weekend Nano** | 124M | 2.5B | $1.86 \times 10^{18}$ | 0.25× |
| **Chinchilla 1B** | 1B | 20B | $1.2 \times 10^{20}$ | 16× |
| **SmolLM2 1.7B** | 1.7B | 11T | $1.12 \times 10^{23}$ | 15,000× |
| **Llama 3 8B** | 8B | 15.6T | $7.5 \times 10^{23}$ | 100,000× |
| **DeepSeek-V3 (671B MoE)** | 37B | 14.8T | $\sim 3.3 \times 10^{24}$ | 440,000× |
| **Llama 3 405B (Dense)** | 405B | 15.6T | **$3.8 \times 10^{25}$** | 5,000,000× |

### How to interpret hypothetical gains

The calculator starts at **1×**. For example, selecting 2.5× for filtering and 1.8× for Muon gives a hypothetical 4.5× baseline compute budget if both gains transfer independently. Neither training cost nor predicted runtime changes when you select these options.

The [Moonlight paper](https://arxiv.org/abs/2502.16982) reports roughly 2× compute efficiency versus AdamW in its compute-optimal scaling experiments. A different training budget, optimizer tuning or dataset can change that result. To test the combined effect, measure held-out loss for four runs with the same architecture and token budget.

| Data | AdamW | Muon |
|---|---|---|
| Original | Baseline | Optimizer change |
| Filtered | Data change | Both changes |

Compare FLOPs to reach a common loss on an identical evaluation set. Track throughput separately. Changing tokenizers also changes the unit of loss, so compare bits per byte on the same text in that case.

---

## 5. Memory Math: Why GPUs Run Out of VRAM

People often assume an 8B model in BF16 (2 bytes/param) needs 16 GB of VRAM to train. **Wrong—that's inference.** Standard mixed-precision **AdamW** training requires **16 bytes per parameter** of static memory *before storing a single activation*:

| Component | Precision | Bytes / Param | 1B Model | 8B Model | 70B Model |
|---|---|---:|---:|---:|---:|
| Model weights (for forward/backward) | BF16 | 2 | 2 GB | 16 GB | 140 GB |
| Gradients | BF16 | 2 | 2 GB | 16 GB | 140 GB |
| Master weights (optimizer copy) | FP32 | 4 | 4 GB | 32 GB | 280 GB |
| AdamW 1st moment ($m$) | FP32 | 4 | 4 GB | 32 GB | 280 GB |
| AdamW 2nd moment ($v$) | FP32 | 4 | 4 GB | 32 GB | 280 GB |
| **Static Total (AdamW)** | — | **16 bytes** | **16 GB** | **128 GB** | **1,120 GB** |
| **Static Total (Muon on 2D weights)** | — | **~12 bytes** | **~12 GB** | **~96 GB** | **~840 GB** |

### Plus Activations (The Silent Killer)
During the forward pass, PyTorch must cache intermediate tensors to compute gradients during backprop. Without activation checkpointing, activation memory per micro-batch scales linearly with batch size $B$, sequence length $S$, layers $L$, and hidden size $d$:

$$M_{\text{act}} \approx L \cdot B \cdot S \cdot d \cdot (34 + \dots) \text{ bytes} \quad \text{(with FlashAttention eliminating the } O(S^2) \text{ attention matrix)}$$

For an 8B model ($L=32, d=4096$) at $B=4, S=4096$, uncheckpointed activations add **~70+ GB** on top of the 128 GB static footprint!

### How Engineers Fit Big Models Into 80 GB GPUs
1. **FlashAttention (`2205.14135`):** Never writes the $S \times S$ attention matrix to HBM; reduces attention memory from $O(S^2)$ to $O(S)$.
2. **Selective Activation Recomputation (`2205.05198`):** Discard cheap-to-recompute activations and regenerate them in backward; cuts activation memory by ~5× for ~10–30% extra FLOPs.
3. **ZeRO / FSDP (`1910.02054`, `2410.06511`):** Shard optimizer states (ZeRO-1: 4× savings on opt states), gradients (ZeRO-2), and weights (ZeRO-3) across $N_{\text{GPU}}$ data-parallel ranks—turning 1,120 GB static memory across 64 GPUs into **17.5 GB/GPU**.
4. **3D Parallelism (`2104.04473`):** Combine Tensor Parallelism (intra-node NVLink, 8 GPUs) + Pipeline Parallelism (inter-node layers) + Context/Ring Parallelism (`2310.01889`) for 128K+ sequences.
5. **QLoRA (`2305.14314`, for post-training/personalization):** Freeze base weights in 4-bit NF4 (**0.5 bytes/param**) and train low-rank adapters (<1% of params), dropping an 8B model's training memory from **128 GB+ → ~6–10 GB**.

---

## 6. Hardware, Bandwidth & MFU: Turning Silicon Into FLOPs

A modern GPU is ridiculously fast at multiplying matrices and painfully slow at moving memory:

| GPU | BF16 Peak | FP8 Peak | HBM Capacity | HBM Bandwidth | Arithmetic Intensity Ridge (BF16) |
|---|---:|---:|---:|---:|---:|
| **RTX 4090** | 330 TFLOPs/s | 660 TFLOPs/s | 24 GB GDDR6X | 1.0 TB/s | 330 FLOPs/byte |
| **H100 SXM** | 989 TFLOPs/s | 1,979 TFLOPs/s | 80 GB HBM3 | 3.35 TB/s | 295 FLOPs/byte |
| **H200 SXM** | 989 TFLOPs/s | 1,979 TFLOPs/s | 141 GB HBM3e | 4.8 TB/s | 206 FLOPs/byte |
| **B200 SXM** | ~2,250 TFLOPs/s | ~4,500 TFLOPs/s | 192 GB HBM3e | 8.0 TB/s | ~281 FLOPs/byte |

**What "Arithmetic Intensity Ridge" means:** On an H100, you must perform **~295 floating-point operations for every byte you read from HBM** just to keep the tensor cores fed.
- Large dense matrix multiplies (with big batch sizes) easily clear 295 FLOPs/byte → **compute-bound** (good!).
- Elementwise ops (RMSNorm, RoPE, softmax, dropout) do 1–5 FLOPs/byte → **memory-bandwidth-bound** (bad—fuse them with `torch.compile` or Triton!).
- **Why FlashAttention mattered so much:**
  - **FlashAttention-3 (`2407.08608`)** exploits Hopper TMA asynchrony and warp specialization to reach **740 TFLOPs/s (75% utilization)** in BF16 and **1.2 PFLOPs/s** in FP8 on H100.
  - **FlashAttention-4 (`2603.05451`)** co-designs asymmetric pipelines for Blackwell, reaching **1,613 TFLOPs/s (71% utilization)** in BF16 on B200 (**2.7× faster than Triton**).

### Turning FLOPs Into Wall-Clock Time

$$\text{GPU-hours} = \frac{6 \cdot N_{\text{active}} \cdot D}{\text{Peak FLOPs/s} \times \text{MFU} \times 3600}$$

Example: **1B dense model on 20B tokens** ($1.2 \times 10^{20}$ FLOPs) on 1× H100 in BF16 (989 TFLOPs/s) at **45% MFU** (~445 TFLOPs/s sustained):

$$\frac{1.2 \times 10^{20}}{4.45 \times 10^{14} \times 3600} \approx \mathbf{74.9\text{ H100-hours}} \quad (\approx 9.4\text{ hours on an 8×H100 node, } \approx \$190\text{–}\$240)$$

### The Reality of Mega-Clusters: Hardware Breaks Constantly
At 16,384 GPUs, hardware failure stops being an edge case and becomes the main operational loop. In Meta's *Llama 3 Herd of Models* (`2407.21783`), during a **54-day snapshot** of training Llama 3 405B on 16K H100s:
- **419 unexpected interruptions** (~1 every 3 hours!)
- **78%** were confirmed or suspected hardware failures (GPUs, HBM3, NVLink, NICs, hosts)
- Only through automated fault detection, fast checkpoint recovery, and automated maintenance did Meta keep **>90% effective training time**.

---

## 7. Real Frontier & Open Runs Compared (2024–2026)

Look how far modern pretraining has moved beyond Chinchilla's $20N$ rule:

| Model (Paper) | Total / Active Params | Pretraining Tokens ($D$) | Tokens / Active Param | Optimizer & Precision | Reported Compute / Cost |
|---|---|---:|---:|---|---|
| **Chinchilla 70B** (`2203.15556`) | 70B / 70B | 1.4T | **20×** (1× Chinchilla) | AdamW, BF16 | ~5.8 × 10²³ FLOPs |
| **SmolLM2 1.7B** (`2502.02737`) | 1.7B / 1.7B | 11T | **6,470×** (323× Chinchilla) | AdamW + WSD, BF16 | 256 H100s |
| **Gemma 3 (1B–27B)** (`2503.19786`) | 1B / 4B / 12B / 27B | 2T / 4T / 12T / 14T | **519× – 2,000×** | 5:1 local/global attn | TPUv4/v5p |
| **OLMo 2 (7B–32B)** (`2501.00656`) | 7B / 13B / 32B | up to 6T | **188× – 570×** | AdamW + QK-Norm + Dolmino | Fully open recipe |
| **Olmo 3 (7B / 32B)** (`2512.13961`) | 7B / 32B | 5.9T + 100B mid | **188× – 857×** | Dolma 3 + Longmino + RL | Fully open lifecycle |
| **Llama 3 8B / 405B** (`2407.21783`) | 8B / 405B (dense) | 15.6T | **1,950 tok/param (~97.5× Chinchilla)** (8B; 1,875 tok/param or ~93.8× using rounded 15T) / **38.5×** (405B) | AdamW, BF16 | 405B: **3.8×10²⁵ FLOPs**, 16K H100s |
| **Qwen3 (0.6B–235B)** (`2505.09388`) | up to 235B / 22B MoE | **36T** | **1,636×** (A22B) | 119 langs, 3-stage | Dense + MoE |
| **DeepSeek-V3** (`2412.19437`) | 671B / 37B MoE | 14.8T | **400×** | AdamW, **FP8**, MLA, MTP | **2.788M H800-hrs ($5.576M)** |
| **Kimi K2** (`2507.20534`) | 1,000B / 32B MoE | 15.5T | **484×** | **MuonClip (QK-Clip)** | Zero loss spikes across 15.5T |

### Why Post-Training Is Almost Free (Comparatively)
From DeepSeek-V3's exact cost table (`2412.19437`, assuming $2/H800-hr):
- **Pretraining (14.8T tokens):** 2,664,000 GPU-hrs = **$5,328,000** (**95.55%**)
- **Context length extension (32K → 128K):** 119,000 GPU-hrs = **$238,000** (**4.27%**)
- **Post-training (SFT + RL):** 5,000 GPU-hrs = **$10,000** (**0.18%**)

*(Note: Frontier reasoning RL runs like DeepSeek-R1 and late-2025/2026 agentic RL have pushed post-training's share up significantly—often 5%–25% of total compute—but for a single-user personal LLM, post-training remains orders of magnitude cheaper than pretraining.)*

---

## 8. What Does It Actually Cost? (From Weekend Project to Frontier)

Illustrative estimates assume an H100 SXM at **$2.50/GPU-hour** and 45% BF16 utilization (about 445 TFLOPs/s). Your measured throughput may differ.

| Tier | Model & Tokens | Total FLOPs | H100-Hours (BF16) | Approx. Cloud Cost | What You Get |
|---|---|---:|---:|---:|---|
| **1. Educational Nano** | 124M × 2.5B (Chinchilla) | $1.9 \times 10^{18}$ | ~1.2 hrs | **~$2.92** | Working miniature LLM; hands-on practice with the core training loop, loss curves, AdamW vs. Muon, and tokenization. |
| **2. Serious Small** | 500M × 25B (50 tok/param) | $7.5 \times 10^{19}$ | ~47 hrs | **~$118** | Explore WSD annealing and auxiliary predictions. |
| **3. Chinchilla 1B** | 1B × 20B | $1.2 \times 10^{20}$ | ~75 hrs | **~$190 – $250** | Classic 1B baseline; ~9 hours on an 8×H100 box. |
| **4. Overtrained 1B** | 1B × 200B | $1.2 \times 10^{21}$ | ~750 hrs | **~$1,900 – $2,500** | Strong small model (good local autocomplete / router). |
| **5. Chinchilla 8B** | 8B × 160B | $7.7 \times 10^{21}$ | ~4,800 hrs | **~$12,000** | Solid 8B base, though well behind Llama 3 8B (15.6T tokens = 1,950 tok/param, ~97.5× the 20-token Chinchilla baseline). |
| **6. Overtrained 8B** | 8B × 5T | $2.4 \times 10^{23}$ | ~150,000 hrs | **~$375,000** | Competitive general 8B base model. |
| **7. Frontier MoE (DeepSeek-V3)** | 671B (37B active) × 14.8T | $\sim 3.3 \times 10^{24}$ | 2.79M H800-hrs | **$5.58M** (final run only) | Frontier open-weight model (excludes R&D, ablations, & failed runs). |
| **8. Frontier Dense (Llama 3 405B)** | 405B × 15.6T | $3.8 \times 10^{25}$ | ~20–30M+ H100-hrs | **$50M – $80M+** | Massive dense frontier run (amortized infra + power). |
| **Personalization (QLoRA + DPO/KTO)** | Existing 8B–32B base + 1K–50K personal examples | $\sim 10^{16}–10^{18}$ | **0.5 – 6 hrs** | **$1 – $20** | A genuinely useful personal model tailored to your voice, taste, and workflows. |

---

## 9. Copy-Paste Pretraining Calculator (Python)

The examples use decimal GB and reserve 20% of each 80 GB GPU. The Muon memory estimate is a lower bound for a hybrid optimizer.

```python
import math

def pretraining_budget(
    active_params_b: float,     # Active parameters in billions (e.g., 1.0 or 37.0)
    total_params_b: float,      # Total parameters in billions (same as active if dense)
    tokens_t: float,            # Training tokens in trillions (e.g., 0.02 = 20B)
    peak_tflops: float = 989.0, # H100 BF16=989, H100 FP8=1979, B200 BF16=2250
    mfu: float = 0.45,          # Realistic Model FLOPs Utilization (0.35 - 0.55)
    gpu_hour_usd: float = 2.50, # Rental price per GPU-hour
    optimizer: str = "adamw",   # "adamw" (16 B/p) or "muon" (~12 B/p)
):
    N_act = active_params_b * 1e9
    N_tot = total_params_b * 1e9
    D = tokens_t * 1e12

    flops = 6 * N_act * D
    sustained_flops_s = peak_tflops * 1e12 * mfu
    gpu_hours = flops / (sustained_flops_s * 3600)
    cost_usd = gpu_hours * gpu_hour_usd

    bytes_per_param = 16 if optimizer == "adamw" else 12
    static_vram_gb = (N_tot * bytes_per_param) / 1e9
    tok_per_active_param = D / N_act

    return {
        "total_flops": f"{flops:.2e}",
        "tokens_per_active_param": round(tok_per_active_param, 1),
        "chinchilla_multiple": round(tok_per_active_param / 20.0, 2),
        "gpu_hours": round(gpu_hours, 1),
        "est_cost_usd": round(cost_usd, 2),
        "static_vram_gb_no_activations": round(static_vram_gb, 1),
        "min_80gb_gpus_for_static_state": math.ceil(static_vram_gb / 64),
    }

# Examples:
# 124M Nano on 2.5B tokens:
print("Nano 124M:", pretraining_budget(0.123883776, 0.123883776, 0.0025165824))
# 1B Chinchilla on 20B tokens:
print("Chinchilla 1B:", pretraining_budget(1.0, 1.0, 0.02))
# 8B Overtrained on 1T tokens (H100 FP8):
print("8B x 1T (FP8):", pretraining_budget(8.0, 8.0, 1.0, peak_tflops=1979.0, mfu=0.40, optimizer="muon"))
```

---

## Primary References (All Archived Locally in `papers/`)

- **Scaling Laws:** Kaplan et al. (`2001.08361`), Hoffmann et al. / Chinchilla (`2203.15556`), Muennighoff et al. / Data-Constrained (`2305.16264`), Sardana et al. / Beyond Chinchilla (`2401.00448`), Ludziejewski et al. / Fine-Grained MoE (`2402.07871`), Kumar et al. / Precision Scaling (`2411.04330`), Prescriptive Data-Constrained (`2605.01640`).
- **Data & Tokenizers:** FineWeb (`2406.17557`), DCLM (`2406.11794`), Dolma (`2402.00159`), Nemotron-CC (`2412.02595`), Scaling Laws with Vocabulary (`2407.13623`), SuperBPE (`2503.13423`), Byte Latent Transformer (`2412.09871`, `2605.08044`), H-Net (`2507.07955`).
- **Optimizers & Precision:** AdamW (`1711.05101`), μP (`2203.03466`), SOAP (`2409.11321`), Muon is Scalable (`2502.16982`), Practical Efficiency of Muon (`2505.02222`), SOAP/Muon/Beyond (`2607.20548`), FP8-LM (`2310.18313`), FP4 All the Way (`2505.19115`).
- **Kernels & Systems:** FlashAttention 1–4 (`2205.14135`, `2307.08691`, `2407.08608`, `2603.05451`), Megatron-LM (`1909.08053`, `2104.04473`, `2205.05198`), ZeRO (`1910.02054`), TorchTitan (`2410.06511`), Ring Attention (`2310.01889`).
- **Frontier Recipes:** MiniCPM (`2404.06395`), Llama 3 (`2407.21783`), DeepSeek-V3 (`2412.19437`), OLMo 2 (`2501.00656`), SmolLM2 (`2502.02737`), Gemma 3 (`2503.19786`), Qwen3 (`2505.09388`), Kimi K2 (`2507.20534`), Olmo 3 (`2512.13961`).
- **Personalization:** PersonalLLM (`2409.20296`), PRISM (`2404.16019`), LoRA (`2106.09685`), QLoRA (`2305.14314`), GAP-DPO (`2610.00061`), Personalized GRPO (`2603.10009`).

---

<!-- Generated bibliography -->
<p><em>Our fallback for pretraining questions is long division.</em></p>
<p>Research credit belongs to the original authors linked below. Maintained by <a href="https://tryardent.com">Ardent</a>. <a href="https://openpretrain.ai/guides/pretraining/">Interactive Guides</a> · <a href="https://openpretrain.ai/guides/#verification">Disclosure and checks</a> · <a href="https://openpretrain.ai/sitemap/">Site map</a> · <a href="https://openpretrain.ai/manifesto/">Manifesto</a> · <a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>
<details><summary>Sources on arXiv (49)</summary>
<ol>
<li>Ilya Loshchilov, Frank Hutter (2017). <a href="https://arxiv.org/abs/1711.05101">Decoupled Weight Decay Regularization (arXiv 1711.05101)</a></li>
<li>Mohammad Shoeybi et al. (2019). <a href="https://arxiv.org/abs/1909.08053">Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)</a></li>
<li>Samyam Rajbhandari et al. (2019). <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054)</a></li>
<li>Jared Kaplan et al. (2020). <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models (arXiv 2001.08361)</a></li>
<li>Deepak Narayanan et al. (2021). <a href="https://arxiv.org/abs/2104.04473">Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv 2104.04473)</a></li>
<li>Edward J. Hu et al. (2021). <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models (arXiv 2106.09685)</a></li>
<li>Greg Yang et al. (2022). <a href="https://arxiv.org/abs/2203.03466">Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (arXiv 2203.03466)</a></li>
<li>Jordan Hoffmann et al. (2022). <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models (arXiv 2203.15556)</a></li>
<li>Vijay Korthikanti et al. (2022). <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)</a></li>
<li>Tri Dao et al. (2022). <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv 2205.14135)</a></li>
<li>Tim Dettmers et al. (2023). <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs (arXiv 2305.14314)</a></li>
<li>Niklas Muennighoff et al. (2023). <a href="https://arxiv.org/abs/2305.16264">Scaling Data-Constrained Language Models (arXiv 2305.16264)</a></li>
<li>Tri Dao (2023). <a href="https://arxiv.org/abs/2307.08691">FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv 2307.08691)</a></li>
<li>Hao Liu, Matei Zaharia, Pieter Abbeel (2023). <a href="https://arxiv.org/abs/2310.01889">Ring Attention with Blockwise Transformers for Near-Infinite Context (arXiv 2310.01889)</a></li>
<li>Houwen Peng et al. (2023). <a href="https://arxiv.org/abs/2310.18313">FP8-LM: Training FP8 Large Language Models (arXiv 2310.18313)</a></li>
<li>Nikhil Sardana et al. (2023). <a href="https://arxiv.org/abs/2401.00448">Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (arXiv 2401.00448)</a></li>
<li>Luca Soldaini et al. (2024). <a href="https://arxiv.org/abs/2402.00159">Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (arXiv 2402.00159)</a></li>
<li>Jakub Krajewski et al. (2024). <a href="https://arxiv.org/abs/2402.07871">Scaling Laws for Fine-Grained Mixture of Experts (arXiv 2402.07871)</a></li>
<li>Shengding Hu et al. (2024). <a href="https://arxiv.org/abs/2404.06395">MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (arXiv 2404.06395)</a></li>
<li>Hannah Rose Kirk et al. (2024). <a href="https://arxiv.org/abs/2404.16019">The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models (arXiv 2404.16019)</a></li>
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
<li>Loubna Ben Allal et al. (2025). <a href="https://arxiv.org/abs/2502.02737">SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model (arXiv 2502.02737)</a></li>
<li>Jingyuan Liu et al. (2025). <a href="https://arxiv.org/abs/2502.16982">Muon is Scalable for LLM Training (arXiv 2502.16982)</a></li>
<li>Alisa Liu et al. (2025). <a href="https://arxiv.org/abs/2503.13423">SuperBPE: Space Travel for Language Models (arXiv 2503.13423)</a></li>
<li>Gemma Team et al. (2025). <a href="https://arxiv.org/abs/2503.19786">Gemma 3 Technical Report (arXiv 2503.19786)</a></li>
<li>Essential AI et al. (2025). <a href="https://arxiv.org/abs/2505.02222">Practical Efficiency of Muon for Pretraining (arXiv 2505.02222)</a></li>
<li>An Yang et al. (2025). <a href="https://arxiv.org/abs/2505.09388">Qwen3 Technical Report (arXiv 2505.09388)</a></li>
<li>Brian Chmiel et al. (2025). <a href="https://arxiv.org/abs/2505.19115">FP4 All the Way: Fully Quantized Training of LLMs (arXiv 2505.19115)</a></li>
<li>Sukjun Hwang, Brandon Wang, Albert Gu (2025). <a href="https://arxiv.org/abs/2507.07955">Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (arXiv 2507.07955)</a></li>
<li>Kimi Team et al. (2025). <a href="https://arxiv.org/abs/2507.20534">Kimi K2: Open Agentic Intelligence (arXiv 2507.20534)</a></li>
<li>Team Olmo et al. (2025). <a href="https://arxiv.org/abs/2512.13961">Olmo 3 (arXiv 2512.13961)</a></li>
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
