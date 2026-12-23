---
title: "Post-Training, RLVR & Personal LLMs by the Numbers"
subtitle: "Why post-training was 0.18% of DeepSeek-V3, how GRPO/DAPO/GSPO spend rollout FLOPs, and an illustrative cost model for PersonalLLM-inspired personalization (2409.20296)."
series: "By the Numbers (Part 5 of 5)"
date: 2026-12-22
---

# Post-Training, RLVR & Personal LLMs by the Numbers

> *Offline standalone edition — for the full interactive SVG labs, blueprints, and quizzes, see the canonical guides at [openpretrain.ai/guides/](https://openpretrain.ai/guides/) (including the standalone [Personalization](https://openpretrain.ai/guides/personalization/) guide).*

Pretraining gives a model world knowledge and language fluency—and costs millions. Post-training and personalization determine **how the model thinks, speaks, and serves you**—and for an individual human, cost **less than lunch**.

---

## 1. The Post-Training Cost Ladder

| Stage | Primary Papers | Typical Data Scale | Compute / Cost (8B–32B Model) | What Changes |
|---|---|---|---:|---|
| **SFT (Supervised Fine-Tuning)** | `2203.02155`, `2501.19393` (s1K: 1,000 rows!) | 1K – 1M examples | **$2 – $200** | Teaches chat format, tool use, reasoning style. |
| **Offline Preference (DPO / SimPO / KTO / ORPO)** | `2305.18290`, `2405.14734`, `2402.01306`, `2403.07691` | 500 – 100K pairs | **$5 – $150** | Aligns style, conciseness, judgment; **KTO** needs only unpaired thumbs-up/down. |
| **Verifiable RL (GRPO / DAPO / Dr. GRPO / GSPO)** | `2402.03300`, `2501.12948`, `2503.14476`, `2503.20783`, `2507.18071` | 10K – 200K verifiable prompts × $G$ rollouts | **$2K – $500K+** | Induces self-verification, backtracking, and long chain-of-thought reasoning. |
| **Personalization (QLoRA / DoRA + PersonalLLM)** | `2409.20296`, `2305.14314`, `2402.09353`, `2610.00061` | **200 – 1,000+ personal pairs** *(test range)* | **~$0.12 – $1.40** *(8B modeled compute; see Section 3)* | Adapts an open 8B–32B model to *your* idiosyncratic taste and corpus. |

---

## 2. RLVR Rollout Math: Why Reasoning RL Is Inference-Bound

In PPO (`1707.06347`), you keep 4 models in memory (Policy, Reference, Reward, Value Critic). **GRPO (`2402.03300`, `2501.12948`)** deletes the Value Critic and estimates advantages across a group of $G$ sampled completions per prompt:

$$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\})}$$

Where do the GPU hours go in RLVR? Start with the generated token count. The companion calculator assumes one update pass, 2N operations per generated token at 18% utilization and 6N per update token at 40%. That puts decoding at about 43% of modeled GPU-hours. Measure the actual share on your workload.
- Prompt batch $B_p = 512$, group size $G = 16$ completions/prompt, average reasoning trace $L_{\text{out}} = 4{,}096$ tokens:
  - **Tokens generated per single RL step:** $512 \times 16 \times 4{,}096 = \mathbf{33.5\text{M tokens/step}}$!
  - Across 1,000 RL steps, you generate **33.5 billion reasoning tokens** just to compute ~1,000 gradient updates.

### Key 2025–2026 RLVR Fixes in Our Archive
- **DAPO (`2503.14476`):** Hits **50% on AIME 2024** starting from Qwen2.5-32B base using 4 fixes: Clip-Higher (prevents entropy collapse), Dynamic Sampling (drops prompts where all $G$ rollouts get 0 or 1), Token-Level Policy Loss, and Overlong Reward Shaping.
- **Dr. GRPO (`2503.20783`):** Exposes length and difficulty bias in GRPO's advantage normalization; minimalist unbiased recipe hits **43.3% on AIME 2024 with a 7B base model**.
- **GSPO (`2507.18071`, Qwen3):** Shifts importance ratios from token-level to **sequence-level**, eliminating MoE routing collapse during RL.
- **s1 (`2501.19393`):** Proves just **1,000 curated traces + `"Wait"` budget forcing** unlocks test-time scaling on Qwen2.5-32B.
- **ProRL (`2505.24864`):** Shows prolonged RL with KL/reference resets genuinely expands out-of-distribution reasoning boundaries.

---

## 3. PersonalLLM (`arXiv:2409.20296`) by the Numbers

Columbia's ICLR 2025 paper **PersonalLLM** quantified why monolithic alignment and demographic persona prompting fall short in a simulated multi-user benchmark (the table separates **reported** paper metrics from single-user practitioner proposals):

| Metric Reported in `2409.20296` | Reported Value | Single-User Interpretation / Proposal |
|---|---:|---|
| Dataset size | **10,402 prompts** (9,402 train / 1,000 test) × **8 frontier LLMs** | Personalization lives among *equally strong* answers, not good-vs-bad pairs. |
| Base reward models ensembled | **10 RewardBench models** ($w \sim \text{Dirichlet}(\alpha = 0.05)$) | *Proposal:* test fitting a personal weight vector $w$ on your own pairwise choices (`src/personalize.py`) and verify held-out ranking accuracy. |
| Top-answer majority collapse | **~50%** (PersonalLLM) vs. **~90%** (PersonaHub prompting) | Demographic persona prompts are ~2× too homogeneous in the benchmark. |
| Prompts with ≥5 winning models | **~60%** (PersonalLLM) vs. **~30%** (Persona prompting) | Individual taste spans styles no single prompt template captures. |
| OpinionQA representativeness | **0.839** (beats baselines on **59/60** demographic groups) | Weighted reward ensembles model genuine human pluralism without stereotyping. |
| Best ICL strategy (`Llama-3-8B-Instruct`) | **Winning-Only ICL > Winning + Losing ICL** | Winning-Only ICL requires **no additional training**, though retrieval and extra prompt tokens still incur inference latency and token cost. *Proposal:* test negative pairs in weight space (**DPO / KTO / GAP-DPO**) and evaluate via blind A/B win rate on held-out prompts. |

### Illustrative Cost Model: Single-User QLoRA + DPO (`modeled`)

The table below gives an **illustrative cost model** (not measured benchmarks) for fine-tuning an **8B dense base model** with **4-bit NF4 QLoRA (`2305.14314`) + BF16 LoRA rank $r=16$** (~42M trainable params, ~84 MB BF16 adapter on disk) using **DPO (`2305.18290`)** for **3 epochs** at **`seq_len = 2,048`** combined tokens per preference pair (chosen + rejected). Compute is modeled at ~$8N$ FLOPs/token (policy forward + backward + frozen reference forward) with conservative QLoRA utilization: **1× RTX 4090** (330 TF BF16, 25% MFU, **$0.45/hr**), **1× A100-40GB** (312 TF BF16, 30% MFU, **$1.20/hr**), and **1× H100-80GB** (989 TF BF16, 30% MFU, **$2.50/hr**).

| Pair Count | Total Tokens (3 epochs × 2,048) | Modeled FLOPs ($8ND$) | 1× RTX 4090 ($0.45/hr) | 1× A100-40GB ($1.20/hr) | 1× H100-80GB ($2.50/hr) |
|---:|---:|---:|---:|---:|---:|
| **200 pairs** | 1.23M | $7.86 \times 10^{16}$ | ~16 min (**$0.12**) | ~14 min (**$0.28**) | ~4.4 min (**$0.18**) |
| **500 pairs** | 3.07M | $1.97 \times 10^{17}$ | ~40 min (**$0.30**) | ~35 min (**$0.70**) | ~11 min (**$0.46**) |
| **1,000 pairs** | 6.14M | $3.93 \times 10^{17}$ | ~79 min (**$0.60**) | ~70 min (**$1.40**) | ~22 min (**$0.92**) |

*Add 5–15 minutes of fixed startup, model-download, checkpointing, and held-out evaluation overhead per run (typically $0.10–$0.75 on a rented single GPU). Real wall-clock time varies with gradient checkpointing, sequence packing, and framework kernels; measure throughput on your own machine before budgeting larger sweeps.*

### Per-User Adapter Footprint & 2026 Personalization Papers (LoRA / QLoRA / DoRA / S-LoRA)
- A **rank-16 LoRA/DoRA adapter** on an **8B model** trains only **~20M–42M parameters** (~0.3%–0.5% of weights) = **~40–84 MB on disk**!
- **QLoRA (`2305.14314`)** drops 8B training VRAM from **128 GB+ → ~8–10 GB** (fits on a single consumer RTX 4090 or Apple Silicon Mac).
- **S-LoRA (`2311.03285`)** serves **thousands of per-user adapters concurrently** on a single GPU via unified paging.
- **2026 Personalization Frontier:** **GAP-DPO (`2610.00061`)** selects gradient-aligned preference pairs for maximum sample efficiency; **Personalized GRPO (`2603.10009`)** adapts group-relative RL to heterogeneous user profiles; **PluralLLM (`2503.09925`)** trains pluralistic preference models via federated learning without centralizing private user logs.

---

## Primary References (Archived in `papers/07-rl-and-post-training/` & `papers/09-personal-llm/`)
- PPO (`1707.06347`), InstructGPT (`2203.02155`), DPO (`2305.18290`), KTO (`2402.01306`), DeepSeekMath/GRPO (`2402.03300`), ORPO (`2403.07691`), SimPO (`2405.14734`), Scaling Test-Time Compute (`2408.03314`), DeepSeek-R1 (`2501.12948`), s1 (`2501.19393`), DAPO (`2503.14476`), Dr. GRPO (`2503.20783`), VAPO (`2504.05118`), ProRL (`2505.24864`), GSPO (`2507.18071`), PersonalLLM (`2409.20296`), PRISM (`2404.16019`), LoRA (`2106.09685`), QLoRA (`2305.14314`), DoRA (`2402.09353`), S-LoRA (`2311.03285`), PluralLLM (`2503.09925`), Personalized GRPO (`2603.10009`), GAP-DPO (`2610.00061`).

---

<!-- Generated bibliography -->
<p><em>The verifier passed eight rollouts. Seven of them had the right answer for the wrong reason.</em></p>
<p>Research credit belongs to the original authors linked below. Maintained by <a href="https://tryardent.com">Ardent</a>. <a href="https://openpretrain.ai/guides/post-training-and-personal-llms/">Interactive Guides</a> · <a href="https://openpretrain.ai/guides/#verification">Disclosure and checks</a> · <a href="https://openpretrain.ai/sitemap/">Site map</a> · <a href="https://openpretrain.ai/manifesto/">Manifesto</a> · <a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>
<details><summary>Sources on arXiv (24)</summary>
<ol>
<li>John Schulman et al. (2017). <a href="https://arxiv.org/abs/1707.06347">Proximal Policy Optimization Algorithms (arXiv 1707.06347)</a></li>
<li>Edward J. Hu et al. (2021). <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models (arXiv 2106.09685)</a></li>
<li>Long Ouyang et al. (2022). <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback (arXiv 2203.02155)</a></li>
<li>Tim Dettmers et al. (2023). <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs (arXiv 2305.14314)</a></li>
<li>Rafael Rafailov et al. (2023). <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model (arXiv 2305.18290)</a></li>
<li>Ying Sheng et al. (2023). <a href="https://arxiv.org/abs/2311.03285">S-LoRA: Serving Thousands of Concurrent LoRA Adapters (arXiv 2311.03285)</a></li>
<li>Kawin Ethayarajh et al. (2024). <a href="https://arxiv.org/abs/2402.01306">KTO: Model Alignment as Prospect Theoretic Optimization (arXiv 2402.01306)</a></li>
<li>Zhihong Shao et al. (2024). <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (arXiv 2402.03300)</a></li>
<li>Shih-Yang Liu et al. (2024). <a href="https://arxiv.org/abs/2402.09353">DoRA: Weight-Decomposed Low-Rank Adaptation (arXiv 2402.09353)</a></li>
<li>Jiwoo Hong, Noah Lee, James Thorne (2024). <a href="https://arxiv.org/abs/2403.07691">ORPO: Monolithic Preference Optimization without Reference Model (arXiv 2403.07691)</a></li>
<li>Hannah Rose Kirk et al. (2024). <a href="https://arxiv.org/abs/2404.16019">The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models (arXiv 2404.16019)</a></li>
<li>Yu Meng, Mengzhou Xia, Danqi Chen (2024). <a href="https://arxiv.org/abs/2405.14734">SimPO: Simple Preference Optimization with a Reference-Free Reward (arXiv 2405.14734)</a></li>
<li>Charlie Snell et al. (2024). <a href="https://arxiv.org/abs/2408.03314">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters (arXiv 2408.03314)</a></li>
<li>Thomas P. Zollo et al. (2024). <a href="https://arxiv.org/abs/2409.20296">PersonalLLM: Tailoring LLMs to Individual Preferences (arXiv 2409.20296)</a></li>
<li>DeepSeek-AI et al. (2025). <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv 2501.12948)</a></li>
<li>Niklas Muennighoff et al. (2025). <a href="https://arxiv.org/abs/2501.19393">s1: Simple test-time scaling (arXiv 2501.19393)</a></li>
<li>Mahmoud Srewa, Tianyu Zhao, Salma Elmalaki (2025). <a href="https://arxiv.org/abs/2503.09925">PluralLLM: Pluralistic Alignment in LLMs via Federated Learning (arXiv 2503.09925)</a></li>
<li>Qiying Yu et al. (2025). <a href="https://arxiv.org/abs/2503.14476">DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv 2503.14476)</a></li>
<li>Zichen Liu et al. (2025). <a href="https://arxiv.org/abs/2503.20783">Understanding R1-Zero-Like Training: A Critical Perspective (arXiv 2503.20783)</a></li>
<li>Yu Yue et al. (2025). <a href="https://arxiv.org/abs/2504.05118">VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks (arXiv 2504.05118)</a></li>
<li>Mingjie Liu et al. (2025). <a href="https://arxiv.org/abs/2505.24864">ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models (arXiv 2505.24864)</a></li>
<li>Chujie Zheng et al. (2025). <a href="https://arxiv.org/abs/2507.18071">Group Sequence Policy Optimization (arXiv 2507.18071)</a></li>
<li>Jialu Wang et al. (2026). <a href="https://arxiv.org/abs/2603.10009">Personalized Group Relative Policy Optimization for Heterogenous Preference Alignment (arXiv 2603.10009)</a></li>
<li>Ruoming Jin et al. (2026). <a href="https://arxiv.org/abs/2610.00061">Gradient-Aligned Pair Selection for Personalized Preference Optimization (arXiv 2610.00061)</a></li>
</ol>
</details>
<!-- Generated bibliography -->
We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.
