---
title: "Optimizers by the Numbers: Comparing Muon, SOAP and AdamW"
subtitle: "Bytes per parameter, Newton-Schulz FLOPs, 100M-token critical batch sizes, and the 2025–2026 matrix-optimizer revolution."
series: "By the Numbers (Part 2 of 5)"
date: 2026-12-22
---

# Optimizers by the Numbers: Comparing Muon, SOAP and AdamW

> *Offline standalone edition — for the full interactive SVG labs, blueprints, and quizzes, see the canonical guides at [openpretrain.ai/guides/](https://openpretrain.ai/guides/).*

AdamW, Muon and SOAP differ in memory use, update cost and the number of training tokens needed to reach a target loss. The [interactive comparator](optimizers.html) starts with equal token budgets. Its gain sliders let you test assumptions about token efficiency.

The table below gives rough ranges for different experimental settings. Measure validation loss and throughput on your own workload before applying a gain to a budget.

---

## 1. The Optimizer Memory & Compute Ledger

Why does an optimizer matter so much at scale? Because in standard BF16 mixed-precision training, **the optimizer consumes 75% of your static VRAM** (12 of 16 bytes/param for AdamW: FP32 master weights + $m$ + $v$).

| Optimizer | Paper(s) | State Stored per 2D Param | Static Training Bytes/Param (BF16) | Compute Efficiency vs. AdamW | Production Proof Point |
|---|---|---|---:|---:|---|
| **AdamW** | `1711.05101` | FP32 master + $m$ + $v$ | **16 bytes** | 1.0× (baseline) | Llama 3 405B, DeepSeek-V3 |
| **Lion** | `2302.06675` | FP32 master + $m$ (sign update) | **12 bytes** | ~1.0–1.15× | Lower memory, sensitive to LR/batch |
| **SOAP** | `2409.11321`, `2607.20548` | Adam ($m, v$) + shape-dependent Kronecker preconditioners & eigenbases ($L, Q_L, R, Q_R$) | **16+ bytes** *(shape-dependent)* | **~1.4×–1.7×** | NVIDIA 2026 multi-B / trillion-token runs |
| **Muon (+ AdamW on 1D/emb)** | `2502.16982`, `2505.02222` | FP32 master + $m$ (no $v$!) | **~12 bytes** | **~1.5×–2.0×** | Moonlight (3B/16B, 5.7T); **Kimi K2 (1T/32B, 15.5T)** |
| **DMuon / DMuon-2** | `2606.27153`, `2611.07084` | Distributed sharded Muon | **~12 bytes** | **~1.5×–2.0×** | **6.85×–163× faster optimizer step**, near-AdamW latency |
| **Scion / G-Scion** | `2502.07529`, `2610.17285` | Layer-wise norm-constrained LMO | **~12 bytes** | **~1.5×–2.0×** | Zero-shot hyperparameter transfer like μP |
| **FP8 Adam / Quantized Muon** | `2409.12517`, `2505.19115` | 8-bit / 4-bit moments | **~6–10 bytes** | 1.0×–2.0× | Scaling FP8 to 2T tokens (`Smooth-SwiGLU`, +34% throughput) |

---

## 2. Why Muon Works (And How Little Compute Newton-Schulz Actually Costs)

AdamW treats a weight matrix $W \in \mathbb{R}^{m \times n}$ as $m \times n$ independent scalar numbers. It normalizes every coordinate separately by $\sqrt{v_{ij}}$.

**Muon** (`arXiv:2502.16982`, `2505.13416`) treats $W$ as a **linear operator**. Its theoretical target is the nearest **orthogonal matrix** to the Nesterov momentum matrix $M$—the **ideal polar factor** $U V^\top$ from the SVD $M = U \Sigma V^\top$, which would equalize every nonzero singular value strictly to 1 so rare-but-important gradient directions aren't drowned out by a few dominant singular vectors.

### The 5-Step Quintic Newton-Schulz Approximation & FLOP Budget
Computing an exact SVD every step would be prohibitively slow. Instead, Muon approximates $U V^\top$ by normalizing $X_0 = M / \|M\|_F$ and running **5 iterations of a quintic Newton-Schulz polynomial** in BF16 on Tensor Cores:

$$X_{k+1} = a X_k + (b X_k X_k^\top + c (X_k X_k^\top)^2) X_k, \quad (a, b, c) = (3.4445,\; -4.7750,\; 2.0315)$$

Note the distinction between the ideal polar factor $U V^\top$ and this 5-step polynomial approximation: 5 iterations do **not** literally snap every singular value to 1. For example, on $\text{diag}(1.0, 0.05)$ (a **20:1** singular-value spread), 5 quintic iterations yield **$\approx 0.698$** and **$\approx 0.758$**—compressing the 20:1 spread down to **~1.09:1** without paying for an exact SVD.

How much extra compute does that cost per training step?
- One matrix multiply of size $(m \times n)$ with $m \le n$ in Newton-Schulz costs $O(m^2 n)$ FLOPs, done **once per optimizer step** (NOT per token!).
- Meanwhile, forward + backward on a batch of $B_{\text{tok}}$ tokens through that same weight matrix costs $6 \cdot B_{\text{tok}} \cdot m \cdot n$ FLOPs.
- **The ratio of Newton-Schulz FLOPs to forward/backward FLOPs:**

$$\frac{\text{FLOPs}_{\text{NS5}}}{\text{FLOPs}_{\text{fwd+bwd}}} \approx \frac{5 \cdot (2 m^2 n + 2 m^3 + 2 m^2 n)}{6 \cdot B_{\text{tok}} \cdot m \cdot n} \approx \frac{4 m}{B_{\text{tok}}}$$

Plug in real numbers for an **8B model** ($m = d = 4{,}096$) with a **4M-token batch** ($B_{\text{tok}} = 4 \times 10^6$):

$$\frac{4 \times 4{,}096}{4{,}000{,}000} \approx \mathbf{0.41\%\text{ extra FLOPs}}$$

This estimate depends on the matrix shape and batch size. Actual optimizer latency also depends on memory traffic and kernel efficiency. Each weight handled by Muon saves one FP32 buffer (4 bytes) relative to AdamW.

---

## 3. Scaling Muon & SOAP to Trillions of Tokens (2025–2026 Breakthroughs)

Early Muon only worked on small GPT-2 speedruns. Four concrete engineering fixes turned it into a frontier-grade optimizer:

1. **Decoupled Weight Decay + Consistent RMS Update Scaling (`Moonlight`, `arXiv:2502.16982`):**
   - Scaling Muon updates by $0.2 \cdot \sqrt{\max(m, n)}$ matches AdamW's update RMS (~0.2–0.4) across rectangular matrices so hyperparameters transfer without retuning.
   - The authors report **~2× compute efficiency** in compute-optimal scaling experiments. They also trained **Moonlight** (3B active / 16B total MoE) on **5.7T tokens**.
2. **QK-Clip for Zero Loss Spikes (`Kimi K2`, `arXiv:2507.20534`):**
   - Orthogonalized updates can drive attention logits $Q K^T / \sqrt{d_k}$ to explode at massive scale.
   - Kimi K2's **MuonClip** monitors maximum attention logits per head and rescales $W_Q, W_K$ whenever logits exceed threshold $\tau$, enabling a **1-trillion-parameter MoE (32B active)** to train across **15.5T tokens with zero loss spikes**.
3. **Massive Critical Batch Size Tolerance (`Practical Efficiency of Muon` `2505.02222`; NVIDIA `SOAP, Muon, and Beyond` `2607.20548`):**
   - Classic AdamW hits diminishing returns past its critical batch size (~4M–16M tokens).
   - NVIDIA's July 2026 study showed that SOAP (with per-step QR orthogonalization) and Muon remain stable and keep high data efficiency at **batch sizes up to 100M tokens**, unlocking far greater data-parallel cluster scaling.
4. **Eliminating Distributed Step Overhead (`DMuon` `2606.27153`, `DMuon-2` `2611.07084`, `MeqMuon` `2609.35701`, `MuonGS` `2610.37647`):**
   - Naive FSDP + Muon suffered from all-gathering full 2D matrices before running Newton-Schulz.
   - **DMuon** (June 2026) cut optimizer-step latency by **6.85×–163×** (**1.48×–3.01× faster end-to-end steps**), bringing distributed Muon to near-AdamW wall-clock overhead.

---

## 4. Schedules, μP & Low-Precision Training

- **WSD (Warmup-Stable-Decay, `2404.06395`, `2405.18392`):** Cosine decay forces you to lock in your exact token horizon $D$ before step 1. WSD holds LR flat for 85–90% of training, then decays via linear or $1 - \sqrt{t}$ curve over the final 10–15% on your highest-quality annealing mix. You can branch off *any* plateau checkpoint to test a new data mixture or extend training indefinitely.
- **μP (`2203.03466`) & Scion (`2502.07529`):** Tune learning rate and initialization on a **40M–100M proxy model** ($5) and transfer hyperparameters zero-shot to a **7B–70B run** ($500k+).
- **FP8 & FP4 Training (`2409.12517`, `2412.19437`, `2505.19115`, `2310.10537`):**
  - *Scaling FP8 to Trillion Tokens* (`2409.12517`) showed FP8 training can run cleanly for 100B tokens and then *suddenly explode* around 1T tokens due to SwiGLU weight alignment creating massive activation outliers—fixed via **Smooth-SwiGLU** (plus DeepSeek-V3's fine-grained 1×128 tile scaling).
  - *FP4 All the Way* (`2505.19115`) pushes NVFP4/MXFP4 fully quantized training across weights, activations, and gradients on 7B+ multi-trillion-token runs.

---

## 5. Practical Rule of Thumb (Implemented in `src/muon.py`)

If you are pretraining a model today:
1. Route all **2D hidden weight matrices** (`wq`, `wk`, `wv`, `wo`, SwiGLU `w_gate`, `w_up`, `w_down`) to **Muon** (`lr ≈ 0.02`, `momentum = 0.95`, Nesterov, RMS matching `0.2 * sqrt(max(m, n))`).
2. Route **embeddings, LM head, RMSNorm weights, and 1D vectors** to **AdamW** (`lr ≈ 3e-4`, `betas = (0.9, 0.95)`).
3. Enable **QK-Norm** (or **QK-Clip**) + **logit z-loss** (`1e-4`) + **WSD** schedule.

---

## Primary References (Archived in `papers/04-optimizers-and-precision/`)
- AdamW (`1711.05101`), μP (`2203.03466`), Lion (`2302.06675`), FP8-LM (`2310.18313`), MX Formats (`2310.10537`), WSD Scaling (`2405.18392`), Schedule-Free (`2405.15682`), AdEMAMix (`2409.03137`), SOAP (`2409.11321`), Scaling FP8 to Trillion Tokens (`2409.12517`), Cautious Optimizers (`2411.16085`), Scion (`2502.07529`), Muon is Scalable (`2502.16982`), Practical Efficiency of Muon (`2505.02222`), Gluon (`2505.13416`), FP4 All the Way (`2505.19115`), Kimi K2 (`2507.20534`), DMuon (`2606.27153`), SOAP/Muon/Beyond (`2607.20548`), MeqMuon (`2609.35701`), G-Scion (`2610.17285`), MuonGS (`2610.37647`), DMuon-2 (`2611.07084`).

---

<!-- Generated bibliography -->
<p><em>Adam remembers two moments. The lab notebook should remember the learning rate.</em></p>
<p>Research credit belongs to the original authors linked below. Maintained by <a href="https://tryardent.com">Ardent</a>. <a href="https://openpretrain.ai/guides/optimizers/">Interactive Guides</a> · <a href="https://openpretrain.ai/guides/#verification">Disclosure and checks</a> · <a href="https://openpretrain.ai/sitemap/">Site map</a> · <a href="https://openpretrain.ai/manifesto/">Manifesto</a> · <a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>
<details><summary>Sources on arXiv (25)</summary>
<ol>
<li>Ilya Loshchilov, Frank Hutter (2017). <a href="https://arxiv.org/abs/1711.05101">Decoupled Weight Decay Regularization (arXiv 1711.05101)</a></li>
<li>Greg Yang et al. (2022). <a href="https://arxiv.org/abs/2203.03466">Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (arXiv 2203.03466)</a></li>
<li>Xiangning Chen et al. (2023). <a href="https://arxiv.org/abs/2302.06675">Symbolic Discovery of Optimization Algorithms (arXiv 2302.06675)</a></li>
<li>Bita Darvish Rouhani et al. (2023). <a href="https://arxiv.org/abs/2310.10537">Microscaling Data Formats for Deep Learning (arXiv 2310.10537)</a></li>
<li>Houwen Peng et al. (2023). <a href="https://arxiv.org/abs/2310.18313">FP8-LM: Training FP8 Large Language Models (arXiv 2310.18313)</a></li>
<li>Shengding Hu et al. (2024). <a href="https://arxiv.org/abs/2404.06395">MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (arXiv 2404.06395)</a></li>
<li>Aaron Defazio et al. (2024). <a href="https://arxiv.org/abs/2405.15682">The Road Less Scheduled (arXiv 2405.15682)</a></li>
<li>Alexander Hägele et al. (2024). <a href="https://arxiv.org/abs/2405.18392">Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (arXiv 2405.18392)</a></li>
<li>Matteo Pagliardini, Pierre Ablin, David Grangier (2024). <a href="https://arxiv.org/abs/2409.03137">The AdEMAMix Optimizer: Better, Faster, Older (arXiv 2409.03137)</a></li>
<li>Nikhil Vyas et al. (2024). <a href="https://arxiv.org/abs/2409.11321">SOAP: Improving and Stabilizing Shampoo using Adam (arXiv 2409.11321)</a></li>
<li>Maxim Fishman et al. (2024). <a href="https://arxiv.org/abs/2409.12517">Scaling FP8 training to trillion-token LLMs (arXiv 2409.12517)</a></li>
<li>Kaizhao Liang et al. (2024). <a href="https://arxiv.org/abs/2411.16085">Cautious Optimizers: Improving Training with One Line of Code (arXiv 2411.16085)</a></li>
<li>DeepSeek-AI et al. (2024). <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report (arXiv 2412.19437)</a></li>
<li>Thomas Pethick et al. (2025). <a href="https://arxiv.org/abs/2502.07529">Training Deep Learning Models with Norm-Constrained LMOs (arXiv 2502.07529)</a></li>
<li>Jingyuan Liu et al. (2025). <a href="https://arxiv.org/abs/2502.16982">Muon is Scalable for LLM Training (arXiv 2502.16982)</a></li>
<li>Essential AI et al. (2025). <a href="https://arxiv.org/abs/2505.02222">Practical Efficiency of Muon for Pretraining (arXiv 2505.02222)</a></li>
<li>Artem Riabinin et al. (2025). <a href="https://arxiv.org/abs/2505.13416">Gluon: Making Muon &amp; Scion Great Again! (Bridging Theory and Practice of LMO-based Optimizers for LLMs) (arXiv 2505.13416)</a></li>
<li>Brian Chmiel et al. (2025). <a href="https://arxiv.org/abs/2505.19115">FP4 All the Way: Fully Quantized Training of LLMs (arXiv 2505.19115)</a></li>
<li>Kimi Team et al. (2025). <a href="https://arxiv.org/abs/2507.20534">Kimi K2: Open Agentic Intelligence (arXiv 2507.20534)</a></li>
<li>Vincent Chen et al. (2026). <a href="https://arxiv.org/abs/2606.27153">DMuon: Efficient Distributed Muon Training with Near-Adam Overhead (arXiv 2606.27153)</a></li>
<li>Mikail Khona et al. (2026). <a href="https://arxiv.org/abs/2607.20548">SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales (arXiv 2607.20548)</a></li>
<li>Chang-Wei Shi, Xu Wang, Wu-Jun Li (2026). <a href="https://arxiv.org/abs/2609.35701">MeqMuon: Matrix-Equilibrating Muon for LLM Pretraining (arXiv 2609.35701)</a></li>
<li>Hiroki Naganuma et al. (2026). <a href="https://arxiv.org/abs/2610.17285">Which Geometry on Which Layer? Measured Sign-Spectral Assignment in Mixed-Optimizer Training (arXiv 2610.17285)</a></li>
<li>Athanasios Glentis, Dawei Li, Mingyi Hong (2026). <a href="https://arxiv.org/abs/2610.37647">MuonGS: Pretraining LLMs with Relaxed Weight-Norm Control (arXiv 2610.37647)</a></li>
<li>Starrick Liu et al. (2026). <a href="https://arxiv.org/abs/2611.07084">DMuon-2: Scaling Matrix Optimizers in Data Parallelism with Topology-Aware Matrix Ownership and Communication (arXiv 2611.07084)</a></li>
</ol>
</details>
<!-- Generated bibliography -->
We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.
