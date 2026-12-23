---
title: "Optimizers by the Numbers: Why Muon & SOAP Are Replacing AdamW"
subtitle: "Bytes per parameter, Newton-Schulz FLOPs, 100M-token critical batch sizes, and the 2025–2026 matrix-optimizer revolution."
series: "By the Numbers (Part 2 of 5)"
date: 2026-12-22
---

# Optimizers by the Numbers: Why Muon & SOAP Are Replacing AdamW

For nearly a decade, **AdamW** (`arXiv:1711.05101`) was the unchallenged default of deep learning. Every serious LLM pretraining run—GPT-3, Chinchilla, Llama 1/2/3, DeepSeek-V3—used AdamW with $(\beta_1, \beta_2) = (0.9, 0.95)$.

In 2025–2026, that monopoly broke. Matrix-aware optimizers—specifically **Muon**, **SOAP**, and **Scion**—proved they don't just win on tiny toy benchmarks: they deliver **~1.5×–2× compute efficiency** at multi-billion and trillion-parameter scale, cut optimizer memory by **25%**, and survive **100M-token batch sizes** where AdamW degrades.

---

## 1. The Optimizer Memory & Compute Ledger

Why does an optimizer matter so much at scale? Because in standard BF16 mixed-precision training, **the optimizer consumes 75% of your static VRAM** (12 of 16 bytes/param for AdamW: FP32 master weights + $m$ + $v$).

| Optimizer | Paper(s) | State Stored per 2D Param | Static Training Bytes/Param (BF16) | Compute Efficiency vs. AdamW | Production Proof Point |
|---|---|---|---:|---:|---|
| **AdamW** | `1711.05101` | FP32 master + $m$ + $v$ | **16 bytes** | 1.0× (baseline) | Llama 3 405B, DeepSeek-V3 |
| **Lion** | `2302.06675` | FP32 master + $m$ (sign update) | **12 bytes** | ~1.0–1.15× | Lower memory, sensitive to LR/batch |
| **SOAP** | `2409.11321`, `2607.20548` | Adam in Shampoo's eigenbasis ($L, R, m, v$) | **16–18 bytes** | **~1.4×–1.7×** | NVIDIA 2026 multi-B / trillion-token runs |
| **Muon (+ AdamW on 1D/emb)** | `2502.16982`, `2505.02222` | FP32 master + $m$ (no $v$!) | **~12 bytes** | **~1.5×–2.0×** | Moonlight (3B/16B, 5.7T); **Kimi K2 (1T/32B, 15.5T)** |
| **DMuon / DMuon-2** | `2606.27153`, `2611.07084` | Distributed sharded Muon | **~12 bytes** | **~1.5×–2.0×** | **6.85×–163× faster optimizer step**, near-AdamW latency |
| **Scion / G-Scion** | `2502.07529`, `2610.17285` | Layer-wise norm-constrained LMO | **~12 bytes** | **~1.5×–2.0×** | Zero-shot hyperparameter transfer like μP |
| **FP8 Adam / Quantized Muon** | `2409.12517`, `2505.19115` | 8-bit / 4-bit moments | **~6–10 bytes** | 1.0×–2.0× | Scaling FP8 to 2T tokens (`Smooth-SwiGLU`, +34% throughput) |

---

## 2. Why Muon Works (And How Little Compute Newton-Schulz Actually Costs)

AdamW treats a weight matrix $W \in \mathbb{R}^{m \times n}$ as $m \times n$ independent scalar numbers. It normalizes every coordinate separately by $\sqrt{v_{ij}}$.

**Muon** (`arXiv:2502.16982`, `2505.13416`) treats $W$ as a **linear operator**. Instead of elementwise normalization, it takes the Nesterov momentum matrix $M$ and replaces it with its nearest **orthogonal matrix** (the polar factor $U V^T$ from SVD $M = U \Sigma V^T$)—equalizing all singular values to 1 so rare-but-important gradient directions aren't drowned out by a few dominant singular vectors.

### The Newton-Schulz FLOP Budget
Computing a full SVD every step would be prohibitively slow. Instead, Muon runs **5 iterations of a quintic Newton-Schulz polynomial** in BF16 on Tensor Cores:

$$X_{k+1} = a X_k + (b X_k X_k^T + c (X_k X_k^T)^2) X_k, \quad (a, b, c) = (3.4445,\; -4.7750,\; 2.0315)$$

How much extra compute does that cost per training step?
- One matrix multiply of size $(m \times n)$ with $m \le n$ in Newton-Schulz costs $O(m^2 n)$ FLOPs, done **once per optimizer step** (NOT per token!).
- Meanwhile, forward + backward on a batch of $B_{\text{tok}}$ tokens through that same weight matrix costs $6 \cdot B_{\text{tok}} \cdot m \cdot n$ FLOPs.
- **The ratio of Newton-Schulz FLOPs to forward/backward FLOPs:**

$$\frac{\text{FLOPs}_{\text{NS5}}}{\text{FLOPs}_{\text{fwd+bwd}}} \approx \frac{5 \cdot (2 m^2 n + 2 m^3 + 2 m^2 n)}{6 \cdot B_{\text{tok}} \cdot m \cdot n} \approx \frac{4 m}{B_{\text{tok}}}$$

Plug in real numbers for an **8B model** ($m = d = 4{,}096$) with a **4M-token batch** ($B_{\text{tok}} = 4 \times 10^6$):

$$\frac{4 \times 4{,}096}{4{,}000{,}000} \approx \mathbf{0.41\%\text{ extra FLOPs}}$$

You pay **< 1% extra FLOPs** (amortized across the batch) and get **~1.5×–2× fewer total training tokens/FLOPs** to reach the same validation loss—plus **25% less optimizer VRAM**!

---

## 3. Scaling Muon & SOAP to Trillions of Tokens (2025–2026 Breakthroughs)

Early Muon only worked on small GPT-2 speedruns. Four concrete engineering fixes turned it into a frontier-grade optimizer:

1. **Decoupled Weight Decay + Consistent RMS Update Scaling (`Moonlight`, `arXiv:2502.16982`):**
   - Scaling Muon updates by $0.2 \cdot \sqrt{\max(m, n)}$ matches AdamW's update RMS (~0.2–0.4) across rectangular matrices so hyperparameters transfer without retuning.
   - Proven on **Moonlight** (3B active / 16B total MoE trained on **5.7T tokens**), requiring **~0.52× the FLOPs** of compute-optimal AdamW (~2× compute efficiency).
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
