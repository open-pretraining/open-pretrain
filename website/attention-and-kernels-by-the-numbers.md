---
title: "Attention & Kernels by the Numbers: GQA, MLA, NSA & FlashAttention 1–4"
subtitle: "KV-cache memory math, HBM bandwidth rooflines, FlashAttention from 200 to 1,613 TFLOPs/s, and hardware-aligned sparse attention."
series: "By the Numbers (Part 4 of 5)"
date: 2026-12-22
---

# Attention & Kernels by the Numbers: GQA, MLA, NSA & FlashAttention 1–4

> *Offline standalone edition — for the full interactive SVG labs, blueprints, and quizzes, see the canonical guides at [openpretrain.ai/guides/](https://openpretrain.ai/guides/).*

Standard self-attention has two notorious walls:
1. **Training wall ($O(S^2)$ HBM traffic):** Materializing the $S \times S$ attention score matrix in HBM kills GPU utilization long before compute runs out.
2. **Inference wall (KV-cache bloat):** At 128K context, the cached Keys and Values for a 70B MHA model are larger than the model weights themselves.

Solving both walls required co-designing **architecture** (GQA, MLA, sliding-window, NSA/MoBA) and **GPU kernels** (FlashAttention 1–4, Liger Kernel, ThunderKittens).

---

## 1. The KV-Cache Memory Equation

For a batch of $B$ sequences of length $S$ across $L$ layers in precision $p$ bytes (2 for BF16, 1 for FP8):

$$\text{KV Cache Bytes (MHA / GQA)} = 2 \cdot L \cdot n_{kv} \cdot d_{\text{head}} \cdot S \cdot B \cdot p$$

Compare how much VRAM a **single 131,072-token conversation** consumes on a ~70B–671B class model (BF16, $p=2$):

| Architecture | Paper | Per-Token KV Elements / Layer | KV Cache @ 128K Context (BF16) | Reduction vs. 80-layer MHA |
|---|---|---:|---:|---:|
| **Classic MHA** ($L=80, n_{kv}=64, d_h=128$) | `1706.03762` | 16,384 | **320.0 GiB** | 1.0× |
| **GQA-8 (Llama 3 70B)** ($L=80, n_{kv}=8, d_h=128$) | `2305.13245` | 2,048 | **40.0 GiB** | **8.0×** |
| **Illustrative Gemma 3-style 5:1 mix** ($L=60$, eight KV heads of width 128) | `2503.19786` | 2,048 with 50 layers capped at 1,024 tokens | **5.20 GiB** | **61.6×** |
| **MLA example** ($L=61, d_c=512, d_R=64$) | `2405.04434` | 576 | **8.58 GiB** | **37.3×** |

These are simplified cache layouts at different depths. The hybrid stores 50 × 1,024 + 10 × 131,072 positions, each with 2,048 two-byte values. Compared with 60 all-global GQA layers (30 GiB), that saves a factor of 5.77. The original DeepSeek-V2 report uses its own baseline for its 93.3% figure.

**Why DeepSeek MLA (`2405.04434`) was a watershed:** Instead of caching separate $K$ and $V$ matrices per head, MLA projects the hidden state into a single compressed latent vector $c_t^{KV} \in \mathbb{R}^{512}$ (plus a tiny 64-dim decoupled RoPE key). DeepSeek-V2 cut KV cache by **93.3%**, saved **42.5%** of training cost, and boosted maximum generation throughput **5.76×**.

---

## 2. FlashAttention 1 → 4: Chasing the Hardware Roofline

Every generation of NVIDIA GPUs scales **Tensor Core FLOPs** much faster than **HBM memory bandwidth** or **non-matmul (softmax/exp) throughput**:

| Kernel | Paper | Target GPU | Peak Achieved Attention Speed | Core Algorithmic / Hardware Trick |
|---|---|---|---:|---|
| **FlashAttention-1** | `2205.14135` | A100 | ~120–140 TFLOPs/s | Tiled online softmax in SRAM; never writes $S \times S$ to HBM ($O(S)$ memory). |
| **FlashAttention-2** | `2307.08691` | A100 | ~220 TFLOPs/s (~2× FA1) | Sequence-length parallelism + fewer non-matmul FLOPs + better warp partitioning. |
| **FlashAttention-3** | `2407.08608` | **H100 (Hopper)** | **740 TFLOPs/s** FP16 (75% util) · **1.2 PFLOPs/s** FP8 | Warp specialization, TMA asynchronous copy, GEMM/softmax overlap, incoherent FP8 (**2.6×** lower error). |
| **FlashAttention-4** | `2603.05451` | **B200 (Blackwell)** | **1,613 TFLOPs/s** BF16 (**71% util**) | Fully async UMMA + Tensor Memory (TMEM) pipelines solving asymmetric softmax vs. MMA scaling (**2.7×** over Triton). |

### Beyond Attention: Fused Kernels Everywhere Else
- **Liger Kernel (`2410.10989`):** Fused Triton kernels for RMSNorm, RoPE, SwiGLU, and Fused Linear Cross-Entropy (never materializes the huge `[B, S, V]` logit tensor in FP32!) → **+20% training throughput** and **-60% peak GPU memory** drop-in over standard Hugging Face PyTorch.
- **ThunderKittens (`2410.20399`):** Tile-centric CUDA DSL making H100/B200 warp-group tensor-core kernels ~10× shorter to write than raw PTX/CUTLASS while matching hand-tuned speed.
- **MegaBlocks (`2211.15841`):** Block-sparse MoE kernels eliminating token dropping and padding waste.

---

## 3. Natively Trainable Sparse & Sub-Quadratic Attention (2025–2026)

At 64K–1M tokens, even FlashAttention-4 is still $O(S^2)$ FLOPs. Four 2025–2026 architectures attack quadratic cost natively during pretraining:
1. **Native Sparse Attention — NSA (`2502.11089`, DeepSeek):** Combines coarse-grained compressed tokens + fine-grained top-k block selection + local sliding window—aligned directly to GPU tensor-core tiles for huge decoding, forward, and backward speedups at **64K context** while matching or beating full attention.
2. **MoBA — Mixture of Block Attention (`2502.13189`, Moonshot):** Applies MoE-style top-k routing to context blocks, seamlessly transitioning between full and sparse attention.
3. **State-Space & Linear Hybrids:** **Mamba-2 (`2405.21060`)**, **Gated DeltaNet (`2412.06464`)**, and **RWKV-7 (`2503.14456`)** achieve $O(1)$ per-token state size with linear $O(S)$ prefill—increasingly interleaved with a few full-attention layers for exact needle-in-a-haystack recall.
4. **Titans (`2501.00663`, Google):** Adds a neural long-term memory module that updates its weights via gradient surprise *at test time*, scaling past 2M-token contexts.

---

## Primary References (Archived in `papers/03-architectures/` & `papers/06-kernels-and-systems/`)
- GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), Gemma 3 (`2503.19786`), NSA (`2502.11089`), MoBA (`2502.13189`), Mamba-2 (`2405.21060`), Gated DeltaNet (`2412.06464`), Titans (`2501.00663`), RWKV-7 (`2503.14456`), FlashAttention 1–4 (`2205.14135`, `2307.08691`, `2407.08608`, `2603.05451`), Ring Attention (`2310.01889`), DeepSpeed-Ulysses (`2309.14509`), Liger Kernel (`2410.10989`), ThunderKittens (`2410.20399`), MegaBlocks (`2211.15841`), PagedAttention (`2309.06180`).

---

<!-- Generated bibliography -->
<p><em>Attention is expensive. The cache has kept the receipts.</em></p>
<p>Research credit belongs to the original authors linked below. Maintained by <a href="https://tryardent.com">Ardent</a>. <a href="https://openpretrain.ai/guides/attention-and-kernels/">Interactive Guides</a> · <a href="https://openpretrain.ai/guides/#verification">Disclosure and checks</a> · <a href="https://openpretrain.ai/sitemap/">Site map</a> · <a href="https://openpretrain.ai/manifesto/">Manifesto</a> · <a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>
<details><summary>Sources on arXiv (20)</summary>
<ol>
<li>Ashish Vaswani et al. (2017). <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need (arXiv 1706.03762)</a></li>
<li>Tri Dao et al. (2022). <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv 2205.14135)</a></li>
<li>Trevor Gale et al. (2022). <a href="https://arxiv.org/abs/2211.15841">MegaBlocks: Efficient Sparse Training with Mixture-of-Experts (arXiv 2211.15841)</a></li>
<li>Joshua Ainslie et al. (2023). <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (arXiv 2305.13245)</a></li>
<li>Tri Dao (2023). <a href="https://arxiv.org/abs/2307.08691">FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv 2307.08691)</a></li>
<li>Woosuk Kwon et al. (2023). <a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention (arXiv 2309.06180)</a></li>
<li>Sam Ade Jacobs et al. (2023). <a href="https://arxiv.org/abs/2309.14509">DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models (arXiv 2309.14509)</a></li>
<li>Hao Liu, Matei Zaharia, Pieter Abbeel (2023). <a href="https://arxiv.org/abs/2310.01889">Ring Attention with Blockwise Transformers for Near-Infinite Context (arXiv 2310.01889)</a></li>
<li>DeepSeek-AI et al. (2024). <a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (arXiv 2405.04434)</a></li>
<li>Tri Dao, Albert Gu (2024). <a href="https://arxiv.org/abs/2405.21060">Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (arXiv 2405.21060)</a></li>
<li>Jay Shah et al. (2024). <a href="https://arxiv.org/abs/2407.08608">FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv 2407.08608)</a></li>
<li>Pin-Lun Hsu et al. (2024). <a href="https://arxiv.org/abs/2410.10989">Liger Kernel: Efficient Triton Kernels for LLM Training (arXiv 2410.10989)</a></li>
<li>Benjamin F. Spector et al. (2024). <a href="https://arxiv.org/abs/2410.20399">ThunderKittens: Simple, Fast, and Adorable AI Kernels (arXiv 2410.20399)</a></li>
<li>Songlin Yang, Jan Kautz, Ali Hatamizadeh (2024). <a href="https://arxiv.org/abs/2412.06464">Gated Delta Networks: Improving Mamba2 with Delta Rule (arXiv 2412.06464)</a></li>
<li>Ali Behrouz, Peilin Zhong, Vahab Mirrokni (2024). <a href="https://arxiv.org/abs/2501.00663">Titans: Learning to Memorize at Test Time (arXiv 2501.00663)</a></li>
<li>Jingyang Yuan et al. (2025). <a href="https://arxiv.org/abs/2502.11089">Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (arXiv 2502.11089)</a></li>
<li>Enzhe Lu et al. (2025). <a href="https://arxiv.org/abs/2502.13189">MoBA: Mixture of Block Attention for Long-Context LLMs (arXiv 2502.13189)</a></li>
<li>Bo Peng et al. (2025). <a href="https://arxiv.org/abs/2503.14456">RWKV-7 &quot;Goose&quot; with Expressive Dynamic State Evolution (arXiv 2503.14456)</a></li>
<li>Gemma Team et al. (2025). <a href="https://arxiv.org/abs/2503.19786">Gemma 3 Technical Report (arXiv 2503.19786)</a></li>
<li>Ted Zadouri et al. (2026). <a href="https://arxiv.org/abs/2603.05451">FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv 2603.05451)</a></li>
</ol>
</details>
<!-- Generated bibliography -->
We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.
