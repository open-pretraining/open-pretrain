#!/usr/bin/env python3
"""
Curated arXiv research library fetcher for LLM pretraining, architectures,
tokenizers, optimizers, scaling laws, GPU kernels, RL/post-training, and PersonalLLM.

Usage:
  python3 scripts/fetch_papers.py --verify-only
  python3 scripts/fetch_papers.py
  python3 scripts/fetch_papers.py --add 2501.12948 --category 07-rl-and-post-training
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "papers"
MANIFEST_PATH = ROOT / "manifest.json"
CATALOG_PATH = ROOT / "CATALOG.md"

USER_AGENT = "pretraining-research-library/1.0 (personal academic archival script)"

CATEGORIES = {
    "01-pretraining-data": {
        "title": "Pretraining Data, Filtering, Mixing & Curricula",
        "anthropic_status": "Explicitly blocked on next Opus (all model sizes)",
        "description": "Web-scale filtering, deduplication, data mixtures, synthetic data, and annealing/mid-training corpora.",
    },
    "02-tokenizers": {
        "title": "Tokenizers, Subwords, Byte-Level & Dynamic Chunking",
        "anthropic_status": "Explicitly blocked on next Opus (all model sizes)",
        "description": "BPE, SuperBPE, vocabulary scaling, tokenizer efficiency, Byte Latent Transformer (BLT), and H-Net.",
    },
    "03-architectures": {
        "title": "Model Architectures, Attention, MoE & State-Space Hybrids",
        "anthropic_status": "Blocked on next Opus + degraded via training changes since Fable 5.2",
        "description": "Core transformer blocks, RoPE/YaRN, GQA/MLA, SwiGLU, RMSNorm, QK-Norm, MoE, Mamba-2, Multi-Token Prediction, and mHC.",
    },
    "04-optimizers-and-precision": {
        "title": "Optimizers, Schedules, Parameterization & Low-Precision Training",
        "anthropic_status": "Explicitly blocked on next Opus (all model sizes)",
        "description": "AdamW, Muon, SOAP, AdEMAMix, Schedule-Free, WSD, muP, FP8/FP4 training, and large-batch stability.",
    },
    "05-scaling-laws": {
        "title": "Scaling Laws & Compute Multipliers",
        "anthropic_status": "Explicitly blocked on next Opus (all model sizes)",
        "description": "Kaplan, Chinchilla, inference-optimal overtraining, data-constrained scaling, MoE scaling, precision scaling, and vocabulary scaling.",
    },
    "06-kernels-and-systems": {
        "title": "GPU Kernels, Attention IO-Awareness & Distributed Training",
        "anthropic_status": "Degraded via training changes since Fable 5.2 (blocks possible later)",
        "description": "FlashAttention 1-4, Ring Attention, Megatron-LM, ZeRO, Activation Recomputation, and TorchTitan.",
    },
    "07-rl-and-post-training": {
        "title": "RL, Reasoning, Alignment & Test-Time Compute",
        "anthropic_status": "Flagged for future blocks ('possibly including on RL work')",
        "description": "PPO, InstructGPT, DPO, SimPO, KTO, ORPO, GRPO/DeepSeekMath, DeepSeek-R1, DAPO, Dr. GRPO, and test-time compute scaling.",
    },
    "08-frontier-recipes": {
        "title": "End-to-End Frontier Pretraining Technical Reports",
        "anthropic_status": "Crosses every blocked & degraded category",
        "description": "Complete open/semi-open pretraining blueprints with real FLOPs, GPU-hours, data mixes, and stability lessons.",
    },
    "09-personal-llm": {
        "title": "Personal LLMs, Pluralistic Alignment & Efficient Adaptation",
        "anthropic_status": "Direct foundation for personal LLM training & adaptation",
        "description": "PersonalLLM (2409.20296), PRISM, personalized preference alignment, federated/sample-efficient personalization, LoRA, and QLoRA.",
    },
}

# Curated catalog: (arxiv_id, category, short_label, why_it_matters)
CURATED_PAPERS: list[tuple[str, str, str, str]] = [
    # 01 - Pretraining Data
    ("2406.17557", "01-pretraining-data", "FineWeb", "15T-token web corpus & FineWeb-Edu; gold-standard Common Crawl filtering/dedup ablations."),
    ("2406.11794", "01-pretraining-data", "DCLM", "DataComp-LM benchmark & model-based filtering recipes across 240T Common Crawl tokens."),
    ("2402.00159", "01-pretraining-data", "Dolma", "AI2's 3T open pretraining corpus, pipeline, decontamination, and mixing methodology."),
    ("2412.02595", "01-pretraining-data", "Nemotron-CC", "Classifier ensembling + synthetic rephrasing for high-quality long-horizon (15T+) pretraining."),
    ("2306.01116", "01-pretraining-data", "RefinedWeb", "Proved properly filtered & deduplicated web data alone outperforms curated mixtures."),
    ("2305.10429", "01-pretraining-data", "DoReMi", "Using small proxy models to optimize domain data mixture weights for larger pretraining runs."),
    ("2306.11644", "01-pretraining-data", "Textbooks Are All You Need (Phi-1)", "Synthetic textbook-quality data as a massive compute multiplier for small models."),
    ("2403.16952", "01-pretraining-data", "Data Mixing Laws", "Quantitative scaling laws for predicting loss as a function of pretraining domain mix."),
    ("2107.06499", "01-pretraining-data", "Deduplicating Training Data", "Classic proof that deduplicating corpora cuts memorization and improves step efficiency."),
    ("2412.08905", "01-pretraining-data", "Phi-4 (Synthetic Data)", "14B model demonstrating strategic synthetic data pipelines across pretraining and post-training."),
    ("2509.14786", "01-pretraining-data", "Marin Data-Efficient Pretraining", "Data-efficient pretraining algorithms in fixed-data / high-compute regimes from the open Marin community."),
    ("2505.05427", "01-pretraining-data", "Ultra-FineWeb", "FastText classifier filtering & verification pipeline over 1T English + 120B Chinese high-quality tokens."),
    ("2303.09540", "01-pretraining-data", "SemDeDup", "Embedding-based semantic deduplication cutting web dataset size in half without losing performance."),
    ("2305.17493", "01-pretraining-data", "Model Collapse (Curse of Recursion)", "Shows how naive recursive training on synthetic outputs collapses distribution tails."),
    ("2403.08763", "01-pretraining-data", "Continual Pretraining Scaling", "Simple, scalable LR re-warming + replay recipes for continually pretraining base LLMs."),
    ("2101.00027", "01-pretraining-data", "The Pile", "EleutherAI's classic 825 GiB diverse open pretraining corpus that set the open data standard."),
    ("2402.19173", "01-pretraining-data", "StarCoder2 & The Stack v2", "Code pretraining corpus & recipe spanning 600+ programming languages from Software Heritage."),

    # 02 - Tokenizers
    ("2402.01035", "02-tokenizers", "Tokenizer Choices for Pretraining", "Empirical guide to vocab size, regex pre-tokenization, compression, and domain adaptation."),
    ("2407.13623", "02-tokenizers", "Scaling Laws with Vocabulary", "Shows optimal vocabulary size scales with compute/model size; larger models deserve larger vocabs."),
    ("2503.13423", "02-tokenizers", "SuperBPE", "Multi-word 'superword' BPE crossing whitespace boundaries: up to 33% fewer tokens & big benchmark gains."),
    ("2412.09871", "02-tokenizers", "Byte Latent Transformer (BLT)", "Tokenizer-free raw-byte model using dynamic entropy-based patching up to 8B / 4T bytes."),
    ("2605.08044", "02-tokenizers", "Fast Byte Latent Transformer", "Block-wise diffusion & self-speculation to solve autoregressive latency in byte-level LLMs."),
    ("2507.07955", "02-tokenizers", "H-Net (Dynamic Chunking)", "End-to-end learned hierarchical chunking replacing static BPE tokenizers entirely."),
    ("1508.07909", "02-tokenizers", "Neural Machine Translation with BPE", "The original subword BPE paper that underpins modern LLM tokenization."),

    # 03 - Architectures
    ("1706.03762", "03-architectures", "Attention Is All You Need", "The original Transformer architecture paper."),
    ("1910.07467", "03-architectures", "RMSNorm", "Root Mean Square Layer Normalization — standard normalization in modern LLMs."),
    ("2002.05202", "03-architectures", "GLU Variants (SwiGLU)", "SwiGLU/GeGLU feed-forward blocks used in Llama, Qwen, DeepSeek, OLMo, and Gemma."),
    ("2104.09864", "03-architectures", "RoFormer (RoPE)", "Rotary Position Embeddings — the de facto positional encoding of modern LLMs."),
    ("2309.00071", "03-architectures", "YaRN", "Compute-efficient RoPE context window extension to 64K-128K+ tokens."),
    ("2305.13245", "03-architectures", "GQA (Grouped-Query Attention)", "KV-cache compression trading negligible quality for large inference bandwidth savings."),
    ("2302.05442", "03-architectures", "QK-Norm / Scaling ViT to 22B", "Introduces QK-Norm to prevent attention logit growth and training divergence at scale."),
    ("2101.03961", "03-architectures", "Switch Transformers", "Foundational simplified top-1 sparse Mixture-of-Experts (MoE) architecture."),
    ("2401.06066", "03-architectures", "DeepSeekMoE", "Fine-grained expert segmentation + shared experts for superior MoE specialization."),
    ("2405.04434", "03-architectures", "DeepSeek-V2 (MLA)", "Introduces Multi-head Latent Attention (MLA) for radical KV-cache compression."),
    ("2404.19737", "03-architectures", "Multi-Token Prediction (MTP)", "Training models to predict multiple future tokens at once — stronger representations & faster decoding."),
    ("2405.21060", "03-architectures", "Mamba-2 (Transformers are SSMs)", "State Space Duality unifying structured SSMs and attention for sub-quadratic architectures."),
    ("2512.24880", "03-architectures", "mHC (DeepSeek)", "Manifold-Constrained Hyper-Connections restoring identity-mapping stability in widened residual streams."),
    ("2502.11089", "03-architectures", "Native Sparse Attention (NSA)", "DeepSeek's hardware-aligned, natively trainable sparse attention for ultra-long contexts."),
    ("2502.13189", "03-architectures", "MoBA (Mixture of Block Attention)", "Moonshot AI's trainable sparse block attention routing for long-context LLMs."),
    ("2501.00663", "03-architectures", "Titans (Test-Time Memory)", "Google's neural long-term memory module learning to memorize at test time alongside attention."),
    ("2412.06464", "03-architectures", "Gated DeltaNet", "Improves Mamba-2 linear attention with the delta rule and gating for stronger recall."),
    ("2410.05258", "03-architectures", "Differential Transformer", "Cancels attention noise via paired softmax difference, improving retrieval and reducing hallucination."),
    ("2503.14456", "03-architectures", "RWKV-7 (Goose)", "Expressive dynamic state-evolution RNN architecture competitive with Transformers at O(1) memory."),
    ("2401.04088", "03-architectures", "Mixtral of Experts", "Sparse 8x7B MoE proving open MoE models can beat much larger dense baselines at a fraction of inference FLOPs."),
    ("2408.15664", "03-architectures", "Auxiliary-Loss-Free MoE Balancing", "DeepSeek's dynamic bias update achieving balanced MoE expert routing without quality-hurting aux losses."),
    ("2409.02060", "03-architectures", "OLMoE", "Fully open 1B-active / 7B-total MoE analyzing routing specialization, upcycling, and training dynamics."),

    # 04 - Optimizers & Precision
    ("1711.05101", "04-optimizers-and-precision", "AdamW", "Decoupled Weight Decay Regularization — the baseline optimizer for a decade of LLMs."),
    ("2203.03466", "04-optimizers-and-precision", "muP (Tensor Programs V)", "Maximal Update Parameterization for zero-shot hyperparameter transfer from small to giant models."),
    ("2409.11321", "04-optimizers-and-precision", "SOAP", "Shampoo with Adam in the preconditioner's eigenbasis — major step/wall-clock speedup over AdamW."),
    ("2502.16982", "04-optimizers-and-precision", "Muon is Scalable", "Moonshot AI proves Muon scales to 3B/16B MoE on 5.7T tokens with ~2x compute efficiency over AdamW."),
    ("2505.02222", "04-optimizers-and-precision", "Practical Efficiency of Muon", "Essential AI analysis of Muon's Pareto frontier, large-batch tolerance, and muP compatibility."),
    ("2607.20548", "04-optimizers-and-precision", "SOAP, Muon, and Beyond", "NVIDIA's 2026 large-scale study of SOAP & Muon up to multi-billion params, trillion tokens & 100M-token batches."),
    ("2409.03137", "04-optimizers-and-precision", "AdEMAMix", "Dual-EMA momentum optimizer achieving faster convergence and higher data efficiency than AdamW."),
    ("2405.15682", "04-optimizers-and-precision", "Schedule-Free Optimization", "Removes explicit LR decay horizon via iterate averaging — strong baseline for continual runs."),
    ("2310.18313", "04-optimizers-and-precision", "FP8-LM", "FP8 mixed-precision framework cutting memory and communication overhead for LLM training."),
    ("2505.19115", "04-optimizers-and-precision", "FP4 All the Way", "Fully quantized FP4 training across weights, activations, and gradients for LLMs."),
    ("2309.14322", "04-optimizers-and-precision", "Small-Scale Proxies for Stability", "Diagnosing and preventing loss spikes, z-loss, and attention logit blowups at scale."),
    ("2302.06675", "04-optimizers-and-precision", "Lion", "Sign-momentum optimizer discovered via symbolic program search; lower memory than AdamW."),
    ("2411.16085", "04-optimizers-and-precision", "Cautious Optimizers", "One-line sign-agreement masking improving convergence across AdamW and Lion."),
    ("2502.07529", "04-optimizers-and-precision", "Scion (Norm-Constrained LMOs)", "Linear Minimization Oracle framework unifying spectral/norm-constrained optimizers with zero-shot transfer."),
    ("2505.13416", "04-optimizers-and-precision", "Gluon (Muon & Scion Theory)", "Theoretical & practical bridge explaining why layer-wise LMO optimizers like Muon/Scion beat AdamW."),
    ("2606.27153", "04-optimizers-and-precision", "DMuon", "Distributed Muon runtime achieving near-AdamW per-step wall-clock latency at cluster scale."),
    ("2611.07084", "04-optimizers-and-precision", "DMuon-2", "Topology-aware matrix ownership and communication for scaling matrix optimizers in data parallelism."),
    ("2609.35701", "04-optimizers-and-precision", "MeqMuon", "Matrix-Equilibrating Muon balancing row/column scales without second-moment memory states."),
    ("2610.37647", "04-optimizers-and-precision", "MuonGS", "Gram-Schmidt projection variant of Muon with relaxed weight-norm control for long pretraining horizons."),
    ("2610.17285", "04-optimizers-and-precision", "G-Scion (Layer Geometry)", "Measures optimal sign vs. spectral geometry per layer in mixed-optimizer LLM training."),
    ("2405.18392", "04-optimizers-and-precision", "WSD & Infinite LR Schedules", "Scaling laws and compute-optimal training beyond fixed cosine training durations."),
    ("2409.12517", "04-optimizers-and-precision", "Scaling FP8 to Trillion Tokens", "Uncovers late-stage SwiGLU outlier spikes in FP8 training and fixes them with Smooth-SwiGLU + FP8 Adam."),
    ("2310.10537", "04-optimizers-and-precision", "Microscaling (MX) Formats", "OCP block-scaled MXFP8/MXFP6/MXFP4 formats powering Blackwell-generation low-precision training."),
    ("2402.17764", "04-optimizers-and-precision", "BitNet b1.58", "Native ternary {-1, 0, +1} LLM pretraining matching FP16 perplexity with radical energy & memory savings."),
    ("2210.17323", "04-optimizers-and-precision", "GPTQ", "One-shot second-order post-training quantization to 3-4 bits with minimal perplexity loss."),
    ("2306.00978", "04-optimizers-and-precision", "AWQ", "Activation-aware weight quantization protecting the salient ~1% of weights for fast 4-bit inference."),
    ("2211.10438", "04-optimizers-and-precision", "SmoothQuant", "Migrates activation outliers into weights to unlock lossless W8A8 INT8 inference."),
    ("2208.07339", "04-optimizers-and-precision", "LLM.int8()", "Vector-wise INT8 quantization with mixed-precision outlier decomposition."),
    ("2402.04396", "04-optimizers-and-precision", "QuIP#", "Hadamard incoherence processing + lattice vector quantization pushing 2-bit LLMs."),

    # 05 - Scaling Laws
    ("2001.08361", "05-scaling-laws", "Kaplan Scaling Laws", "Original OpenAI power-law scaling laws for neural language models."),
    ("2203.15556", "05-scaling-laws", "Chinchilla Scaling Laws", "Compute-optimal pretraining: ~20 tokens per parameter (D ~ 20N) and C ~ 6ND."),
    ("2305.16264", "05-scaling-laws", "Data-Constrained Scaling Laws", "How repeated epochs and synthetic data behave when unique tokens run out (~4 epochs sweet spot)."),
    ("2605.01640", "05-scaling-laws", "Prescriptive Data-Constrained Scaling", "2026 refined prescriptive laws modeling excess loss under data repetition."),
    ("2401.00448", "05-scaling-laws", "Beyond Chinchilla (Inference-Optimal)", "Why modern labs deliberately overtrain small models (100-2000+ tok/param) to minimize total serving cost."),
    ("2402.07871", "05-scaling-laws", "Scaling Laws for Fine-Grained MoE", "How active parameters, total parameters, and granularity jointly determine MoE loss and efficiency."),
    ("2411.04330", "05-scaling-laws", "Scaling Laws for Precision", "Unified precision-aware scaling laws showing how FP8/FP4/INT4 bits trade off against parameter count and overtraining."),

    # 06 - Kernels & Systems
    ("2205.14135", "06-kernels-and-systems", "FlashAttention", "IO-aware exact attention tiling in SRAM — eliminates O(N^2) HBM reads/writes."),
    ("2307.08691", "06-kernels-and-systems", "FlashAttention-2", "Better parallelism and warp work partitioning, ~2x faster than FlashAttention-1."),
    ("2407.08608", "06-kernels-and-systems", "FlashAttention-3", "Hopper H100 asynchrony, warp-specialization, and FP8 attention kernels."),
    ("2603.05451", "06-kernels-and-systems", "FlashAttention-4", "2026 Blackwell kernel pipelining co-design for asymmetric hardware scaling."),
    ("2310.01889", "06-kernels-and-systems", "Ring Attention", "Blockwise sequence parallelism overlapping KV ring comms with attention compute for near-infinite context."),
    ("1909.08053", "06-kernels-and-systems", "Megatron-LM", "Intra-layer tensor parallelism for training multi-billion parameter Transformers."),
    ("2104.04473", "06-kernels-and-systems", "Megatron-LM 3D Parallelism", "Combining tensor, pipeline (interleaved 1F1B), and data parallelism at thousand-GPU scale."),
    ("2205.05198", "06-kernels-and-systems", "Sequence Parallelism & Selective Recomputation", "Cutting activation memory dramatically without full checkpointing overhead."),
    ("1910.02054", "06-kernels-and-systems", "ZeRO", "Sharding optimizer states, gradients, and parameters (ZeRO-1/2/3, foundation of FSDP)."),
    ("2410.06511", "06-kernels-and-systems", "TorchTitan", "PyTorch-native production 3D-parallelism pretraining stack and scaling benchmarks."),
    ("2410.20399", "06-kernels-and-systems", "ThunderKittens", "Tile-level CUDA DSL for writing H100/B200 tensor-core kernels with minimal boilerplate."),
    ("2410.10989", "06-kernels-and-systems", "Liger Kernel", "Fused Triton kernels (RMSNorm, RoPE, SwiGLU, CrossEntropy) cutting VRAM ~60% and boosting throughput ~20%."),
    ("2401.10241", "06-kernels-and-systems", "Zero Bubble Pipeline Parallelism", "Splits backward into activation & weight grads to eliminate pipeline bubbles almost entirely."),
    ("2311.08105", "06-kernels-and-systems", "DiLoCo", "Distributed Low-Communication pretraining across poorly connected islands using inner AdamW + outer Nesterov."),
    ("2304.11277", "06-kernels-and-systems", "PyTorch FSDP", "Meta's production Fully Sharded Data Parallel implementation scaling cleanly across thousands of GPUs."),
    ("2211.15841", "06-kernels-and-systems", "MegaBlocks", "Block-sparse GPU kernels eliminating token dropping and padding waste in Mixture-of-Experts training."),
    ("2309.14509", "06-kernels-and-systems", "DeepSpeed-Ulysses", "All-to-all head-sharded sequence parallelism scaling attention to million-token contexts."),
    ("2309.06180", "06-kernels-and-systems", "PagedAttention (vLLM)", "Virtual-memory-inspired KV-cache paging cutting serving memory waste near zero."),
    ("2211.17192", "06-kernels-and-systems", "Speculative Decoding", "Exact lossless LLM decoding acceleration using a small draft model verified in parallel."),
    ("2401.10774", "06-kernels-and-systems", "Medusa", "Multi-head parallel speculative decoding eliminating the separate draft model."),
    ("2401.15077", "06-kernels-and-systems", "EAGLE", "Feature-level autoregressive speculative drafting achieving 2-3x lossless inference speedup."),

    # 07 - RL & Post-Training
    ("1707.06347", "07-rl-and-post-training", "PPO", "Proximal Policy Optimization — foundation of classic RLHF."),
    ("2203.02155", "07-rl-and-post-training", "InstructGPT", "The canonical SFT -> Reward Model -> PPO RLHF pipeline."),
    ("2305.18290", "07-rl-and-post-training", "DPO", "Direct Preference Optimization — closed-form RLHF without a separate reward model."),
    ("2405.14734", "07-rl-and-post-training", "SimPO", "Reference-free preference optimization with length-normalized reward margin."),
    ("2402.01306", "07-rl-and-post-training", "KTO", "Kahneman-Tversky Optimization — preference alignment from unpaired thumbs-up/down binary feedback."),
    ("2403.07691", "07-rl-and-post-training", "ORPO", "Monolithic single-stage SFT + odds-ratio preference alignment without a reference model."),
    ("2402.03300", "07-rl-and-post-training", "DeepSeekMath (GRPO)", "Introduces Group Relative Policy Optimization (GRPO), eliminating the value/critic network."),
    ("2501.12948", "07-rl-and-post-training", "DeepSeek-R1", "Pure RLVR (GRPO) inducing emergent reasoning, self-verification, and long chain-of-thought."),
    ("2503.14476", "07-rl-and-post-training", "DAPO", "Open-source large-scale LLM RL system fixing GRPO clip-higher, dynamic sampling, and length bias."),
    ("2503.20783", "07-rl-and-post-training", "Dr. GRPO (R1-Zero Analysis)", "Critical diagnosis of GRPO length/difficulty biases and minimal unbiased RLVR recipe."),
    ("2408.03314", "07-rl-and-post-training", "Scaling Test-Time Compute", "How spending inference compute on search/verification trades off against pretraining model size."),
    ("2507.18071", "07-rl-and-post-training", "GSPO (Qwen3 MoE RL)", "Group Sequence Policy Optimization shifting importance ratios to sequence level to stabilize MoE RL."),
    ("2505.24864", "07-rl-and-post-training", "ProRL (Prolonged RL)", "Demonstrates prolonged RL with KL/reference resets genuinely expands OOD reasoning boundaries."),
    ("2504.05118", "07-rl-and-post-training", "VAPO", "Value-based augmented PPO fixing critic bias and sparsity for long-CoT reasoning."),
    ("2501.03262", "07-rl-and-post-training", "REINFORCE++", "Critic-free RL with global advantage normalization stabilizing both RLHF and reasoning runs."),
    ("2501.19393", "07-rl-and-post-training", "s1: Simple Test-Time Scaling", "1,000 curated examples + 'Wait' budget forcing matching o1-preview test-time scaling."),
    ("2305.20050", "07-rl-and-post-training", "Let's Verify Step by Step (PRM800K)", "Process reward models outperform outcome reward models on multi-step math verification."),
    ("2203.14465", "07-rl-and-post-training", "STaR (Self-Taught Reasoner)", "Bootstrapping chain-of-thought reasoning via rationalization and iterative self-training."),
    ("2402.14740", "07-rl-and-post-training", "RLOO", "Back to basics: Leave-One-Out REINFORCE outperforming PPO with far lower variance & complexity."),
    ("2212.08073", "07-rl-and-post-training", "Constitutional AI", "RLAIF pipeline using a written constitution to critique and revise outputs."),

    # 08 - End-to-End Frontier Recipes
    ("2404.06395", "08-frontier-recipes", "MiniCPM (WSD Schedule)", "Small-model wind tunnel experiments + Warmup-Stable-Decay (WSD) LR schedule."),
    ("2407.21783", "08-frontier-recipes", "Llama 3 Herd of Models", "Meta's 8B/70B/405B recipe: 15T tokens, 3.8e25 FLOPs, 16K H100s, reliability & infra numbers."),
    ("2412.19437", "08-frontier-recipes", "DeepSeek-V3", "671B/37B MoE on 14.8T tokens in 2.788M H800 GPU-hours (~$5.58M) with FP8, MLA, MTP, aux-loss-free routing."),
    ("2512.02556", "08-frontier-recipes", "DeepSeek-V3.2", "Late-2025 sparse attention & RL scaling follow-up pushing long-context efficiency and agentic performance."),
    ("2501.00656", "08-frontier-recipes", "OLMo 2", "Fully open 7B/13B/32B pretraining recipe: Dolmino mid-training annealing, QK-Norm, and soup merging."),
    ("2512.13961", "08-frontier-recipes", "Olmo 3", "AI2's late-2025 fully open 7B/32B pretraining + mid-training + thinking RL lifecycle."),
    ("2502.02737", "08-frontier-recipes", "SmolLM2", "Data-centric 135M/360M/1.7B pretraining on 11T tokens — ideal blueprint for small-model runs."),
    ("2503.19786", "08-frontier-recipes", "Gemma 3", "1B-27B open models with local/global sliding-window attention (5:1) to slash KV-cache memory."),
    ("2505.09388", "08-frontier-recipes", "Qwen3", "0.6B-235B dense & MoE family trained on 36T tokens with unified thinking/non-thinking modes."),
    ("2507.20534", "08-frontier-recipes", "Kimi K2", "1T/32B MoE trained on 15.5T tokens with MuonClip (QK-clip) and zero loss spikes."),
    ("2304.01373", "08-frontier-recipes", "Pythia", "EleutherAI's 70M-12B open suite with 154 intermediate checkpoints for studying scaling & memorization."),
    ("2401.02385", "08-frontier-recipes", "TinyLlama", "1.1B open model pretrained on 3T tokens using 16 A100s — classic small-cluster blueprint."),
    ("2312.06550", "08-frontier-recipes", "LLM360", "Full open-source release of Amber 7B & CrystalCoder 7B with every checkpoint, data shard, and metric."),
    ("2408.00118", "08-frontier-recipes", "Gemma 2", "Knowledge distillation from larger teacher during pretraining + logit soft-capping + local/global attn."),
    ("2412.15115", "08-frontier-recipes", "Qwen2.5", "18T-token pretraining suite across 0.5B-72B setting strong open-weight baselines."),
    ("2307.09288", "08-frontier-recipes", "Llama 2", "Meta's 7B-70B 2T-token recipe introducing GQA and detailed iterative RLHF methodology."),

    # 09 - Personal LLMs & Adaptation
    ("2409.20296", "09-personal-llm", "PersonalLLM", "Zollo et al. (ICLR 2025): Tailoring LLMs to idiosyncratic individual preferences via preference ensembles & ICL."),
    ("2404.16019", "09-personal-llm", "PRISM Alignment Dataset", "Participatory, individualized human feedback from 1,500 people across 75 countries."),
    ("2504.07070", "09-personal-llm", "Survey: Personalized & Pluralistic Alignment", "Comprehensive 2025 taxonomy of individual preference modeling, routing, prompting, and fine-tuning."),
    ("2603.10009", "09-personal-llm", "Personalized GRPO", "Adapting group-relative RL optimization to individual user preference profiles."),
    ("2610.00061", "09-personal-llm", "GAP-DPO", "Gradient-Aligned Pair Selection for data-efficient Personalized Preference Optimization."),
    ("2611.22210", "09-personal-llm", "Sample-Efficient Personalized Alignment", "Multidimensional user preference alignment under sparse per-user interaction budgets."),
    ("2106.09685", "09-personal-llm", "LoRA", "Low-Rank Adaptation — per-user trainable adapters in megabytes instead of gigabytes."),
    ("2305.14314", "09-personal-llm", "QLoRA", "4-bit NormalFloat quantized base weights + LoRA for fine-tuning large models on a single GPU."),
    ("2402.09353", "09-personal-llm", "DoRA", "Weight-Decomposed LoRA splitting magnitude and direction to close the gap with full fine-tuning."),
    ("2402.05133", "09-personal-llm", "Personalized-RLHF (P-RLHF)", "Lightweight user preference model co-trained with an LLM for individualized human feedback."),
    ("2310.11564", "09-personal-llm", "Personalized Soups", "Post-hoc parameter merging of multi-objective aligned models to match each user's taste."),
    ("2311.03285", "09-personal-llm", "S-LoRA", "Unified paging & custom kernels to serve thousands of per-user LoRA adapters on a single GPU."),
    ("2503.09925", "09-personal-llm", "PluralLLM (Federated)", "Federated pluralistic alignment learning preference models across users without sharing private logs."),
    ("2403.13787", "09-personal-llm", "RewardBench", "Standard open benchmark for evaluating the reward models behind RLHF and PersonalLLM ensembles."),
    ("2406.08673", "09-personal-llm", "HelpSteer2", "Open multi-attribute preference dataset (helpfulness, correctness, coherence, complexity, verbosity)."),
    ("2310.05344", "09-personal-llm", "SteerLM", "Attribute-conditioned SFT allowing users to steer verbosity, complexity, and tone at inference time."),
    ("2304.11406", "09-personal-llm", "LaMP (Personalization Benchmark)", "Seven personalized text classification & generation tasks evaluating user-profile retrieval."),
    ("2310.08560", "09-personal-llm", "MemGPT", "OS-inspired virtual context management giving personal LLMs persistent hierarchical memory."),
    ("2407.17387", "09-personal-llm", "Persona (Pluralistic Testbed)", "Reproducible benchmark for pluralistic alignment across diverse simulated personas."),
    ("2406.20094", "09-personal-llm", "PersonaHub (1B Personas)", "Synthesizing 1 billion diverse personas from web text for synthetic data & personalization."),
]


def query_arxiv_metadata(arxiv_ids: list[str], cache: dict[str, dict] | None = None) -> dict[str, dict]:
    """Fetch canonical metadata for a list of arXiv IDs in polite batches, reusing cache."""
    results: dict[str, dict] = {}
    to_fetch: list[str] = []
    for aid in arxiv_ids:
        if cache and aid in cache and cache[aid].get("title"):
            results[aid] = cache[aid]
        else:
            to_fetch.append(aid)

    if not to_fetch:
        return results

    batch_size = 25
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

    for i in range(0, len(to_fetch), batch_size):
        batch = to_fetch[i : i + batch_size]
        url = f"https://export.arxiv.org/api/query?id_list={','.join(batch)}&max_results={len(batch)}"
        xml_data = None
        for attempt in range(1, 5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    xml_data = resp.read()
                break
            except Exception as exc:
                wait_s = 3.5 * attempt
                print(f"  [arXiv API retry {attempt}/4] {exc} — sleeping {wait_s:.1f}s", file=sys.stderr)
                time.sleep(wait_s)
        if xml_data is None:
            continue
        root = ET.fromstring(xml_data)
        for entry in root.findall("atom:entry", ns):
            id_url = entry.findtext("atom:id", "", ns).strip()
            m = re.search(r"/abs/([^/]+)$", id_url)
            if not m:
                continue
            full_id = m.group(1)
            base_id = re.sub(r"v\d+$", "", full_id)
            title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns)).strip()
            summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", "", ns)).strip()
            published = entry.findtext("atom:published", "", ns).strip()[:10]
            updated = entry.findtext("atom:updated", "", ns).strip()[:10]
            authors = [a.findtext("atom:name", "", ns).strip() for a in entry.findall("atom:author", ns)]
            primary_cat_el = entry.find("arxiv:primary_category", ns)
            primary_cat = primary_cat_el.attrib.get("term", "") if primary_cat_el is not None else ""
            results[base_id] = {
                "arxiv_id": base_id,
                "versioned_id": full_id,
                "title": title,
                "authors": authors,
                "published": published,
                "updated": updated,
                "primary_category": primary_cat,
                "abstract": summary,
                "abs_url": f"https://arxiv.org/abs/{base_id}",
                "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
            }
        if i + batch_size < len(to_fetch):
            time.sleep(3.5)
    return results


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-")


def download_pdf(pdf_url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(pdf_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if data[:4] != b"%PDF":
                raise ValueError(f"Non-PDF response ({len(data)} bytes)")
            tmp = dest.with_suffix(".pdf.tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except Exception as exc:
            print(f"  [retry {attempt}/{retries}] {pdf_url}: {exc}", file=sys.stderr)
            time.sleep(2.5 * attempt)
    return False


def extract_text(pdf_path: Path, txt_path: Path) -> tuple[bool, int]:
    if txt_path.exists() and txt_path.stat().st_size > 500:
        return True, len(txt_path.read_text(errors="ignore").splitlines())
    try:
        res = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", str(pdf_path), str(txt_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode == 0 and txt_path.exists():
            lines = len(txt_path.read_text(errors="ignore").splitlines())
            return True, lines
        return False, 0
    except Exception as exc:
        print(f"  [pdftotext error] {pdf_path.name}: {exc}", file=sys.stderr)
        return False, 0


def write_catalog(manifest: list[dict]) -> None:
    by_cat: dict[str, list[dict]] = {k: [] for k in CATEGORIES}
    for item in manifest:
        by_cat.setdefault(item["category"], []).append(item)

    total_papers = len(manifest)
    downloaded = sum(1 for m in manifest if m.get("pdf_path"))
    extracted = sum(1 for m in manifest if m.get("txt_path"))

    lines = [
        "# LLM Pretraining, Frontier R&D & PersonalLLM Research Catalog",
        "",
        f"> **Library size:** {total_papers} verified arXiv papers ({downloaded} PDFs downloaded, {extracted} full-text `.txt` files extracted)  ",
        "> **Motivation:** Local, offline, grep-able research archive covering every topic Anthropic announced blocking or training-nerfing on Dec 18, 2026 (pretraining data, tokenizers, architectures, optimizers, scaling laws, GPU kernels, RL/post-training), plus end-to-end frontier recipes and PersonalLLM (`arXiv:2409.20296`).",
        "",
        "## Quick Search",
        "```bash",
        'python3 scripts/search_corpus.py "compute multiplier"',
        'python3 scripts/search_corpus.py "MuonClip" --category 08-frontier-recipes',
        'python3 scripts/search_corpus.py "PersonalLLM" --category 09-personal-llm',
        "```",
        "",
        "## Table of Contents",
    ]
    for cat_key, meta in CATEGORIES.items():
        count = len(by_cat.get(cat_key, []))
        anchor = re.sub(r"[^a-z0-9 -]", "", f"{cat_key} {meta['title']}".lower()).replace(" ", "-")
        lines.append(f"- [`{cat_key}` — {meta['title']}](#{anchor}) ({count} papers)")
    lines.append("")

    for cat_key, meta in CATEGORIES.items():
        items = sorted(by_cat.get(cat_key, []), key=lambda x: x.get("published", ""))
        lines.extend([
            f"## {cat_key}: {meta['title']}",
            f"- **Anthropic Dec 2026 status:** {meta['anthropic_status']}",
            f"- **Scope:** {meta['description']}",
            "",
            "| ID | Date | Short Name | Official Title | Why It Matters | Files |",
            "|---|---|---|---|---|---|",
        ])
        for m in items:
            aid = m["arxiv_id"]
            date = m.get("published", "")
            label = m.get("short_label", "")
            title = m.get("title", "").replace("|", "\\|")
            why = m.get("why_it_matters", "").replace("|", "\\|")
            links = [f"[arXiv]({m['abs_url']})"]
            if m.get("pdf_path"):
                links.append(f"[PDF]({m['pdf_path']})")
            if m.get("txt_path"):
                links.append(f"[TXT]({m['txt_path']})")
            lines.append(f"| `{aid}` | {date} | **{label}** | {title} | {why} | {' · '.join(links)} |")
        lines.append("")

    CATALOG_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch & index curated arXiv pretraining research library.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify arXiv IDs and print titles.")
    parser.add_argument("--delay", type=float, default=0.6, help="Delay between PDF downloads (seconds).")
    parser.add_argument("--add", help="Add a single arXiv ID to the manifest and download it.")
    parser.add_argument("--category", default="08-frontier-recipes", choices=list(CATEGORIES.keys()))
    parser.add_argument("--label", default="", help="Short label when using --add.")
    parser.add_argument("--why", default="Added manually.", help="Note when using --add.")
    args = parser.parse_args()

    paper_specs = list(CURATED_PAPERS)
    if args.add:
        existing_ids = {p[0] for p in paper_specs}
        if args.add not in existing_ids:
            paper_specs.append((args.add, args.category, args.label or args.add, args.why))

    cache: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        try:
            for row in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")):
                if "arxiv_id" in row:
                    cache[row["arxiv_id"]] = row
        except Exception:
            pass

    ids = [p[0] for p in paper_specs]
    new_count = sum(1 for aid in ids if aid not in cache)
    print(f"Checking metadata for {len(ids)} papers ({new_count} new to fetch from arXiv API)...")
    meta_map = query_arxiv_metadata(ids, cache=cache)

    missing = [aid for aid in ids if aid not in meta_map]
    if missing:
        print(f"WARNING: Missing metadata for: {missing}", file=sys.stderr)

    if args.verify_only:
        for aid, cat, label, _ in paper_specs:
            m = meta_map.get(aid)
            if not m:
                print(f"[MISSING] {aid} ({label})")
            else:
                print(f"[OK] {aid} | {m['published']} | {label:34s} | {m['title']}")
        return 0 if not missing else 1

    manifest: list[dict] = []
    ok_pdf = 0
    ok_txt = 0
    failed: list[str] = []

    for idx, (aid, cat, label, why) in enumerate(paper_specs, start=1):
        m = meta_map.get(aid)
        if not m:
            failed.append(aid)
            continue
        slug = slugify(label)
        base_name = f"{aid}_{slug}"
        cat_dir = PAPERS_DIR / cat
        pdf_path = cat_dir / f"{base_name}.pdf"
        txt_path = cat_dir / f"{base_name}.txt"

        already = pdf_path.exists() and pdf_path.stat().st_size > 10_000
        print(f"[{idx:02d}/{len(paper_specs):02d}] {aid} ({label})...", end=" ", flush=True)
        got_pdf = download_pdf(m["pdf_url"], pdf_path)
        got_txt = False
        txt_lines = 0
        if got_pdf:
            ok_pdf += 1
            got_txt, txt_lines = extract_text(pdf_path, txt_path)
            if got_txt:
                ok_txt += 1
            size_mb = pdf_path.stat().st_size / (1024 * 1024)
            print(f"OK ({size_mb:.2f} MB, {txt_lines} txt lines)")
        else:
            failed.append(aid)
            print("FAILED")

        entry = dict(m)
        entry.update({
            "category": cat,
            "short_label": label,
            "why_it_matters": why,
            "pdf_path": str(pdf_path.relative_to(ROOT)) if got_pdf else None,
            "txt_path": str(txt_path.relative_to(ROOT)) if got_txt else None,
            "pdf_bytes": pdf_path.stat().st_size if got_pdf else 0,
            "txt_lines": txt_lines,
        })
        manifest.append(entry)
        if not already:
            time.sleep(args.delay)

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_catalog(manifest)

    total_mb = sum(e["pdf_bytes"] for e in manifest) / (1024 * 1024)
    print(f"\nDone! {ok_pdf}/{len(paper_specs)} PDFs ({total_mb:.1f} MB), {ok_txt} text files extracted.")
    if failed:
        print(f"Failed IDs: {failed}", file=sys.stderr)
    print(f"Wrote {MANIFEST_PATH} and {CATALOG_PATH}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
