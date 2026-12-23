# Open Pretraining research catalog

159 papers across 9 topics. Each entry links to the original arXiv record and its license.

Descriptive metadata comes from [arXiv](https://info.arxiv.org/help/api/tou.html) under CC0. The papers retain their individual licenses. PDFs and full-text extracts stay local.

[Abstracts as plain text](corpus/abstracts.txt) · [Abstracts as JSON Lines](corpus/abstracts.jsonl)

We used Antigravity, Codex, and Kimi with OpenCode to help write and build these guides.

## Quick Search
Use the local full-text search after fetching papers with `python3 scripts/fetch_papers.py`.
```bash
python3 scripts/search_corpus.py "compute multiplier"
python3 scripts/search_corpus.py "MuonClip" --category 08-frontier-recipes
python3 scripts/search_corpus.py "PersonalLLM" --category 09-personal-llm
```

## Table of Contents
- [`01-pretraining-data` — Pretraining Data, Filtering, Mixing & Curricula](#01-pretraining-data-pretraining-data-filtering-mixing--curricula) (17 papers)
- [`02-tokenizers` — Tokenizers, Subwords, Byte-Level & Dynamic Chunking](#02-tokenizers-tokenizers-subwords-byte-level--dynamic-chunking) (7 papers)
- [`03-architectures` — Model Architectures, Attention, MoE & State-Space Hybrids](#03-architectures-model-architectures-attention-moe--state-space-hybrids) (22 papers)
- [`04-optimizers-and-precision` — Optimizers, Schedules, Parameterization & Low-Precision Training](#04-optimizers-and-precision-optimizers-schedules-parameterization--low-precision-training) (29 papers)
- [`05-scaling-laws` — Scaling Laws & Compute Multipliers](#05-scaling-laws-scaling-laws--compute-multipliers) (7 papers)
- [`06-kernels-and-systems` — GPU Kernels, Attention IO-Awareness & Distributed Training](#06-kernels-and-systems-gpu-kernels-attention-io-awareness--distributed-training) (21 papers)
- [`07-rl-and-post-training` — RL, Reasoning, Alignment & Test-Time Compute](#07-rl-and-post-training-rl-reasoning-alignment--test-time-compute) (20 papers)
- [`08-frontier-recipes` — End-to-End Frontier Pretraining Technical Reports](#08-frontier-recipes-end-to-end-frontier-pretraining-technical-reports) (16 papers)
- [`09-personal-llm` — Personal LLMs, Pluralistic Alignment & Efficient Adaptation](#09-personal-llm-personal-llms-pluralistic-alignment--efficient-adaptation) (20 papers)

## 01-pretraining-data: Pretraining Data, Filtering, Mixing & Curricula
- **Scope:** Web-scale filtering, deduplication, data mixtures, synthetic data, and annealing/mid-training corpora.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `2101.00027` | 2020-12-31 | **The Pile** | The Pile: An 800GB Dataset of Diverse Text for Language Modeling | EleutherAI's classic 825 GiB diverse open pretraining corpus that set the open data standard. | [arXiv](https://arxiv.org/abs/2101.00027) |
| `2107.06499` | 2021-07-14 | **Deduplicating Training Data** | Deduplicating Training Data Makes Language Models Better | Classic proof that deduplicating corpora cuts memorization and improves step efficiency. | [arXiv](https://arxiv.org/abs/2107.06499) |
| `2303.09540` | 2023-03-16 | **SemDeDup** | SemDeDup: Data-efficient learning at web-scale through semantic deduplication | Embedding-based semantic deduplication cutting web dataset size in half without losing performance. | [arXiv](https://arxiv.org/abs/2303.09540) |
| `2305.10429` | 2023-05-17 | **DoReMi** | DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining | Using small proxy models to optimize domain data mixture weights for larger pretraining runs. | [arXiv](https://arxiv.org/abs/2305.10429) |
| `2305.17493` | 2023-05-27 | **Model Collapse (Curse of Recursion)** | The Curse of Recursion: Training on Generated Data Makes Models Forget | Shows how naive recursive training on synthetic outputs collapses distribution tails. | [arXiv](https://arxiv.org/abs/2305.17493) |
| `2306.01116` | 2023-06-01 | **RefinedWeb** | The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only | Proved properly filtered & deduplicated web data alone outperforms curated mixtures. | [arXiv](https://arxiv.org/abs/2306.01116) |
| `2306.11644` | 2023-06-20 | **Textbooks Are All You Need (Phi-1)** | Textbooks Are All You Need | Synthetic textbook-quality data as a massive compute multiplier for small models. | [arXiv](https://arxiv.org/abs/2306.11644) |
| `2402.00159` | 2024-01-31 | **Dolma** | Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research | AI2's 3T open pretraining corpus, pipeline, decontamination, and mixing methodology. | [arXiv](https://arxiv.org/abs/2402.00159) |
| `2402.19173` | 2024-02-29 | **StarCoder2 & The Stack v2** | StarCoder 2 and The Stack v2: The Next Generation | Code pretraining corpus & recipe spanning 600+ programming languages from Software Heritage. | [arXiv](https://arxiv.org/abs/2402.19173) |
| `2403.08763` | 2024-03-13 | **Continual Pretraining Scaling** | Simple and Scalable Strategies to Continually Pre-train Large Language Models | Simple, scalable LR re-warming + replay recipes for continually pretraining base LLMs. | [arXiv](https://arxiv.org/abs/2403.08763) |
| `2403.16952` | 2024-03-25 | **Data Mixing Laws** | Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance | Quantitative scaling laws for predicting loss as a function of pretraining domain mix. | [arXiv](https://arxiv.org/abs/2403.16952) |
| `2406.11794` | 2024-06-17 | **DCLM** | DataComp-LM: In search of the next generation of training sets for language models | DataComp-LM benchmark & model-based filtering recipes across 240T Common Crawl tokens. | [arXiv](https://arxiv.org/abs/2406.11794) |
| `2406.17557` | 2024-06-25 | **FineWeb** | The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale | 15T-token web corpus & FineWeb-Edu; gold-standard Common Crawl filtering/dedup ablations. | [arXiv](https://arxiv.org/abs/2406.17557) |
| `2412.02595` | 2024-12-03 | **Nemotron-CC** | Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset | Classifier ensembling + synthetic rephrasing for high-quality long-horizon (15T+) pretraining. | [arXiv](https://arxiv.org/abs/2412.02595) |
| `2412.08905` | 2024-12-12 | **Phi-4 (Synthetic Data)** | Phi-4 Technical Report | 14B model demonstrating strategic synthetic data pipelines across pretraining and post-training. | [arXiv](https://arxiv.org/abs/2412.08905) |
| `2505.05427` | 2025-05-08 | **Ultra-FineWeb** | Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data | FastText classifier filtering & verification pipeline over 1T English + 120B Chinese high-quality tokens. | [arXiv](https://arxiv.org/abs/2505.05427) |
| `2509.14786` | 2025-09-18 | **Marin Data-Efficient Pretraining** | Pre-training under infinite compute | Data-efficient pretraining algorithms in fixed-data / high-compute regimes from the open Marin community. | [arXiv](https://arxiv.org/abs/2509.14786) |

## 02-tokenizers: Tokenizers, Subwords, Byte-Level & Dynamic Chunking
- **Scope:** BPE, SuperBPE, vocabulary scaling, tokenizer efficiency, Byte Latent Transformer (BLT), and H-Net.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `1508.07909` | 2015-08-31 | **Neural Machine Translation with BPE** | Neural Machine Translation of Rare Words with Subword Units | The original subword BPE paper that underpins modern LLM tokenization. | [arXiv](https://arxiv.org/abs/1508.07909) |
| `2402.01035` | 2024-02-01 | **Tokenizer Choices for Pretraining** | Getting the most out of your tokenizer for pre-training and domain adaptation | Empirical guide to vocab size, regex pre-tokenization, compression, and domain adaptation. | [arXiv](https://arxiv.org/abs/2402.01035) |
| `2407.13623` | 2024-07-18 | **Scaling Laws with Vocabulary** | Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies | Shows optimal vocabulary size scales with compute/model size; larger models deserve larger vocabs. | [arXiv](https://arxiv.org/abs/2407.13623) |
| `2412.09871` | 2024-12-13 | **Byte Latent Transformer (BLT)** | Byte Latent Transformer: Patches Scale Better Than Tokens | Tokenizer-free raw-byte model using dynamic entropy-based patching up to 8B / 4T bytes. | [arXiv](https://arxiv.org/abs/2412.09871) |
| `2503.13423` | 2025-03-17 | **SuperBPE** | SuperBPE: Space Travel for Language Models | Multi-word 'superword' BPE crossing whitespace boundaries: up to 33% fewer tokens & big benchmark gains. | [arXiv](https://arxiv.org/abs/2503.13423) |
| `2507.07955` | 2025-07-10 | **H-Net (Dynamic Chunking)** | Dynamic Chunking for End-to-End Hierarchical Sequence Modeling | End-to-end learned hierarchical chunking replacing static BPE tokenizers entirely. | [arXiv](https://arxiv.org/abs/2507.07955) |
| `2605.08044` | 2026-05-08 | **Fast Byte Latent Transformer** | Fast Byte Latent Transformer | Block-wise diffusion & self-speculation to solve autoregressive latency in byte-level LLMs. | [arXiv](https://arxiv.org/abs/2605.08044) |

## 03-architectures: Model Architectures, Attention, MoE & State-Space Hybrids
- **Scope:** Core transformer blocks, RoPE/YaRN, GQA/MLA, SwiGLU, RMSNorm, QK-Norm, MoE, Mamba-2, Multi-Token Prediction, and mHC.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `1706.03762` | 2017-06-12 | **Attention Is All You Need** | Attention Is All You Need | The original Transformer architecture paper. | [arXiv](https://arxiv.org/abs/1706.03762) |
| `1910.07467` | 2019-10-16 | **RMSNorm** | Root Mean Square Layer Normalization | Root Mean Square Layer Normalization — standard normalization in modern LLMs. | [arXiv](https://arxiv.org/abs/1910.07467) |
| `2002.05202` | 2020-02-12 | **GLU Variants (SwiGLU)** | GLU Variants Improve Transformer | SwiGLU/GeGLU feed-forward blocks used in Llama, Qwen, DeepSeek, OLMo, and Gemma. | [arXiv](https://arxiv.org/abs/2002.05202) |
| `2101.03961` | 2021-01-11 | **Switch Transformers** | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | Foundational simplified top-1 sparse Mixture-of-Experts (MoE) architecture. | [arXiv](https://arxiv.org/abs/2101.03961) |
| `2104.09864` | 2021-04-20 | **RoFormer (RoPE)** | RoFormer: Enhanced Transformer with Rotary Position Embedding | Rotary Position Embeddings — the de facto positional encoding of modern LLMs. | [arXiv](https://arxiv.org/abs/2104.09864) |
| `2302.05442` | 2023-02-10 | **QK-Norm / Scaling ViT to 22B** | Scaling Vision Transformers to 22 Billion Parameters | Introduces QK-Norm to prevent attention logit growth and training divergence at scale. | [arXiv](https://arxiv.org/abs/2302.05442) |
| `2305.13245` | 2023-05-22 | **GQA (Grouped-Query Attention)** | GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints | KV-cache compression trading negligible quality for large inference bandwidth savings. | [arXiv](https://arxiv.org/abs/2305.13245) |
| `2309.00071` | 2023-08-31 | **YaRN** | YaRN: Efficient Context Window Extension of Large Language Models | Compute-efficient RoPE context window extension to 64K-128K+ tokens. | [arXiv](https://arxiv.org/abs/2309.00071) |
| `2401.04088` | 2024-01-08 | **Mixtral of Experts** | Mixtral of Experts | Sparse 8x7B MoE proving open MoE models can beat much larger dense baselines at a fraction of inference FLOPs. | [arXiv](https://arxiv.org/abs/2401.04088) |
| `2401.06066` | 2024-01-11 | **DeepSeekMoE** | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models | Fine-grained expert segmentation + shared experts for superior MoE specialization. | [arXiv](https://arxiv.org/abs/2401.06066) |
| `2404.19737` | 2024-04-30 | **Multi-Token Prediction (MTP)** | Better & Faster Large Language Models via Multi-token Prediction | Training models to predict multiple future tokens at once — stronger representations & faster decoding. | [arXiv](https://arxiv.org/abs/2404.19737) |
| `2405.04434` | 2024-05-07 | **DeepSeek-V2 (MLA)** | DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model | Introduces Multi-head Latent Attention (MLA) for radical KV-cache compression. | [arXiv](https://arxiv.org/abs/2405.04434) |
| `2405.21060` | 2024-05-31 | **Mamba-2 (Transformers are SSMs)** | Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality | State Space Duality unifying structured SSMs and attention for sub-quadratic architectures. | [arXiv](https://arxiv.org/abs/2405.21060) |
| `2408.15664` | 2024-08-28 | **Auxiliary-Loss-Free MoE Balancing** | Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts | DeepSeek's dynamic bias update achieving balanced MoE expert routing without quality-hurting aux losses. | [arXiv](https://arxiv.org/abs/2408.15664) |
| `2409.02060` | 2024-09-03 | **OLMoE** | OLMoE: Open Mixture-of-Experts Language Models | Fully open 1B-active / 7B-total MoE analyzing routing specialization, upcycling, and training dynamics. | [arXiv](https://arxiv.org/abs/2409.02060) |
| `2410.05258` | 2024-10-07 | **Differential Transformer** | Differential Transformer | Cancels attention noise via paired softmax difference, improving retrieval and reducing hallucination. | [arXiv](https://arxiv.org/abs/2410.05258) |
| `2412.06464` | 2024-12-09 | **Gated DeltaNet** | Gated Delta Networks: Improving Mamba2 with Delta Rule | Improves Mamba-2 linear attention with the delta rule and gating for stronger recall. | [arXiv](https://arxiv.org/abs/2412.06464) |
| `2501.00663` | 2024-12-31 | **Titans (Test-Time Memory)** | Titans: Learning to Memorize at Test Time | Google's neural long-term memory module learning to memorize at test time alongside attention. | [arXiv](https://arxiv.org/abs/2501.00663) |
| `2502.11089` | 2025-02-16 | **Native Sparse Attention (NSA)** | Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention | DeepSeek's hardware-aligned, natively trainable sparse attention for ultra-long contexts. | [arXiv](https://arxiv.org/abs/2502.11089) |
| `2502.13189` | 2025-02-18 | **MoBA (Mixture of Block Attention)** | MoBA: Mixture of Block Attention for Long-Context LLMs | Moonshot AI's trainable sparse block attention routing for long-context LLMs. | [arXiv](https://arxiv.org/abs/2502.13189) |
| `2503.14456` | 2025-03-18 | **RWKV-7 (Goose)** | RWKV-7 "Goose" with Expressive Dynamic State Evolution | Expressive dynamic state-evolution RNN architecture competitive with Transformers at O(1) memory. | [arXiv](https://arxiv.org/abs/2503.14456) |
| `2512.24880` | 2025-12-31 | **mHC (DeepSeek)** | mHC: Manifold-Constrained Hyper-Connections | Manifold-Constrained Hyper-Connections restoring identity-mapping stability in widened residual streams. | [arXiv](https://arxiv.org/abs/2512.24880) |

## 04-optimizers-and-precision: Optimizers, Schedules, Parameterization & Low-Precision Training
- **Scope:** AdamW, Muon, SOAP, AdEMAMix, Schedule-Free, WSD, muP, FP8/FP4 training, and large-batch stability.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `1711.05101` | 2017-11-14 | **AdamW** | Decoupled Weight Decay Regularization | Decoupled Weight Decay Regularization — the baseline optimizer for a decade of LLMs. | [arXiv](https://arxiv.org/abs/1711.05101) |
| `2203.03466` | 2022-03-07 | **muP (Tensor Programs V)** | Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer | Maximal Update Parameterization for zero-shot hyperparameter transfer from small to giant models. | [arXiv](https://arxiv.org/abs/2203.03466) |
| `2208.07339` | 2022-08-15 | **LLM.int8()** | LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Vector-wise INT8 quantization with mixed-precision outlier decomposition. | [arXiv](https://arxiv.org/abs/2208.07339) |
| `2210.17323` | 2022-10-31 | **GPTQ** | GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | One-shot second-order post-training quantization to 3-4 bits with minimal perplexity loss. | [arXiv](https://arxiv.org/abs/2210.17323) |
| `2211.10438` | 2022-11-18 | **SmoothQuant** | SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models | Migrates activation outliers into weights to unlock lossless W8A8 INT8 inference. | [arXiv](https://arxiv.org/abs/2211.10438) |
| `2302.06675` | 2023-02-13 | **Lion** | Symbolic Discovery of Optimization Algorithms | Sign-momentum optimizer discovered via symbolic program search; lower memory than AdamW. | [arXiv](https://arxiv.org/abs/2302.06675) |
| `2306.00978` | 2023-06-01 | **AWQ** | AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Activation-aware weight quantization protecting the salient ~1% of weights for fast 4-bit inference. | [arXiv](https://arxiv.org/abs/2306.00978) |
| `2309.14322` | 2023-09-25 | **Small-Scale Proxies for Stability** | Small-scale proxies for large-scale Transformer training instabilities | Diagnosing and preventing loss spikes, z-loss, and attention logit blowups at scale. | [arXiv](https://arxiv.org/abs/2309.14322) |
| `2310.10537` | 2023-10-16 | **Microscaling (MX) Formats** | Microscaling Data Formats for Deep Learning | OCP block-scaled MXFP8/MXFP6/MXFP4 formats powering Blackwell-generation low-precision training. | [arXiv](https://arxiv.org/abs/2310.10537) |
| `2310.18313` | 2023-10-27 | **FP8-LM** | FP8-LM: Training FP8 Large Language Models | FP8 mixed-precision framework cutting memory and communication overhead for LLM training. | [arXiv](https://arxiv.org/abs/2310.18313) |
| `2402.04396` | 2024-02-06 | **QuIP#** | QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Hadamard incoherence processing + lattice vector quantization pushing 2-bit LLMs. | [arXiv](https://arxiv.org/abs/2402.04396) |
| `2402.17764` | 2024-02-27 | **BitNet b1.58** | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Native ternary {-1, 0, +1} LLM pretraining matching FP16 perplexity with radical energy & memory savings. | [arXiv](https://arxiv.org/abs/2402.17764) |
| `2405.15682` | 2024-05-24 | **Schedule-Free Optimization** | The Road Less Scheduled | Removes explicit LR decay horizon via iterate averaging — strong baseline for continual runs. | [arXiv](https://arxiv.org/abs/2405.15682) |
| `2405.18392` | 2024-05-28 | **WSD & Infinite LR Schedules** | Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations | Scaling laws and compute-optimal training beyond fixed cosine training durations. | [arXiv](https://arxiv.org/abs/2405.18392) |
| `2409.03137` | 2024-09-05 | **AdEMAMix** | The AdEMAMix Optimizer: Better, Faster, Older | Dual-EMA momentum optimizer achieving faster convergence and higher data efficiency than AdamW. | [arXiv](https://arxiv.org/abs/2409.03137) |
| `2409.11321` | 2024-09-17 | **SOAP** | SOAP: Improving and Stabilizing Shampoo using Adam | Shampoo with Adam in the preconditioner's eigenbasis — major step/wall-clock speedup over AdamW. | [arXiv](https://arxiv.org/abs/2409.11321) |
| `2409.12517` | 2024-09-19 | **Scaling FP8 to Trillion Tokens** | Scaling FP8 training to trillion-token LLMs | Uncovers late-stage SwiGLU outlier spikes in FP8 training and fixes them with Smooth-SwiGLU + FP8 Adam. | [arXiv](https://arxiv.org/abs/2409.12517) |
| `2411.16085` | 2024-11-25 | **Cautious Optimizers** | Cautious Optimizers: Improving Training with One Line of Code | One-line sign-agreement masking improving convergence across AdamW and Lion. | [arXiv](https://arxiv.org/abs/2411.16085) |
| `2502.07529` | 2025-02-11 | **Scion (Norm-Constrained LMOs)** | Training Deep Learning Models with Norm-Constrained LMOs | Linear Minimization Oracle framework unifying spectral/norm-constrained optimizers with zero-shot transfer. | [arXiv](https://arxiv.org/abs/2502.07529) |
| `2502.16982` | 2025-02-24 | **Muon is Scalable** | Muon is Scalable for LLM Training | Moonshot AI proves Muon scales to 3B/16B MoE on 5.7T tokens with ~2x compute efficiency over AdamW. | [arXiv](https://arxiv.org/abs/2502.16982) |
| `2505.02222` | 2025-05-04 | **Practical Efficiency of Muon** | Practical Efficiency of Muon for Pretraining | Essential AI analysis of Muon's Pareto frontier, large-batch tolerance, and muP compatibility. | [arXiv](https://arxiv.org/abs/2505.02222) |
| `2505.13416` | 2025-05-19 | **Gluon (Muon & Scion Theory)** | Gluon: Making Muon & Scion Great Again! (Bridging Theory and Practice of LMO-based Optimizers for LLMs) | Theoretical & practical bridge explaining why layer-wise LMO optimizers like Muon/Scion beat AdamW. | [arXiv](https://arxiv.org/abs/2505.13416) |
| `2505.19115` | 2025-05-25 | **FP4 All the Way** | FP4 All the Way: Fully Quantized Training of LLMs | Fully quantized FP4 training across weights, activations, and gradients for LLMs. | [arXiv](https://arxiv.org/abs/2505.19115) |
| `2606.27153` | 2026-06-25 | **DMuon** | DMuon: Efficient Distributed Muon Training with Near-Adam Overhead | Distributed Muon runtime achieving near-AdamW per-step wall-clock latency at cluster scale. | [arXiv](https://arxiv.org/abs/2606.27153) |
| `2607.20548` | 2026-07-13 | **SOAP, Muon, and Beyond** | SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales | NVIDIA's 2026 large-scale study of SOAP & Muon up to multi-billion params, trillion tokens & 100M-token batches. | [arXiv](https://arxiv.org/abs/2607.20548) |
| `2609.35701` | 2026-09-28 | **MeqMuon** | MeqMuon: Matrix-Equilibrating Muon for LLM Pretraining | Matrix-Equilibrating Muon balancing row/column scales without second-moment memory states. | [arXiv](https://arxiv.org/abs/2609.35701) |
| `2610.17285` | 2026-10-12 | **G-Scion (Layer Geometry)** | Which Geometry on Which Layer? Measured Sign-Spectral Assignment in Mixed-Optimizer Training | Measures optimal sign vs. spectral geometry per layer in mixed-optimizer LLM training. | [arXiv](https://arxiv.org/abs/2610.17285) |
| `2610.37647` | 2026-10-27 | **MuonGS** | MuonGS: Pretraining LLMs with Relaxed Weight-Norm Control | Gram-Schmidt projection variant of Muon with relaxed weight-norm control for long pretraining horizons. | [arXiv](https://arxiv.org/abs/2610.37647) |
| `2611.07084` | 2026-11-04 | **DMuon-2** | DMuon-2: Scaling Matrix Optimizers in Data Parallelism with Topology-Aware Matrix Ownership and Communication | Topology-aware matrix ownership and communication for scaling matrix optimizers in data parallelism. | [arXiv](https://arxiv.org/abs/2611.07084) |

## 05-scaling-laws: Scaling Laws & Compute Multipliers
- **Scope:** Kaplan, Chinchilla, inference-optimal overtraining, data-constrained scaling, MoE scaling, precision scaling, and vocabulary scaling.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `2001.08361` | 2020-01-23 | **Kaplan Scaling Laws** | Scaling Laws for Neural Language Models | Original OpenAI power-law scaling laws for neural language models. | [arXiv](https://arxiv.org/abs/2001.08361) |
| `2203.15556` | 2022-03-29 | **Chinchilla Scaling Laws** | Training Compute-Optimal Large Language Models | Compute-optimal pretraining: ~20 tokens per parameter (D ~ 20N) and C ~ 6ND. | [arXiv](https://arxiv.org/abs/2203.15556) |
| `2305.16264` | 2023-05-25 | **Data-Constrained Scaling Laws** | Scaling Data-Constrained Language Models | How repeated epochs and synthetic data behave when unique tokens run out (~4 epochs sweet spot). | [arXiv](https://arxiv.org/abs/2305.16264) |
| `2401.00448` | 2023-12-31 | **Beyond Chinchilla (Inference-Optimal)** | Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws | Why modern labs deliberately overtrain small models (100-2000+ tok/param) to minimize total serving cost. | [arXiv](https://arxiv.org/abs/2401.00448) |
| `2402.07871` | 2024-02-12 | **Scaling Laws for Fine-Grained MoE** | Scaling Laws for Fine-Grained Mixture of Experts | How active parameters, total parameters, and granularity jointly determine MoE loss and efficiency. | [arXiv](https://arxiv.org/abs/2402.07871) |
| `2411.04330` | 2024-11-07 | **Scaling Laws for Precision** | Scaling Laws for Precision | Unified precision-aware scaling laws showing how FP8/FP4/INT4 bits trade off against parameter count and overtraining. | [arXiv](https://arxiv.org/abs/2411.04330) |
| `2605.01640` | 2026-05-02 | **Prescriptive Data-Constrained Scaling** | Prescriptive Scaling Laws for Data Constrained Training | 2026 refined prescriptive laws modeling excess loss under data repetition. | [arXiv](https://arxiv.org/abs/2605.01640) |

## 06-kernels-and-systems: GPU Kernels, Attention IO-Awareness & Distributed Training
- **Scope:** FlashAttention 1-4, Ring Attention, Megatron-LM, ZeRO, Activation Recomputation, and TorchTitan.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `1909.08053` | 2019-09-17 | **Megatron-LM** | Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism | Intra-layer tensor parallelism for training multi-billion parameter Transformers. | [arXiv](https://arxiv.org/abs/1909.08053) |
| `1910.02054` | 2019-10-04 | **ZeRO** | ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Sharding optimizer states, gradients, and parameters (ZeRO-1/2/3, foundation of FSDP). | [arXiv](https://arxiv.org/abs/1910.02054) |
| `2104.04473` | 2021-04-09 | **Megatron-LM 3D Parallelism** | Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM | Combining tensor, pipeline (interleaved 1F1B), and data parallelism at thousand-GPU scale. | [arXiv](https://arxiv.org/abs/2104.04473) |
| `2205.05198` | 2022-05-10 | **Sequence Parallelism & Selective Recomputation** | Reducing Activation Recomputation in Large Transformer Models | Cutting activation memory dramatically without full checkpointing overhead. | [arXiv](https://arxiv.org/abs/2205.05198) |
| `2205.14135` | 2022-05-27 | **FlashAttention** | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | IO-aware exact attention tiling in SRAM — eliminates O(N^2) HBM reads/writes. | [arXiv](https://arxiv.org/abs/2205.14135) |
| `2211.15841` | 2022-11-29 | **MegaBlocks** | MegaBlocks: Efficient Sparse Training with Mixture-of-Experts | Block-sparse GPU kernels eliminating token dropping and padding waste in Mixture-of-Experts training. | [arXiv](https://arxiv.org/abs/2211.15841) |
| `2211.17192` | 2022-11-30 | **Speculative Decoding** | Fast Inference from Transformers via Speculative Decoding | Exact lossless LLM decoding acceleration using a small draft model verified in parallel. | [arXiv](https://arxiv.org/abs/2211.17192) |
| `2304.11277` | 2023-04-21 | **PyTorch FSDP** | PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel | Meta's production Fully Sharded Data Parallel implementation scaling cleanly across thousands of GPUs. | [arXiv](https://arxiv.org/abs/2304.11277) |
| `2307.08691` | 2023-07-17 | **FlashAttention-2** | FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning | Better parallelism and warp work partitioning, ~2x faster than FlashAttention-1. | [arXiv](https://arxiv.org/abs/2307.08691) |
| `2309.06180` | 2023-09-12 | **PagedAttention (vLLM)** | Efficient Memory Management for Large Language Model Serving with PagedAttention | Virtual-memory-inspired KV-cache paging cutting serving memory waste near zero. | [arXiv](https://arxiv.org/abs/2309.06180) |
| `2309.14509` | 2023-09-25 | **DeepSpeed-Ulysses** | DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models | All-to-all head-sharded sequence parallelism scaling attention to million-token contexts. | [arXiv](https://arxiv.org/abs/2309.14509) |
| `2310.01889` | 2023-10-03 | **Ring Attention** | Ring Attention with Blockwise Transformers for Near-Infinite Context | Blockwise sequence parallelism overlapping KV ring comms with attention compute for near-infinite context. | [arXiv](https://arxiv.org/abs/2310.01889) |
| `2311.08105` | 2023-11-14 | **DiLoCo** | DiLoCo: Distributed Low-Communication Training of Language Models | Distributed Low-Communication pretraining across poorly connected islands using inner AdamW + outer Nesterov. | [arXiv](https://arxiv.org/abs/2311.08105) |
| `2401.10241` | 2023-11-30 | **Zero Bubble Pipeline Parallelism** | Zero Bubble Pipeline Parallelism | Splits backward into activation & weight grads to eliminate pipeline bubbles almost entirely. | [arXiv](https://arxiv.org/abs/2401.10241) |
| `2401.10774` | 2024-01-19 | **Medusa** | Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads | Multi-head parallel speculative decoding eliminating the separate draft model. | [arXiv](https://arxiv.org/abs/2401.10774) |
| `2401.15077` | 2024-01-26 | **EAGLE** | EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty | Feature-level autoregressive speculative drafting achieving 2-3x lossless inference speedup. | [arXiv](https://arxiv.org/abs/2401.15077) |
| `2407.08608` | 2024-07-11 | **FlashAttention-3** | FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision | Hopper H100 asynchrony, warp-specialization, and FP8 attention kernels. | [arXiv](https://arxiv.org/abs/2407.08608) |
| `2410.06511` | 2024-10-09 | **TorchTitan** | TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training | PyTorch-native production 3D-parallelism pretraining stack and scaling benchmarks. | [arXiv](https://arxiv.org/abs/2410.06511) |
| `2410.10989` | 2024-10-14 | **Liger Kernel** | Liger Kernel: Efficient Triton Kernels for LLM Training | Fused Triton kernels (RMSNorm, RoPE, SwiGLU, CrossEntropy) cutting VRAM ~60% and boosting throughput ~20%. | [arXiv](https://arxiv.org/abs/2410.10989) |
| `2410.20399` | 2024-10-27 | **ThunderKittens** | ThunderKittens: Simple, Fast, and Adorable AI Kernels | Tile-level CUDA DSL for writing H100/B200 tensor-core kernels with minimal boilerplate. | [arXiv](https://arxiv.org/abs/2410.20399) |
| `2603.05451` | 2026-03-05 | **FlashAttention-4** | FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | 2026 Blackwell kernel pipelining co-design for asymmetric hardware scaling. | [arXiv](https://arxiv.org/abs/2603.05451) |

## 07-rl-and-post-training: RL, Reasoning, Alignment & Test-Time Compute
- **Scope:** PPO, InstructGPT, DPO, SimPO, KTO, ORPO, GRPO/DeepSeekMath, DeepSeek-R1, DAPO, Dr. GRPO, and test-time compute scaling.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `1707.06347` | 2017-07-20 | **PPO** | Proximal Policy Optimization Algorithms | Proximal Policy Optimization — foundation of classic RLHF. | [arXiv](https://arxiv.org/abs/1707.06347) |
| `2203.02155` | 2022-03-04 | **InstructGPT** | Training language models to follow instructions with human feedback | The canonical SFT -> Reward Model -> PPO RLHF pipeline. | [arXiv](https://arxiv.org/abs/2203.02155) |
| `2203.14465` | 2022-03-28 | **STaR (Self-Taught Reasoner)** | STaR: Bootstrapping Reasoning With Reasoning | Bootstrapping chain-of-thought reasoning via rationalization and iterative self-training. | [arXiv](https://arxiv.org/abs/2203.14465) |
| `2212.08073` | 2022-12-15 | **Constitutional AI** | Constitutional AI: Harmlessness from AI Feedback | RLAIF pipeline using a written constitution to critique and revise outputs. | [arXiv](https://arxiv.org/abs/2212.08073) |
| `2305.18290` | 2023-05-29 | **DPO** | Direct Preference Optimization: Your Language Model is Secretly a Reward Model | Direct Preference Optimization — closed-form RLHF without a separate reward model. | [arXiv](https://arxiv.org/abs/2305.18290) |
| `2305.20050` | 2023-05-31 | **Let's Verify Step by Step (PRM800K)** | Let's Verify Step by Step | Process reward models outperform outcome reward models on multi-step math verification. | [arXiv](https://arxiv.org/abs/2305.20050) |
| `2402.01306` | 2024-02-02 | **KTO** | KTO: Model Alignment as Prospect Theoretic Optimization | Kahneman-Tversky Optimization — preference alignment from unpaired thumbs-up/down binary feedback. | [arXiv](https://arxiv.org/abs/2402.01306) |
| `2402.03300` | 2024-02-05 | **DeepSeekMath (GRPO)** | DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | Introduces Group Relative Policy Optimization (GRPO), eliminating the value/critic network. | [arXiv](https://arxiv.org/abs/2402.03300) |
| `2402.14740` | 2024-02-22 | **RLOO** | Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs | Back to basics: Leave-One-Out REINFORCE outperforming PPO with far lower variance & complexity. | [arXiv](https://arxiv.org/abs/2402.14740) |
| `2403.07691` | 2024-03-12 | **ORPO** | ORPO: Monolithic Preference Optimization without Reference Model | Monolithic single-stage SFT + odds-ratio preference alignment without a reference model. | [arXiv](https://arxiv.org/abs/2403.07691) |
| `2405.14734` | 2024-05-23 | **SimPO** | SimPO: Simple Preference Optimization with a Reference-Free Reward | Reference-free preference optimization with length-normalized reward margin. | [arXiv](https://arxiv.org/abs/2405.14734) |
| `2408.03314` | 2024-08-06 | **Scaling Test-Time Compute** | Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | How spending inference compute on search/verification trades off against pretraining model size. | [arXiv](https://arxiv.org/abs/2408.03314) |
| `2501.03262` | 2025-01-04 | **REINFORCE++** | REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization | Critic-free RL with global advantage normalization stabilizing both RLHF and reasoning runs. | [arXiv](https://arxiv.org/abs/2501.03262) |
| `2501.12948` | 2025-01-22 | **DeepSeek-R1** | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | Pure RLVR (GRPO) inducing emergent reasoning, self-verification, and long chain-of-thought. | [arXiv](https://arxiv.org/abs/2501.12948) |
| `2501.19393` | 2025-01-31 | **s1: Simple Test-Time Scaling** | s1: Simple test-time scaling | 1,000 curated examples + 'Wait' budget forcing matching o1-preview test-time scaling. | [arXiv](https://arxiv.org/abs/2501.19393) |
| `2503.14476` | 2025-03-18 | **DAPO** | DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Open-source large-scale LLM RL system fixing GRPO clip-higher, dynamic sampling, and length bias. | [arXiv](https://arxiv.org/abs/2503.14476) |
| `2503.20783` | 2025-03-26 | **Dr. GRPO (R1-Zero Analysis)** | Understanding R1-Zero-Like Training: A Critical Perspective | Critical diagnosis of GRPO length/difficulty biases and minimal unbiased RLVR recipe. | [arXiv](https://arxiv.org/abs/2503.20783) |
| `2504.05118` | 2025-04-07 | **VAPO** | VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks | Value-based augmented PPO fixing critic bias and sparsity for long-CoT reasoning. | [arXiv](https://arxiv.org/abs/2504.05118) |
| `2505.24864` | 2025-05-30 | **ProRL (Prolonged RL)** | ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models | Demonstrates prolonged RL with KL/reference resets genuinely expands OOD reasoning boundaries. | [arXiv](https://arxiv.org/abs/2505.24864) |
| `2507.18071` | 2025-07-24 | **GSPO (Qwen3 MoE RL)** | Group Sequence Policy Optimization | Group Sequence Policy Optimization shifting importance ratios to sequence level to stabilize MoE RL. | [arXiv](https://arxiv.org/abs/2507.18071) |

## 08-frontier-recipes: End-to-End Frontier Pretraining Technical Reports
- **Scope:** Complete open/semi-open pretraining blueprints with real FLOPs, GPU-hours, data mixes, and stability lessons.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `2304.01373` | 2023-04-03 | **Pythia** | Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling | EleutherAI's 70M-12B open suite with 154 intermediate checkpoints for studying scaling & memorization. | [arXiv](https://arxiv.org/abs/2304.01373) |
| `2307.09288` | 2023-07-18 | **Llama 2** | Llama 2: Open Foundation and Fine-Tuned Chat Models | Meta's 7B-70B 2T-token recipe introducing GQA and detailed iterative RLHF methodology. | [arXiv](https://arxiv.org/abs/2307.09288) |
| `2312.06550` | 2023-12-11 | **LLM360** | LLM360: Towards Fully Transparent Open-Source LLMs | Full open-source release of Amber 7B & CrystalCoder 7B with every checkpoint, data shard, and metric. | [arXiv](https://arxiv.org/abs/2312.06550) |
| `2401.02385` | 2024-01-04 | **TinyLlama** | TinyLlama: An Open-Source Small Language Model | 1.1B open model pretrained on 3T tokens using 16 A100s — classic small-cluster blueprint. | [arXiv](https://arxiv.org/abs/2401.02385) |
| `2404.06395` | 2024-04-09 | **MiniCPM (WSD Schedule)** | MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies | Small-model wind tunnel experiments + Warmup-Stable-Decay (WSD) LR schedule. | [arXiv](https://arxiv.org/abs/2404.06395) |
| `2407.21783` | 2024-07-31 | **Llama 3 Herd of Models** | The Llama 3 Herd of Models | Meta's 8B/70B/405B recipe: 15T tokens, 3.8e25 FLOPs, 16K H100s, reliability & infra numbers. | [arXiv](https://arxiv.org/abs/2407.21783) |
| `2408.00118` | 2024-07-31 | **Gemma 2** | Gemma 2: Improving Open Language Models at a Practical Size | Knowledge distillation from larger teacher during pretraining + logit soft-capping + local/global attn. | [arXiv](https://arxiv.org/abs/2408.00118) |
| `2412.15115` | 2024-12-19 | **Qwen2.5** | Qwen2.5 Technical Report | 18T-token pretraining suite across 0.5B-72B setting strong open-weight baselines. | [arXiv](https://arxiv.org/abs/2412.15115) |
| `2412.19437` | 2024-12-27 | **DeepSeek-V3** | DeepSeek-V3 Technical Report | 671B/37B MoE on 14.8T tokens in 2.788M H800 GPU-hours (~$5.58M) with FP8, MLA, MTP, aux-loss-free routing. | [arXiv](https://arxiv.org/abs/2412.19437) |
| `2501.00656` | 2024-12-31 | **OLMo 2** | 2 OLMo 2 Furious | Fully open 7B/13B/32B pretraining recipe: Dolmino mid-training annealing, QK-Norm, and soup merging. | [arXiv](https://arxiv.org/abs/2501.00656) |
| `2502.02737` | 2025-02-04 | **SmolLM2** | SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model | Data-centric 135M/360M/1.7B pretraining on 11T tokens — ideal blueprint for small-model runs. | [arXiv](https://arxiv.org/abs/2502.02737) |
| `2503.19786` | 2025-03-25 | **Gemma 3** | Gemma 3 Technical Report | 1B-27B open models with local/global sliding-window attention (5:1) to slash KV-cache memory. | [arXiv](https://arxiv.org/abs/2503.19786) |
| `2505.09388` | 2025-05-14 | **Qwen3** | Qwen3 Technical Report | 0.6B-235B dense & MoE family trained on 36T tokens with unified thinking/non-thinking modes. | [arXiv](https://arxiv.org/abs/2505.09388) |
| `2507.20534` | 2025-07-28 | **Kimi K2** | Kimi K2: Open Agentic Intelligence | 1T/32B MoE trained on 15.5T tokens with MuonClip (QK-clip) and zero loss spikes. | [arXiv](https://arxiv.org/abs/2507.20534) |
| `2512.02556` | 2025-12-02 | **DeepSeek-V3.2** | DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models | Late-2025 sparse attention & RL scaling follow-up pushing long-context efficiency and agentic performance. | [arXiv](https://arxiv.org/abs/2512.02556) |
| `2512.13961` | 2025-12-15 | **Olmo 3** | Olmo 3 | AI2's late-2025 fully open 7B/32B pretraining + mid-training + thinking RL lifecycle. | [arXiv](https://arxiv.org/abs/2512.13961) |

## 09-personal-llm: Personal LLMs, Pluralistic Alignment & Efficient Adaptation
- **Scope:** PersonalLLM (2409.20296), PRISM, personalized preference alignment, federated/sample-efficient personalization, LoRA, and QLoRA.

| ID | Date | Short Name | Official Title | Why It Matters | Source |
|---|---|---|---|---|---|
| `2106.09685` | 2021-06-17 | **LoRA** | LoRA: Low-Rank Adaptation of Large Language Models | Low-Rank Adaptation — per-user trainable adapters in megabytes instead of gigabytes. | [arXiv](https://arxiv.org/abs/2106.09685) |
| `2304.11406` | 2023-04-22 | **LaMP (Personalization Benchmark)** | LaMP: When Large Language Models Meet Personalization | Seven personalized text classification & generation tasks evaluating user-profile retrieval. | [arXiv](https://arxiv.org/abs/2304.11406) |
| `2305.14314` | 2023-05-23 | **QLoRA** | QLoRA: Efficient Finetuning of Quantized LLMs | 4-bit NormalFloat quantized base weights + LoRA for fine-tuning large models on a single GPU. | [arXiv](https://arxiv.org/abs/2305.14314) |
| `2310.05344` | 2023-10-09 | **SteerLM** | SteerLM: Attribute Conditioned SFT as an (User-Steerable) Alternative to RLHF | Attribute-conditioned SFT allowing users to steer verbosity, complexity, and tone at inference time. | [arXiv](https://arxiv.org/abs/2310.05344) |
| `2310.08560` | 2023-10-12 | **MemGPT** | MemGPT: Towards LLMs as Operating Systems | OS-inspired virtual context management giving personal LLMs persistent hierarchical memory. | [arXiv](https://arxiv.org/abs/2310.08560) |
| `2310.11564` | 2023-10-17 | **Personalized Soups** | Personalized Soups: Personalized Large Language Model Alignment via Post-hoc Parameter Merging | Post-hoc parameter merging of multi-objective aligned models to match each user's taste. | [arXiv](https://arxiv.org/abs/2310.11564) |
| `2311.03285` | 2023-11-06 | **S-LoRA** | S-LoRA: Serving Thousands of Concurrent LoRA Adapters | Unified paging & custom kernels to serve thousands of per-user LoRA adapters on a single GPU. | [arXiv](https://arxiv.org/abs/2311.03285) |
| `2402.05133` | 2024-02-06 | **Personalized-RLHF (P-RLHF)** | Personalized Language Modeling from Personalized Human Feedback | Lightweight user preference model co-trained with an LLM for individualized human feedback. | [arXiv](https://arxiv.org/abs/2402.05133) |
| `2402.09353` | 2024-02-14 | **DoRA** | DoRA: Weight-Decomposed Low-Rank Adaptation | Weight-Decomposed LoRA splitting magnitude and direction to close the gap with full fine-tuning. | [arXiv](https://arxiv.org/abs/2402.09353) |
| `2403.13787` | 2024-03-20 | **RewardBench** | RewardBench: Evaluating Reward Models for Language Modeling | Standard open benchmark for evaluating the reward models behind RLHF and PersonalLLM ensembles. | [arXiv](https://arxiv.org/abs/2403.13787) |
| `2404.16019` | 2024-04-24 | **PRISM Alignment Dataset** | The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models | Participatory, individualized human feedback from 1,500 people across 75 countries. | [arXiv](https://arxiv.org/abs/2404.16019) |
| `2406.08673` | 2024-06-12 | **HelpSteer2** | HelpSteer2: Open-source dataset for training top-performing reward models | Open multi-attribute preference dataset (helpfulness, correctness, coherence, complexity, verbosity). | [arXiv](https://arxiv.org/abs/2406.08673) |
| `2406.20094` | 2024-06-28 | **PersonaHub (1B Personas)** | Scaling Synthetic Data Creation with 1,000,000,000 Personas | Synthesizing 1 billion diverse personas from web text for synthetic data & personalization. | [arXiv](https://arxiv.org/abs/2406.20094) |
| `2407.17387` | 2024-07-24 | **Persona (Pluralistic Testbed)** | PERSONA: A Reproducible Testbed for Pluralistic Alignment | Reproducible benchmark for pluralistic alignment across diverse simulated personas. | [arXiv](https://arxiv.org/abs/2407.17387) |
| `2409.20296` | 2024-09-30 | **PersonalLLM** | PersonalLLM: Tailoring LLMs to Individual Preferences | Zollo et al. (ICLR 2025): Tailoring LLMs to idiosyncratic individual preferences via preference ensembles & ICL. | [arXiv](https://arxiv.org/abs/2409.20296) |
| `2503.09925` | 2025-03-13 | **PluralLLM (Federated)** | PluralLLM: Pluralistic Alignment in LLMs via Federated Learning | Federated pluralistic alignment learning preference models across users without sharing private logs. | [arXiv](https://arxiv.org/abs/2503.09925) |
| `2504.07070` | 2025-04-09 | **Survey: Personalized & Pluralistic Alignment** | A Survey on Personalized and Pluralistic Preference Alignment in Large Language Models | Comprehensive 2025 taxonomy of individual preference modeling, routing, prompting, and fine-tuning. | [arXiv](https://arxiv.org/abs/2504.07070) |
| `2603.10009` | 2026-02-17 | **Personalized GRPO** | Personalized Group Relative Policy Optimization for Heterogenous Preference Alignment | Adapting group-relative RL optimization to individual user preference profiles. | [arXiv](https://arxiv.org/abs/2603.10009) |
| `2610.00061` | 2026-09-04 | **GAP-DPO** | Gradient-Aligned Pair Selection for Personalized Preference Optimization | Gradient-Aligned Pair Selection for data-efficient Personalized Preference Optimization. | [arXiv](https://arxiv.org/abs/2610.00061) |
| `2611.22210` | 2026-11-17 | **Sample-Efficient Personalized Alignment** | Sample-efficient Personalization of Large Language Model Alignment with Multidimensional User Preference Data | Multidimensional user preference alignment under sparse per-user interaction budgets. | [arXiv](https://arxiv.org/abs/2611.22210) |
