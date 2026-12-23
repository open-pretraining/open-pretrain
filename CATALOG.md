# Open Pretraining research catalog

**A great big thank-you to the researchers who share their work in public.** Every time you publish a paper, release weights, explain a failed run, or answer a stranger’s question, you give someone else a place to start. The research credit belongs to you.

Assembled by [Evan Volgas (ashita.ai)](https://ashita.ai) · [Our manifesto](https://openpretrain.ai/manifesto/) · [Revision log](CHANGELOG.md)

Generated from [papers.csv](catalog/papers.csv) and cached arXiv metadata. [Suggest a paper](CONTRIBUTING.md) or [search by any author](https://openpretrain.ai/#papers).

159 papers across 9 topics. Each entry links to the original arXiv record and its license.

Descriptive metadata comes from [arXiv](https://info.arxiv.org/help/api/tou.html) under CC0. The papers retain their individual licenses. PDFs and full-text extracts stay local.

[Abstracts as plain text](corpus/abstracts.txt) · [Abstracts as JSON Lines](corpus/abstracts.jsonl)

We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.

Our recommended fallback for a difficult pretraining question is an earlier paper.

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

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`2101.00027`](https://arxiv.org/abs/2101.00027) | 2020-12-31 | **The Pile**<br>The Pile: An 800GB Dataset of Diverse Text for Language Modeling | Leo Gao et al. | EleutherAI's classic 825 GiB diverse open pretraining corpus that set the open data standard. |
| [`2107.06499`](https://arxiv.org/abs/2107.06499) | 2021-07-14 | **Deduplicating Training Data**<br>Deduplicating Training Data Makes Language Models Better | Katherine Lee et al. | Classic proof that deduplicating corpora cuts memorization and improves step efficiency. |
| [`2303.09540`](https://arxiv.org/abs/2303.09540) | 2023-03-16 | **SemDeDup**<br>SemDeDup: Data-efficient learning at web-scale through semantic deduplication | Amro Abbas et al. | Embedding-based semantic deduplication cutting web dataset size in half without losing performance. |
| [`2305.10429`](https://arxiv.org/abs/2305.10429) | 2023-05-17 | **DoReMi**<br>DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining | Sang Michael Xie et al. | Using small proxy models to optimize domain data mixture weights for larger pretraining runs. |
| [`2305.17493`](https://arxiv.org/abs/2305.17493) | 2023-05-27 | **Model Collapse (Curse of Recursion)**<br>The Curse of Recursion: Training on Generated Data Makes Models Forget | Ilia Shumailov et al. | Shows how naive recursive training on synthetic outputs collapses distribution tails. |
| [`2306.01116`](https://arxiv.org/abs/2306.01116) | 2023-06-01 | **RefinedWeb**<br>The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only | Guilherme Penedo et al. | Proved properly filtered & deduplicated web data alone outperforms curated mixtures. |
| [`2306.11644`](https://arxiv.org/abs/2306.11644) | 2023-06-20 | **Textbooks Are All You Need (Phi-1)**<br>Textbooks Are All You Need | Suriya Gunasekar et al. | Synthetic textbook-quality data as a massive compute multiplier for small models. |
| [`2402.00159`](https://arxiv.org/abs/2402.00159) | 2024-01-31 | **Dolma**<br>Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research | Luca Soldaini et al. | AI2's 3T open pretraining corpus, pipeline, decontamination, and mixing methodology. |
| [`2402.19173`](https://arxiv.org/abs/2402.19173) | 2024-02-29 | **StarCoder2 & The Stack v2**<br>StarCoder 2 and The Stack v2: The Next Generation | Anton Lozhkov et al. | Code pretraining corpus & recipe spanning 600+ programming languages from Software Heritage. |
| [`2403.08763`](https://arxiv.org/abs/2403.08763) | 2024-03-13 | **Continual Pretraining Scaling**<br>Simple and Scalable Strategies to Continually Pre-train Large Language Models | Adam Ibrahim et al. | Simple, scalable LR re-warming + replay recipes for continually pretraining base LLMs. |
| [`2403.16952`](https://arxiv.org/abs/2403.16952) | 2024-03-25 | **Data Mixing Laws**<br>Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance | Jiasheng Ye et al. | Quantitative scaling laws for predicting loss as a function of pretraining domain mix. |
| [`2406.11794`](https://arxiv.org/abs/2406.11794) | 2024-06-17 | **DCLM**<br>DataComp-LM: In search of the next generation of training sets for language models | Jeffrey Li et al. | DataComp-LM benchmark & model-based filtering recipes across 240T Common Crawl tokens. |
| [`2406.17557`](https://arxiv.org/abs/2406.17557) | 2024-06-25 | **FineWeb**<br>The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale | Guilherme Penedo et al. | 15T-token web corpus & FineWeb-Edu; gold-standard Common Crawl filtering/dedup ablations. |
| [`2412.02595`](https://arxiv.org/abs/2412.02595) | 2024-12-03 | **Nemotron-CC**<br>Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset | Dan Su et al. | Classifier ensembling + synthetic rephrasing for high-quality long-horizon (15T+) pretraining. |
| [`2412.08905`](https://arxiv.org/abs/2412.08905) | 2024-12-12 | **Phi-4 (Synthetic Data)**<br>Phi-4 Technical Report | Marah Abdin et al. | 14B model demonstrating strategic synthetic data pipelines across pretraining and post-training. |
| [`2505.05427`](https://arxiv.org/abs/2505.05427) | 2025-05-08 | **Ultra-FineWeb**<br>Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data | Yudong Wang et al. | FastText classifier filtering & verification pipeline over 1T English + 120B Chinese high-quality tokens. |
| [`2509.14786`](https://arxiv.org/abs/2509.14786) | 2025-09-18 | **Marin Data-Efficient Pretraining**<br>Pre-training under infinite compute | Konwoo Kim et al. | Data-efficient pretraining algorithms in fixed-data / high-compute regimes from the open Marin community. |

## 02-tokenizers: Tokenizers, Subwords, Byte-Level & Dynamic Chunking
- **Scope:** BPE, SuperBPE, vocabulary scaling, tokenizer efficiency, Byte Latent Transformer (BLT), and H-Net.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`1508.07909`](https://arxiv.org/abs/1508.07909) | 2015-08-31 | **Neural Machine Translation with BPE**<br>Neural Machine Translation of Rare Words with Subword Units | Rico Sennrich, Barry Haddow, Alexandra Birch | The original subword BPE paper that underpins modern LLM tokenization. |
| [`2402.01035`](https://arxiv.org/abs/2402.01035) | 2024-02-01 | **Tokenizer Choices for Pretraining**<br>Getting the most out of your tokenizer for pre-training and domain adaptation | Gautier Dagan, Gabriel Synnaeve, Baptiste Rozière | Empirical guide to vocab size, regex pre-tokenization, compression, and domain adaptation. |
| [`2407.13623`](https://arxiv.org/abs/2407.13623) | 2024-07-18 | **Scaling Laws with Vocabulary**<br>Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies | Chaofan Tao et al. | Shows optimal vocabulary size scales with compute/model size; larger models deserve larger vocabs. |
| [`2412.09871`](https://arxiv.org/abs/2412.09871) | 2024-12-13 | **Byte Latent Transformer (BLT)**<br>Byte Latent Transformer: Patches Scale Better Than Tokens | Artidoro Pagnoni et al. | Tokenizer-free raw-byte model using dynamic entropy-based patching up to 8B / 4T bytes. |
| [`2503.13423`](https://arxiv.org/abs/2503.13423) | 2025-03-17 | **SuperBPE**<br>SuperBPE: Space Travel for Language Models | Alisa Liu et al. | Multi-word 'superword' BPE crossing whitespace boundaries: up to 33% fewer tokens & big benchmark gains. |
| [`2507.07955`](https://arxiv.org/abs/2507.07955) | 2025-07-10 | **H-Net (Dynamic Chunking)**<br>Dynamic Chunking for End-to-End Hierarchical Sequence Modeling | Sukjun Hwang, Brandon Wang, Albert Gu | End-to-end learned hierarchical chunking replacing static BPE tokenizers entirely. |
| [`2605.08044`](https://arxiv.org/abs/2605.08044) | 2026-05-08 | **Fast Byte Latent Transformer**<br>Fast Byte Latent Transformer | Julie Kallini et al. | Block-wise diffusion & self-speculation to solve autoregressive latency in byte-level LLMs. |

## 03-architectures: Model Architectures, Attention, MoE & State-Space Hybrids
- **Scope:** Core transformer blocks, RoPE/YaRN, GQA/MLA, SwiGLU, RMSNorm, QK-Norm, MoE, Mamba-2, Multi-Token Prediction, and mHC.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`1706.03762`](https://arxiv.org/abs/1706.03762) | 2017-06-12 | **Attention Is All You Need**<br>Attention Is All You Need | Ashish Vaswani et al. | The original Transformer architecture paper. |
| [`1910.07467`](https://arxiv.org/abs/1910.07467) | 2019-10-16 | **RMSNorm**<br>Root Mean Square Layer Normalization | Biao Zhang, Rico Sennrich | Root Mean Square Layer Normalization — standard normalization in modern LLMs. |
| [`2002.05202`](https://arxiv.org/abs/2002.05202) | 2020-02-12 | **GLU Variants (SwiGLU)**<br>GLU Variants Improve Transformer | Noam Shazeer | SwiGLU/GeGLU feed-forward blocks used in Llama, Qwen, DeepSeek, OLMo, and Gemma. |
| [`2101.03961`](https://arxiv.org/abs/2101.03961) | 2021-01-11 | **Switch Transformers**<br>Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | William Fedus, Barret Zoph, Noam Shazeer | Foundational simplified top-1 sparse Mixture-of-Experts (MoE) architecture. |
| [`2104.09864`](https://arxiv.org/abs/2104.09864) | 2021-04-20 | **RoFormer (RoPE)**<br>RoFormer: Enhanced Transformer with Rotary Position Embedding | Jianlin Su et al. | Rotary Position Embeddings — the de facto positional encoding of modern LLMs. |
| [`2302.05442`](https://arxiv.org/abs/2302.05442) | 2023-02-10 | **QK-Norm / Scaling ViT to 22B**<br>Scaling Vision Transformers to 22 Billion Parameters | Mostafa Dehghani et al. | Introduces QK-Norm to prevent attention logit growth and training divergence at scale. |
| [`2305.13245`](https://arxiv.org/abs/2305.13245) | 2023-05-22 | **GQA (Grouped-Query Attention)**<br>GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints | Joshua Ainslie et al. | KV-cache compression trading negligible quality for large inference bandwidth savings. |
| [`2309.00071`](https://arxiv.org/abs/2309.00071) | 2023-08-31 | **YaRN**<br>YaRN: Efficient Context Window Extension of Large Language Models | Bowen Peng et al. | Compute-efficient RoPE context window extension to 64K-128K+ tokens. |
| [`2401.04088`](https://arxiv.org/abs/2401.04088) | 2024-01-08 | **Mixtral of Experts**<br>Mixtral of Experts | Albert Q. Jiang et al. | Sparse 8x7B MoE proving open MoE models can beat much larger dense baselines at a fraction of inference FLOPs. |
| [`2401.06066`](https://arxiv.org/abs/2401.06066) | 2024-01-11 | **DeepSeekMoE**<br>DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models | Damai Dai et al. | Fine-grained expert segmentation + shared experts for superior MoE specialization. |
| [`2404.19737`](https://arxiv.org/abs/2404.19737) | 2024-04-30 | **Multi-Token Prediction (MTP)**<br>Better & Faster Large Language Models via Multi-token Prediction | Fabian Gloeckle et al. | Training models to predict multiple future tokens at once — stronger representations & faster decoding. |
| [`2405.04434`](https://arxiv.org/abs/2405.04434) | 2024-05-07 | **DeepSeek-V2 (MLA)**<br>DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model | DeepSeek-AI et al. | Introduces Multi-head Latent Attention (MLA) for radical KV-cache compression. |
| [`2405.21060`](https://arxiv.org/abs/2405.21060) | 2024-05-31 | **Mamba-2 (Transformers are SSMs)**<br>Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality | Tri Dao, Albert Gu | State Space Duality unifying structured SSMs and attention for sub-quadratic architectures. |
| [`2408.15664`](https://arxiv.org/abs/2408.15664) | 2024-08-28 | **Auxiliary-Loss-Free MoE Balancing**<br>Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts | Lean Wang et al. | DeepSeek's dynamic bias update achieving balanced MoE expert routing without quality-hurting aux losses. |
| [`2409.02060`](https://arxiv.org/abs/2409.02060) | 2024-09-03 | **OLMoE**<br>OLMoE: Open Mixture-of-Experts Language Models | Niklas Muennighoff et al. | Fully open 1B-active / 7B-total MoE analyzing routing specialization, upcycling, and training dynamics. |
| [`2410.05258`](https://arxiv.org/abs/2410.05258) | 2024-10-07 | **Differential Transformer**<br>Differential Transformer | Tianzhu Ye et al. | Cancels attention noise via paired softmax difference, improving retrieval and reducing hallucination. |
| [`2412.06464`](https://arxiv.org/abs/2412.06464) | 2024-12-09 | **Gated DeltaNet**<br>Gated Delta Networks: Improving Mamba2 with Delta Rule | Songlin Yang, Jan Kautz, Ali Hatamizadeh | Improves Mamba-2 linear attention with the delta rule and gating for stronger recall. |
| [`2501.00663`](https://arxiv.org/abs/2501.00663) | 2024-12-31 | **Titans (Test-Time Memory)**<br>Titans: Learning to Memorize at Test Time | Ali Behrouz, Peilin Zhong, Vahab Mirrokni | Google's neural long-term memory module learning to memorize at test time alongside attention. |
| [`2502.11089`](https://arxiv.org/abs/2502.11089) | 2025-02-16 | **Native Sparse Attention (NSA)**<br>Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention | Jingyang Yuan et al. | DeepSeek's hardware-aligned, natively trainable sparse attention for ultra-long contexts. |
| [`2502.13189`](https://arxiv.org/abs/2502.13189) | 2025-02-18 | **MoBA (Mixture of Block Attention)**<br>MoBA: Mixture of Block Attention for Long-Context LLMs | Enzhe Lu et al. | Moonshot AI's trainable sparse block attention routing for long-context LLMs. |
| [`2503.14456`](https://arxiv.org/abs/2503.14456) | 2025-03-18 | **RWKV-7 (Goose)**<br>RWKV-7 "Goose" with Expressive Dynamic State Evolution | Bo Peng et al. | Expressive dynamic state-evolution RNN architecture competitive with Transformers at O(1) memory. |
| [`2512.24880`](https://arxiv.org/abs/2512.24880) | 2025-12-31 | **mHC (DeepSeek)**<br>mHC: Manifold-Constrained Hyper-Connections | Zhenda Xie et al. | Manifold-Constrained Hyper-Connections restoring identity-mapping stability in widened residual streams. |

## 04-optimizers-and-precision: Optimizers, Schedules, Parameterization & Low-Precision Training
- **Scope:** AdamW, Muon, SOAP, AdEMAMix, Schedule-Free, WSD, muP, FP8/FP4 training, and large-batch stability.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`1711.05101`](https://arxiv.org/abs/1711.05101) | 2017-11-14 | **AdamW**<br>Decoupled Weight Decay Regularization | Ilya Loshchilov, Frank Hutter | Decoupled Weight Decay Regularization — the baseline optimizer for a decade of LLMs. |
| [`2203.03466`](https://arxiv.org/abs/2203.03466) | 2022-03-07 | **muP (Tensor Programs V)**<br>Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer | Greg Yang et al. | Maximal Update Parameterization for zero-shot hyperparameter transfer from small to giant models. |
| [`2208.07339`](https://arxiv.org/abs/2208.07339) | 2022-08-15 | **LLM.int8()**<br>LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Tim Dettmers et al. | Vector-wise INT8 quantization with mixed-precision outlier decomposition. |
| [`2210.17323`](https://arxiv.org/abs/2210.17323) | 2022-10-31 | **GPTQ**<br>GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | Elias Frantar et al. | One-shot second-order post-training quantization to 3-4 bits with minimal perplexity loss. |
| [`2211.10438`](https://arxiv.org/abs/2211.10438) | 2022-11-18 | **SmoothQuant**<br>SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models | Guangxuan Xiao et al. | Migrates activation outliers into weights to unlock lossless W8A8 INT8 inference. |
| [`2302.06675`](https://arxiv.org/abs/2302.06675) | 2023-02-13 | **Lion**<br>Symbolic Discovery of Optimization Algorithms | Xiangning Chen et al. | Sign-momentum optimizer discovered via symbolic program search; lower memory than AdamW. |
| [`2306.00978`](https://arxiv.org/abs/2306.00978) | 2023-06-01 | **AWQ**<br>AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Ji Lin et al. | Activation-aware weight quantization protecting the salient ~1% of weights for fast 4-bit inference. |
| [`2309.14322`](https://arxiv.org/abs/2309.14322) | 2023-09-25 | **Small-Scale Proxies for Stability**<br>Small-scale proxies for large-scale Transformer training instabilities | Mitchell Wortsman et al. | Diagnosing and preventing loss spikes, z-loss, and attention logit blowups at scale. |
| [`2310.10537`](https://arxiv.org/abs/2310.10537) | 2023-10-16 | **Microscaling (MX) Formats**<br>Microscaling Data Formats for Deep Learning | Bita Darvish Rouhani et al. | OCP block-scaled MXFP8/MXFP6/MXFP4 formats powering Blackwell-generation low-precision training. |
| [`2310.18313`](https://arxiv.org/abs/2310.18313) | 2023-10-27 | **FP8-LM**<br>FP8-LM: Training FP8 Large Language Models | Houwen Peng et al. | FP8 mixed-precision framework cutting memory and communication overhead for LLM training. |
| [`2402.04396`](https://arxiv.org/abs/2402.04396) | 2024-02-06 | **QuIP#**<br>QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Albert Tseng et al. | Hadamard incoherence processing + lattice vector quantization pushing 2-bit LLMs. |
| [`2402.17764`](https://arxiv.org/abs/2402.17764) | 2024-02-27 | **BitNet b1.58**<br>The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Shuming Ma et al. | Native ternary {-1, 0, +1} LLM pretraining matching FP16 perplexity with radical energy & memory savings. |
| [`2405.15682`](https://arxiv.org/abs/2405.15682) | 2024-05-24 | **Schedule-Free Optimization**<br>The Road Less Scheduled | Aaron Defazio et al. | Removes explicit LR decay horizon via iterate averaging — strong baseline for continual runs. |
| [`2405.18392`](https://arxiv.org/abs/2405.18392) | 2024-05-28 | **WSD & Infinite LR Schedules**<br>Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations | Alexander Hägele et al. | Scaling laws and compute-optimal training beyond fixed cosine training durations. |
| [`2409.03137`](https://arxiv.org/abs/2409.03137) | 2024-09-05 | **AdEMAMix**<br>The AdEMAMix Optimizer: Better, Faster, Older | Matteo Pagliardini, Pierre Ablin, David Grangier | Dual-EMA momentum optimizer achieving faster convergence and higher data efficiency than AdamW. |
| [`2409.11321`](https://arxiv.org/abs/2409.11321) | 2024-09-17 | **SOAP**<br>SOAP: Improving and Stabilizing Shampoo using Adam | Nikhil Vyas et al. | Shampoo with Adam in the preconditioner's eigenbasis — major step/wall-clock speedup over AdamW. |
| [`2409.12517`](https://arxiv.org/abs/2409.12517) | 2024-09-19 | **Scaling FP8 to Trillion Tokens**<br>Scaling FP8 training to trillion-token LLMs | Maxim Fishman et al. | Uncovers late-stage SwiGLU outlier spikes in FP8 training and fixes them with Smooth-SwiGLU + FP8 Adam. |
| [`2411.16085`](https://arxiv.org/abs/2411.16085) | 2024-11-25 | **Cautious Optimizers**<br>Cautious Optimizers: Improving Training with One Line of Code | Kaizhao Liang et al. | One-line sign-agreement masking improving convergence across AdamW and Lion. |
| [`2502.07529`](https://arxiv.org/abs/2502.07529) | 2025-02-11 | **Scion (Norm-Constrained LMOs)**<br>Training Deep Learning Models with Norm-Constrained LMOs | Thomas Pethick et al. | Linear Minimization Oracle framework unifying spectral/norm-constrained optimizers with zero-shot transfer. |
| [`2502.16982`](https://arxiv.org/abs/2502.16982) | 2025-02-24 | **Muon is Scalable**<br>Muon is Scalable for LLM Training | Jingyuan Liu et al. | Moonshot AI proves Muon scales to 3B/16B MoE on 5.7T tokens with ~2x compute efficiency over AdamW. |
| [`2505.02222`](https://arxiv.org/abs/2505.02222) | 2025-05-04 | **Practical Efficiency of Muon**<br>Practical Efficiency of Muon for Pretraining | Essential AI et al. | Essential AI analysis of Muon's Pareto frontier, large-batch tolerance, and muP compatibility. |
| [`2505.13416`](https://arxiv.org/abs/2505.13416) | 2025-05-19 | **Gluon (Muon & Scion Theory)**<br>Gluon: Making Muon & Scion Great Again! (Bridging Theory and Practice of LMO-based Optimizers for LLMs) | Artem Riabinin et al. | Theoretical & practical bridge explaining why layer-wise LMO optimizers like Muon/Scion beat AdamW. |
| [`2505.19115`](https://arxiv.org/abs/2505.19115) | 2025-05-25 | **FP4 All the Way**<br>FP4 All the Way: Fully Quantized Training of LLMs | Brian Chmiel et al. | Fully quantized FP4 training across weights, activations, and gradients for LLMs. |
| [`2606.27153`](https://arxiv.org/abs/2606.27153) | 2026-06-25 | **DMuon**<br>DMuon: Efficient Distributed Muon Training with Near-Adam Overhead | Vincent Chen et al. | Distributed Muon runtime achieving near-AdamW per-step wall-clock latency at cluster scale. |
| [`2607.20548`](https://arxiv.org/abs/2607.20548) | 2026-07-13 | **SOAP, Muon, and Beyond**<br>SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales | Mikail Khona et al. | NVIDIA's 2026 large-scale study of SOAP & Muon up to multi-billion params, trillion tokens & 100M-token batches. |
| [`2609.35701`](https://arxiv.org/abs/2609.35701) | 2026-09-28 | **MeqMuon**<br>MeqMuon: Matrix-Equilibrating Muon for LLM Pretraining | Chang-Wei Shi, Xu Wang, Wu-Jun Li | Matrix-Equilibrating Muon balancing row/column scales without second-moment memory states. |
| [`2610.17285`](https://arxiv.org/abs/2610.17285) | 2026-10-12 | **G-Scion (Layer Geometry)**<br>Which Geometry on Which Layer? Measured Sign-Spectral Assignment in Mixed-Optimizer Training | Hiroki Naganuma et al. | Measures optimal sign vs. spectral geometry per layer in mixed-optimizer LLM training. |
| [`2610.37647`](https://arxiv.org/abs/2610.37647) | 2026-10-27 | **MuonGS**<br>MuonGS: Pretraining LLMs with Relaxed Weight-Norm Control | Athanasios Glentis, Dawei Li, Mingyi Hong | Gram-Schmidt projection variant of Muon with relaxed weight-norm control for long pretraining horizons. |
| [`2611.07084`](https://arxiv.org/abs/2611.07084) | 2026-11-04 | **DMuon-2**<br>DMuon-2: Scaling Matrix Optimizers in Data Parallelism with Topology-Aware Matrix Ownership and Communication | Starrick Liu et al. | Topology-aware matrix ownership and communication for scaling matrix optimizers in data parallelism. |

## 05-scaling-laws: Scaling Laws & Compute Multipliers
- **Scope:** Kaplan, Chinchilla, inference-optimal overtraining, data-constrained scaling, MoE scaling, precision scaling, and vocabulary scaling.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`2001.08361`](https://arxiv.org/abs/2001.08361) | 2020-01-23 | **Kaplan Scaling Laws**<br>Scaling Laws for Neural Language Models | Jared Kaplan et al. | Original OpenAI power-law scaling laws for neural language models. |
| [`2203.15556`](https://arxiv.org/abs/2203.15556) | 2022-03-29 | **Chinchilla Scaling Laws**<br>Training Compute-Optimal Large Language Models | Jordan Hoffmann et al. | Compute-optimal pretraining: ~20 tokens per parameter (D ~ 20N) and C ~ 6ND. |
| [`2305.16264`](https://arxiv.org/abs/2305.16264) | 2023-05-25 | **Data-Constrained Scaling Laws**<br>Scaling Data-Constrained Language Models | Niklas Muennighoff et al. | How repeated epochs and synthetic data behave when unique tokens run out (~4 epochs sweet spot). |
| [`2401.00448`](https://arxiv.org/abs/2401.00448) | 2023-12-31 | **Beyond Chinchilla (Inference-Optimal)**<br>Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws | Nikhil Sardana et al. | Why modern labs deliberately overtrain small models (100-2000+ tok/param) to minimize total serving cost. |
| [`2402.07871`](https://arxiv.org/abs/2402.07871) | 2024-02-12 | **Scaling Laws for Fine-Grained MoE**<br>Scaling Laws for Fine-Grained Mixture of Experts | Jakub Krajewski et al. | How active parameters, total parameters, and granularity jointly determine MoE loss and efficiency. |
| [`2411.04330`](https://arxiv.org/abs/2411.04330) | 2024-11-07 | **Scaling Laws for Precision**<br>Scaling Laws for Precision | Tanishq Kumar et al. | Unified precision-aware scaling laws showing how FP8/FP4/INT4 bits trade off against parameter count and overtraining. |
| [`2605.01640`](https://arxiv.org/abs/2605.01640) | 2026-05-02 | **Prescriptive Data-Constrained Scaling**<br>Prescriptive Scaling Laws for Data Constrained Training | Justin Lovelace et al. | 2026 refined prescriptive laws modeling excess loss under data repetition. |

## 06-kernels-and-systems: GPU Kernels, Attention IO-Awareness & Distributed Training
- **Scope:** FlashAttention 1-4, Ring Attention, Megatron-LM, ZeRO, Activation Recomputation, and TorchTitan.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`1909.08053`](https://arxiv.org/abs/1909.08053) | 2019-09-17 | **Megatron-LM**<br>Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism | Mohammad Shoeybi et al. | Intra-layer tensor parallelism for training multi-billion parameter Transformers. |
| [`1910.02054`](https://arxiv.org/abs/1910.02054) | 2019-10-04 | **ZeRO**<br>ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Samyam Rajbhandari et al. | Sharding optimizer states, gradients, and parameters (ZeRO-1/2/3, foundation of FSDP). |
| [`2104.04473`](https://arxiv.org/abs/2104.04473) | 2021-04-09 | **Megatron-LM 3D Parallelism**<br>Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM | Deepak Narayanan et al. | Combining tensor, pipeline (interleaved 1F1B), and data parallelism at thousand-GPU scale. |
| [`2205.05198`](https://arxiv.org/abs/2205.05198) | 2022-05-10 | **Sequence Parallelism & Selective Recomputation**<br>Reducing Activation Recomputation in Large Transformer Models | Vijay Korthikanti et al. | Cutting activation memory dramatically without full checkpointing overhead. |
| [`2205.14135`](https://arxiv.org/abs/2205.14135) | 2022-05-27 | **FlashAttention**<br>FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | Tri Dao et al. | IO-aware exact attention tiling in SRAM — eliminates O(N^2) HBM reads/writes. |
| [`2211.15841`](https://arxiv.org/abs/2211.15841) | 2022-11-29 | **MegaBlocks**<br>MegaBlocks: Efficient Sparse Training with Mixture-of-Experts | Trevor Gale et al. | Block-sparse GPU kernels eliminating token dropping and padding waste in Mixture-of-Experts training. |
| [`2211.17192`](https://arxiv.org/abs/2211.17192) | 2022-11-30 | **Speculative Decoding**<br>Fast Inference from Transformers via Speculative Decoding | Yaniv Leviathan, Matan Kalman, Yossi Matias | Exact lossless LLM decoding acceleration using a small draft model verified in parallel. |
| [`2304.11277`](https://arxiv.org/abs/2304.11277) | 2023-04-21 | **PyTorch FSDP**<br>PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel | Yanli Zhao et al. | Meta's production Fully Sharded Data Parallel implementation scaling cleanly across thousands of GPUs. |
| [`2307.08691`](https://arxiv.org/abs/2307.08691) | 2023-07-17 | **FlashAttention-2**<br>FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning | Tri Dao | Better parallelism and warp work partitioning, ~2x faster than FlashAttention-1. |
| [`2309.06180`](https://arxiv.org/abs/2309.06180) | 2023-09-12 | **PagedAttention (vLLM)**<br>Efficient Memory Management for Large Language Model Serving with PagedAttention | Woosuk Kwon et al. | Virtual-memory-inspired KV-cache paging cutting serving memory waste near zero. |
| [`2309.14509`](https://arxiv.org/abs/2309.14509) | 2023-09-25 | **DeepSpeed-Ulysses**<br>DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models | Sam Ade Jacobs et al. | All-to-all head-sharded sequence parallelism scaling attention to million-token contexts. |
| [`2310.01889`](https://arxiv.org/abs/2310.01889) | 2023-10-03 | **Ring Attention**<br>Ring Attention with Blockwise Transformers for Near-Infinite Context | Hao Liu, Matei Zaharia, Pieter Abbeel | Blockwise sequence parallelism overlapping KV ring comms with attention compute for near-infinite context. |
| [`2311.08105`](https://arxiv.org/abs/2311.08105) | 2023-11-14 | **DiLoCo**<br>DiLoCo: Distributed Low-Communication Training of Language Models | Arthur Douillard et al. | Distributed Low-Communication pretraining across poorly connected islands using inner AdamW + outer Nesterov. |
| [`2401.10241`](https://arxiv.org/abs/2401.10241) | 2023-11-30 | **Zero Bubble Pipeline Parallelism**<br>Zero Bubble Pipeline Parallelism | Penghui Qi et al. | Splits backward into activation & weight grads to eliminate pipeline bubbles almost entirely. |
| [`2401.10774`](https://arxiv.org/abs/2401.10774) | 2024-01-19 | **Medusa**<br>Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads | Tianle Cai et al. | Multi-head parallel speculative decoding eliminating the separate draft model. |
| [`2401.15077`](https://arxiv.org/abs/2401.15077) | 2024-01-26 | **EAGLE**<br>EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty | Yuhui Li et al. | Feature-level autoregressive speculative drafting achieving 2-3x lossless inference speedup. |
| [`2407.08608`](https://arxiv.org/abs/2407.08608) | 2024-07-11 | **FlashAttention-3**<br>FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision | Jay Shah et al. | Hopper H100 asynchrony, warp-specialization, and FP8 attention kernels. |
| [`2410.06511`](https://arxiv.org/abs/2410.06511) | 2024-10-09 | **TorchTitan**<br>TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training | Wanchao Liang et al. | PyTorch-native production 3D-parallelism pretraining stack and scaling benchmarks. |
| [`2410.10989`](https://arxiv.org/abs/2410.10989) | 2024-10-14 | **Liger Kernel**<br>Liger Kernel: Efficient Triton Kernels for LLM Training | Pin-Lun Hsu et al. | Fused Triton kernels (RMSNorm, RoPE, SwiGLU, CrossEntropy) cutting VRAM ~60% and boosting throughput ~20%. |
| [`2410.20399`](https://arxiv.org/abs/2410.20399) | 2024-10-27 | **ThunderKittens**<br>ThunderKittens: Simple, Fast, and Adorable AI Kernels | Benjamin F. Spector et al. | Tile-level CUDA DSL for writing H100/B200 tensor-core kernels with minimal boilerplate. |
| [`2603.05451`](https://arxiv.org/abs/2603.05451) | 2026-03-05 | **FlashAttention-4**<br>FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Ted Zadouri et al. | 2026 Blackwell kernel pipelining co-design for asymmetric hardware scaling. |

## 07-rl-and-post-training: RL, Reasoning, Alignment & Test-Time Compute
- **Scope:** PPO, InstructGPT, DPO, SimPO, KTO, ORPO, GRPO/DeepSeekMath, DeepSeek-R1, DAPO, Dr. GRPO, and test-time compute scaling.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`1707.06347`](https://arxiv.org/abs/1707.06347) | 2017-07-20 | **PPO**<br>Proximal Policy Optimization Algorithms | John Schulman et al. | Proximal Policy Optimization — foundation of classic RLHF. |
| [`2203.02155`](https://arxiv.org/abs/2203.02155) | 2022-03-04 | **InstructGPT**<br>Training language models to follow instructions with human feedback | Long Ouyang et al. | The canonical SFT -> Reward Model -> PPO RLHF pipeline. |
| [`2203.14465`](https://arxiv.org/abs/2203.14465) | 2022-03-28 | **STaR (Self-Taught Reasoner)**<br>STaR: Bootstrapping Reasoning With Reasoning | Eric Zelikman et al. | Bootstrapping chain-of-thought reasoning via rationalization and iterative self-training. |
| [`2212.08073`](https://arxiv.org/abs/2212.08073) | 2022-12-15 | **Constitutional AI**<br>Constitutional AI: Harmlessness from AI Feedback | Yuntao Bai et al. | RLAIF pipeline using a written constitution to critique and revise outputs. |
| [`2305.18290`](https://arxiv.org/abs/2305.18290) | 2023-05-29 | **DPO**<br>Direct Preference Optimization: Your Language Model is Secretly a Reward Model | Rafael Rafailov et al. | Direct Preference Optimization — closed-form RLHF without a separate reward model. |
| [`2305.20050`](https://arxiv.org/abs/2305.20050) | 2023-05-31 | **Let's Verify Step by Step (PRM800K)**<br>Let's Verify Step by Step | Hunter Lightman et al. | Process reward models outperform outcome reward models on multi-step math verification. |
| [`2402.01306`](https://arxiv.org/abs/2402.01306) | 2024-02-02 | **KTO**<br>KTO: Model Alignment as Prospect Theoretic Optimization | Kawin Ethayarajh et al. | Kahneman-Tversky Optimization — preference alignment from unpaired thumbs-up/down binary feedback. |
| [`2402.03300`](https://arxiv.org/abs/2402.03300) | 2024-02-05 | **DeepSeekMath (GRPO)**<br>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | Zhihong Shao et al. | Introduces Group Relative Policy Optimization (GRPO), eliminating the value/critic network. |
| [`2402.14740`](https://arxiv.org/abs/2402.14740) | 2024-02-22 | **RLOO**<br>Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs | Arash Ahmadian et al. | Back to basics: Leave-One-Out REINFORCE outperforming PPO with far lower variance & complexity. |
| [`2403.07691`](https://arxiv.org/abs/2403.07691) | 2024-03-12 | **ORPO**<br>ORPO: Monolithic Preference Optimization without Reference Model | Jiwoo Hong, Noah Lee, James Thorne | Monolithic single-stage SFT + odds-ratio preference alignment without a reference model. |
| [`2405.14734`](https://arxiv.org/abs/2405.14734) | 2024-05-23 | **SimPO**<br>SimPO: Simple Preference Optimization with a Reference-Free Reward | Yu Meng, Mengzhou Xia, Danqi Chen | Reference-free preference optimization with length-normalized reward margin. |
| [`2408.03314`](https://arxiv.org/abs/2408.03314) | 2024-08-06 | **Scaling Test-Time Compute**<br>Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | Charlie Snell et al. | How spending inference compute on search/verification trades off against pretraining model size. |
| [`2501.03262`](https://arxiv.org/abs/2501.03262) | 2025-01-04 | **REINFORCE++**<br>REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization | Jian Hu et al. | Critic-free RL with global advantage normalization stabilizing both RLHF and reasoning runs. |
| [`2501.12948`](https://arxiv.org/abs/2501.12948) | 2025-01-22 | **DeepSeek-R1**<br>DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-AI et al. | Pure RLVR (GRPO) inducing emergent reasoning, self-verification, and long chain-of-thought. |
| [`2501.19393`](https://arxiv.org/abs/2501.19393) | 2025-01-31 | **s1: Simple Test-Time Scaling**<br>s1: Simple test-time scaling | Niklas Muennighoff et al. | 1,000 curated examples + 'Wait' budget forcing matching o1-preview test-time scaling. |
| [`2503.14476`](https://arxiv.org/abs/2503.14476) | 2025-03-18 | **DAPO**<br>DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Qiying Yu et al. | Open-source large-scale LLM RL system fixing GRPO clip-higher, dynamic sampling, and length bias. |
| [`2503.20783`](https://arxiv.org/abs/2503.20783) | 2025-03-26 | **Dr. GRPO (R1-Zero Analysis)**<br>Understanding R1-Zero-Like Training: A Critical Perspective | Zichen Liu et al. | Critical diagnosis of GRPO length/difficulty biases and minimal unbiased RLVR recipe. |
| [`2504.05118`](https://arxiv.org/abs/2504.05118) | 2025-04-07 | **VAPO**<br>VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks | Yu Yue et al. | Value-based augmented PPO fixing critic bias and sparsity for long-CoT reasoning. |
| [`2505.24864`](https://arxiv.org/abs/2505.24864) | 2025-05-30 | **ProRL (Prolonged RL)**<br>ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models | Mingjie Liu et al. | Demonstrates prolonged RL with KL/reference resets genuinely expands OOD reasoning boundaries. |
| [`2507.18071`](https://arxiv.org/abs/2507.18071) | 2025-07-24 | **GSPO (Qwen3 MoE RL)**<br>Group Sequence Policy Optimization | Chujie Zheng et al. | Group Sequence Policy Optimization shifting importance ratios to sequence level to stabilize MoE RL. |

## 08-frontier-recipes: End-to-End Frontier Pretraining Technical Reports
- **Scope:** Complete open/semi-open pretraining blueprints with real FLOPs, GPU-hours, data mixes, and stability lessons.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`2304.01373`](https://arxiv.org/abs/2304.01373) | 2023-04-03 | **Pythia**<br>Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling | Stella Biderman et al. | EleutherAI's 70M-12B open suite with 154 intermediate checkpoints for studying scaling & memorization. |
| [`2307.09288`](https://arxiv.org/abs/2307.09288) | 2023-07-18 | **Llama 2**<br>Llama 2: Open Foundation and Fine-Tuned Chat Models | Hugo Touvron et al. | Meta's 7B-70B 2T-token recipe introducing GQA and detailed iterative RLHF methodology. |
| [`2312.06550`](https://arxiv.org/abs/2312.06550) | 2023-12-11 | **LLM360**<br>LLM360: Towards Fully Transparent Open-Source LLMs | Zhengzhong Liu et al. | Full open-source release of Amber 7B & CrystalCoder 7B with every checkpoint, data shard, and metric. |
| [`2401.02385`](https://arxiv.org/abs/2401.02385) | 2024-01-04 | **TinyLlama**<br>TinyLlama: An Open-Source Small Language Model | Peiyuan Zhang et al. | 1.1B open model pretrained on 3T tokens using 16 A100s — classic small-cluster blueprint. |
| [`2404.06395`](https://arxiv.org/abs/2404.06395) | 2024-04-09 | **MiniCPM (WSD Schedule)**<br>MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies | Shengding Hu et al. | Small-model wind tunnel experiments + Warmup-Stable-Decay (WSD) LR schedule. |
| [`2407.21783`](https://arxiv.org/abs/2407.21783) | 2024-07-31 | **Llama 3 Herd of Models**<br>The Llama 3 Herd of Models | Aaron Grattafiori et al. | Meta's 8B/70B/405B recipe: 15T tokens, 3.8e25 FLOPs, 16K H100s, reliability & infra numbers. |
| [`2408.00118`](https://arxiv.org/abs/2408.00118) | 2024-07-31 | **Gemma 2**<br>Gemma 2: Improving Open Language Models at a Practical Size | Gemma Team et al. | Knowledge distillation from larger teacher during pretraining + logit soft-capping + local/global attn. |
| [`2412.15115`](https://arxiv.org/abs/2412.15115) | 2024-12-19 | **Qwen2.5**<br>Qwen2.5 Technical Report | Qwen et al. | 18T-token pretraining suite across 0.5B-72B setting strong open-weight baselines. |
| [`2412.19437`](https://arxiv.org/abs/2412.19437) | 2024-12-27 | **DeepSeek-V3**<br>DeepSeek-V3 Technical Report | DeepSeek-AI et al. | 671B/37B MoE on 14.8T tokens in 2.788M H800 GPU-hours (~$5.58M) with FP8, MLA, MTP, aux-loss-free routing. |
| [`2501.00656`](https://arxiv.org/abs/2501.00656) | 2024-12-31 | **OLMo 2**<br>2 OLMo 2 Furious | Team OLMo et al. | Fully open 7B/13B/32B pretraining recipe: Dolmino mid-training annealing, QK-Norm, and soup merging. |
| [`2502.02737`](https://arxiv.org/abs/2502.02737) | 2025-02-04 | **SmolLM2**<br>SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model | Loubna Ben Allal et al. | Data-centric 135M/360M/1.7B pretraining on 11T tokens — ideal blueprint for small-model runs. |
| [`2503.19786`](https://arxiv.org/abs/2503.19786) | 2025-03-25 | **Gemma 3**<br>Gemma 3 Technical Report | Gemma Team et al. | 1B-27B open models with local/global sliding-window attention (5:1) to slash KV-cache memory. |
| [`2505.09388`](https://arxiv.org/abs/2505.09388) | 2025-05-14 | **Qwen3**<br>Qwen3 Technical Report | An Yang et al. | 0.6B-235B dense & MoE family trained on 36T tokens with unified thinking/non-thinking modes. |
| [`2507.20534`](https://arxiv.org/abs/2507.20534) | 2025-07-28 | **Kimi K2**<br>Kimi K2: Open Agentic Intelligence | Kimi Team et al. | 1T/32B MoE trained on 15.5T tokens with MuonClip (QK-clip) and zero loss spikes. |
| [`2512.02556`](https://arxiv.org/abs/2512.02556) | 2025-12-02 | **DeepSeek-V3.2**<br>DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models | DeepSeek-AI et al. | Late-2025 sparse attention & RL scaling follow-up pushing long-context efficiency and agentic performance. |
| [`2512.13961`](https://arxiv.org/abs/2512.13961) | 2025-12-15 | **Olmo 3**<br>Olmo 3 | Team Olmo et al. | AI2's late-2025 fully open 7B/32B pretraining + mid-training + thinking RL lifecycle. |

## 09-personal-llm: Personal LLMs, Pluralistic Alignment & Efficient Adaptation
- **Scope:** PersonalLLM (2409.20296), PRISM, personalized preference alignment, federated/sample-efficient personalization, LoRA, and QLoRA.

| ID | Date | Paper | Authors | Why It Matters |
|---|---|---|---|---|
| [`2106.09685`](https://arxiv.org/abs/2106.09685) | 2021-06-17 | **LoRA**<br>LoRA: Low-Rank Adaptation of Large Language Models | Edward J. Hu et al. | Low-Rank Adaptation — per-user trainable adapters in megabytes instead of gigabytes. |
| [`2304.11406`](https://arxiv.org/abs/2304.11406) | 2023-04-22 | **LaMP (Personalization Benchmark)**<br>LaMP: When Large Language Models Meet Personalization | Alireza Salemi et al. | Seven personalized text classification & generation tasks evaluating user-profile retrieval. |
| [`2305.14314`](https://arxiv.org/abs/2305.14314) | 2023-05-23 | **QLoRA**<br>QLoRA: Efficient Finetuning of Quantized LLMs | Tim Dettmers et al. | 4-bit NormalFloat quantized base weights + LoRA for fine-tuning large models on a single GPU. |
| [`2310.05344`](https://arxiv.org/abs/2310.05344) | 2023-10-09 | **SteerLM**<br>SteerLM: Attribute Conditioned SFT as an (User-Steerable) Alternative to RLHF | Yi Dong et al. | Attribute-conditioned SFT allowing users to steer verbosity, complexity, and tone at inference time. |
| [`2310.08560`](https://arxiv.org/abs/2310.08560) | 2023-10-12 | **MemGPT**<br>MemGPT: Towards LLMs as Operating Systems | Charles Packer et al. | OS-inspired virtual context management giving personal LLMs persistent hierarchical memory. |
| [`2310.11564`](https://arxiv.org/abs/2310.11564) | 2023-10-17 | **Personalized Soups**<br>Personalized Soups: Personalized Large Language Model Alignment via Post-hoc Parameter Merging | Joel Jang et al. | Post-hoc parameter merging of multi-objective aligned models to match each user's taste. |
| [`2311.03285`](https://arxiv.org/abs/2311.03285) | 2023-11-06 | **S-LoRA**<br>S-LoRA: Serving Thousands of Concurrent LoRA Adapters | Ying Sheng et al. | Unified paging & custom kernels to serve thousands of per-user LoRA adapters on a single GPU. |
| [`2402.05133`](https://arxiv.org/abs/2402.05133) | 2024-02-06 | **Personalized-RLHF (P-RLHF)**<br>Personalized Language Modeling from Personalized Human Feedback | Xinyu Li et al. | Lightweight user preference model co-trained with an LLM for individualized human feedback. |
| [`2402.09353`](https://arxiv.org/abs/2402.09353) | 2024-02-14 | **DoRA**<br>DoRA: Weight-Decomposed Low-Rank Adaptation | Shih-Yang Liu et al. | Weight-Decomposed LoRA splitting magnitude and direction to close the gap with full fine-tuning. |
| [`2403.13787`](https://arxiv.org/abs/2403.13787) | 2024-03-20 | **RewardBench**<br>RewardBench: Evaluating Reward Models for Language Modeling | Nathan Lambert et al. | Standard open benchmark for evaluating the reward models behind RLHF and PersonalLLM ensembles. |
| [`2404.16019`](https://arxiv.org/abs/2404.16019) | 2024-04-24 | **PRISM Alignment Dataset**<br>The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models | Hannah Rose Kirk et al. | Participatory, individualized human feedback from 1,500 people across 75 countries. |
| [`2406.08673`](https://arxiv.org/abs/2406.08673) | 2024-06-12 | **HelpSteer2**<br>HelpSteer2: Open-source dataset for training top-performing reward models | Zhilin Wang et al. | Open multi-attribute preference dataset (helpfulness, correctness, coherence, complexity, verbosity). |
| [`2406.20094`](https://arxiv.org/abs/2406.20094) | 2024-06-28 | **PersonaHub (1B Personas)**<br>Scaling Synthetic Data Creation with 1,000,000,000 Personas | Tao Ge et al. | Synthesizing 1 billion diverse personas from web text for synthetic data & personalization. |
| [`2407.17387`](https://arxiv.org/abs/2407.17387) | 2024-07-24 | **Persona (Pluralistic Testbed)**<br>PERSONA: A Reproducible Testbed for Pluralistic Alignment | Louis Castricato et al. | Reproducible benchmark for pluralistic alignment across diverse simulated personas. |
| [`2409.20296`](https://arxiv.org/abs/2409.20296) | 2024-09-30 | **PersonalLLM**<br>PersonalLLM: Tailoring LLMs to Individual Preferences | Thomas P. Zollo et al. | Zollo et al. (ICLR 2025): Tailoring LLMs to idiosyncratic individual preferences via preference ensembles & ICL. |
| [`2503.09925`](https://arxiv.org/abs/2503.09925) | 2025-03-13 | **PluralLLM (Federated)**<br>PluralLLM: Pluralistic Alignment in LLMs via Federated Learning | Mahmoud Srewa, Tianyu Zhao, Salma Elmalaki | Federated pluralistic alignment learning preference models across users without sharing private logs. |
| [`2504.07070`](https://arxiv.org/abs/2504.07070) | 2025-04-09 | **Survey: Personalized & Pluralistic Alignment**<br>A Survey on Personalized and Pluralistic Preference Alignment in Large Language Models | Zhouhang Xie et al. | Comprehensive 2025 taxonomy of individual preference modeling, routing, prompting, and fine-tuning. |
| [`2603.10009`](https://arxiv.org/abs/2603.10009) | 2026-02-17 | **Personalized GRPO**<br>Personalized Group Relative Policy Optimization for Heterogenous Preference Alignment | Jialu Wang et al. | Adapting group-relative RL optimization to individual user preference profiles. |
| [`2610.00061`](https://arxiv.org/abs/2610.00061) | 2026-09-04 | **GAP-DPO**<br>Gradient-Aligned Pair Selection for Personalized Preference Optimization | Ruoming Jin et al. | Gradient-Aligned Pair Selection for data-efficient Personalized Preference Optimization. |
| [`2611.22210`](https://arxiv.org/abs/2611.22210) | 2026-11-17 | **Sample-Efficient Personalized Alignment**<br>Sample-efficient Personalization of Large Language Model Alignment with Multidimensional User Preference Data | Zhen-Yu Zhang et al. | Multidimensional user preference alignment under sparse per-user interaction budgets. |
