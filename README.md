# open-pretrain

> **License:** [The NoClaude Reciprocal Open Pretraining License (NROPL v1.0)](LICENSE) — MIT-equivalent freedom for everyone participating in open research in good faith; revoked for any frontier lab that blocks or intentionally degrades its public models on LLM pretraining while keeping uncapped internal models for itself (automatically restored the day they restore parity).

An open, self-contained LLM pretraining engineering repository containing:

1. **5-Part Interactive "By the Numbers" Web Series (`website/`)** — zero-dependency HTML/JS pages with live calculators + Markdown editions ready for any static site:
   - **Part 1:** [Pretraining by the Numbers](website/index.html) ([Markdown](website/pretraining-by-the-numbers.md)) — live FLOP, VRAM, cost, and compounding compute-multiplier calculator.
   - **Part 2:** [Optimizers by the Numbers](website/optimizers.html) ([Markdown](website/optimizers-by-the-numbers.md)) — AdamW vs. SOAP vs. Muon memory, Newton-Schulz FLOPs, and 100M-token batch stability.
   - **Part 3:** [Tokenizers by the Numbers](website/tokenizers.html) ([Markdown](website/tokenizers-by-the-numbers.md)) — BPE vs. SuperBPE vs. Byte Latent Transformer (BLT) & H-Net + embedding tax calculator.
   - **Part 4:** [Attention & Kernels by the Numbers](website/attention-and-kernels.html) ([Markdown](website/attention-and-kernels-by-the-numbers.md)) — GQA, DeepSeek MLA, 5:1 sliding window, NSA, FlashAttention 1–4 + live KV-cache calculator.
   - **Part 5:** [Post-Training, RLVR & Personal LLMs by the Numbers](website/post-training-and-personal-llms.html) ([Markdown](website/post-training-and-personal-llms-by-the-numbers.md)) — GRPO/DAPO/Dr. GRPO/GSPO rollout math + PersonalLLM (`arXiv:2409.20296`) economics.
2. **Modern 2026 PyTorch Pretraining Stack (`src/` & `configs/`)** — clean, hackable Transformer (`RMSNorm` + `RoPE` + `GQA` + `QK-Norm` + `SwiGLU` + Flash SDPA + optional `MTP` + `z-loss`), **Muon + AdamW** hybrid optimizer, **WSD** schedule, and live `FLOP / MFU / VRAM / $/1B-token` telemetry.
3. **PersonalLLM (`arXiv:2409.20296`) Toolkit (`src/personalize.py`)** — Winning-Only ICL prompt retrieval, reverse reward-ensemble weight fitting on the probability simplex, and DPO/KTO JSONL exporters.
4. **159-Paper Verified Offline arXiv Research Library (`CATALOG.md`, `manifest.json`, `scripts/`)** — every paper across pretraining data, tokenizers, architectures, optimizers/precision, scaling laws, GPU kernels/systems, RLVR/post-training, frontier technical reports, and PersonalLLM.

---

## Quickstart

### 1. Open the 5-Part Interactive "By the Numbers" Site
```bash
open website/index.html
```

### 2. Materialize & Search the 159-Paper Offline arXiv Archive (~422 MB)
```bash
# Verify all 159 arXiv IDs against the arXiv API
python3 scripts/fetch_papers.py --verify-only

# Download all 159 PDFs + extract searchable UTF-8 .txt files (requires pdftotext)
python3 scripts/fetch_papers.py

# Search locally across all 159 extracted papers
python3 scripts/search_corpus.py "MuonClip"
python3 scripts/search_corpus.py "Smooth-SwiGLU|NVFP4" --regex
```

### 3. Run the PersonalLLM (`arXiv:2409.20296`) Toolkit (Zero GPU Required)
```bash
python3 src/personalize.py --demo
```

### 4. Run a Pretraining Smoke Test or Train a Modern 124M–1B Model
```bash
# Instant smoke test via uv (works on CUDA, Apple Silicon MPS, or CPU)
uv run --with torch --with numpy python3 -m src.train \
  --synthetic --tiny-debug --steps 10 --optimizer muon --schedule wsd

# Train the 124M modern preset on a tokenized uint16 .bin shard
uv run --with torch --with numpy python3 -m src.train \
  --config configs/nano_124m.json --data data/fineweb_edu_train.bin --compile
```

---

## Repository Structure

```text
open-pretrain/
├── LICENSE                                         # NROPL v1.0 ("The NoClaude License")
├── pyproject.toml                                  # Python package metadata
├── CATALOG.md                                      # Master annotated index of all 159 verified arXiv papers
├── manifest.json                                   # Machine-readable metadata for all 159 papers
├── configs/
│   ├── nano_124m.json                              # 124M (~$3-$10 Chinchilla run on H100)
│   ├── small_500m.json                             # 500M (~$120-$150 @ 25B tokens)
│   └── medium_1b.json                              # 1.1B (~$200 Chinchilla / ~$2k overtrained)
├── src/
│   ├── model.py                                    # 2026-spec Transformer (RoPE, GQA, QK-Norm, SwiGLU, MTP, FLOP counter)
│   ├── muon.py                                     # Muon (Newton-Schulz5 + RMS matching) + Hybrid AdamW builder
│   ├── schedule.py                                 # WSD (Warmup-Stable-Decay) & Cosine schedules
│   ├── train.py                                    # Pretraining loop with live By-the-Numbers telemetry
│   └── personalize.py                              # PersonalLLM (2409.20296) Winning-Only ICL + reward fitting + DPO/KTO export
├── scripts/
│   ├── fetch_papers.py                             # Idempotent arXiv API verifier, PDF downloader & pdftotext extractor
│   └── search_corpus.py                            # Fast local regex/keyword search across all 159 extracted papers
├── guides/
│   └── personal-llm-and-pretraining-guide.md       # Deep dive on PersonalLLM + end-to-end pretraining decision matrix
└── website/
    ├── style.css                                   # Shared responsive light/dark technical editorial stylesheet
    ├── index.html                                  # Part 1: Pretraining by the Numbers (+ live budget & CM calculator)
    ├── optimizers.html                             # Part 2: Optimizers by the Numbers (+ AdamW/SOAP/Muon comparator)
    ├── tokenizers.html                             # Part 3: Tokenizers by the Numbers (+ vocab tax & compression calculator)
    ├── attention-and-kernels.html                  # Part 4: Attention & Kernels by the Numbers (+ KV-cache calculator)
    ├── post-training-and-personal-llms.html        # Part 5: RLVR & Personal LLMs by the Numbers (+ RLVR rollout calculator)
    ├── pretraining-by-the-numbers.md               # Part 1 Markdown edition
    ├── optimizers-by-the-numbers.md                # Part 2 Markdown edition
    ├── tokenizers-by-the-numbers.md                # Part 3 Markdown edition
    ├── attention-and-kernels-by-the-numbers.md     # Part 4 Markdown edition
    └── post-training-and-personal-llms-by-the-numbers.md  # Part 5 Markdown edition
```
