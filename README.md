# open-pretrain

[Open Pretraining](https://openpretrain.ai) · [Research catalog (240 metadata-checked papers)](CATALOG.md) · [Training presets](configs/)

![Open Pretraining interactive guides](assets/open-pretrain-github.png)

Estimate what it takes to train a language model, trace the assumptions to research, and test them in a small PyTorch run.

**Every important number should be traceable to a paper, derivable from an equation, or reproducible through an experiment.** Across the guides and notes, quantitative claims fall into four evidence labels: **`reported`** (published in a cited paper), **`derived`** (calculated directly from a formula or architecture spec), **`modeled`** (estimated under explicit hardware, MFU, or pricing assumptions), and **`measured`** (recorded from an actual run in this repository).

## Quickstart: Train a Hatchling in Minutes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-pretraining/open-pretrain/blob/main/notebooks/train_dragon_colab.ipynb) · [Try Micro-Hatchling live in your browser (zero install) →](https://openpretrain.ai/playground/)

[scripts/dragon_train.py](scripts/dragon_train.py) is a single-file, zero-external-tokenizer PyTorch trainer implementing the architecture and memory budget from [*How to Pretrain Your Dragon (an LLM)*](https://openpretrain.ai/guides/how-to-pretrain-your-dragon/): byte-level BPE (`uint16`), RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, activation checkpointing, chunked cross-entropy, Hybrid Muon + AdamW, WSD schedule, and tokenizer-invariant bits-per-byte (`val_bpb`) evaluation.

Run the tiny **Hatchling** preset (`4.76M` parameters, `L=6, d=256, d_ff=704, V=2,048`) on the bundled CC0 arXiv abstract corpus (CPU, Apple Silicon MPS, or CUDA):

```bash
# Quick hatchling run (~4.76M params, 819K training tokens) on the bundled CC0 abstracts
uv run --extra train python scripts/dragon_train.py \
  --preset hatchling --corpus corpus/abstracts.txt \
  --steps 200 --optimizer muon --out-dir /tmp/dragon-hatchling

# Or with system Python if PyTorch + NumPy are already installed:
python3 scripts/dragon_train.py \
  --preset hatchling --corpus corpus/abstracts.txt \
  --steps 200 --optimizer muon --out-dir /tmp/dragon-hatchling
```

Expected output shape:

```text
==========================================================================
DRAGON PRETRAIN | preset=hatchling | opt=MUON | device=mps | precision=FP32
Params: 4,755,072 (4.76M) | Muon 2D: 4,227,072 | AdamW: 528,000
Arch:   L=6 d=256 d_ff=704 GQA=8/2 V=2048 S=256 ckpt=False chunkCE=0
...
Shards: train=... tok (~3.5 B/tok) | val=... tok | BPE=2048/2048
step    0/200 | val_ce ~7.6 | val_bpb ~3.1
...
step  200/200 | train_ce ... | val_ce ... | val_bpb ... | lr_x 0.000 | ... tok/s
Done | ckpt: dragon_hatchling_muon.pt | Sample ('We introduce '): ...
```

**What you just did:** You trained a byte-level BPE tokenizer from scratch on the train split, packed headerless `uint16` shards, ran 200 steps of a modern decoder-only Transformer with Hybrid Muon (5-step quintic Newton-Schulz on 2D weights) + AdamW (embeddings and norms) under a Warmup-Stable-Decay schedule, evaluated tokenizer-invariant `val_bpb`, saved a checkpoint, and sampled a continuation.

Compare your telemetry against the committed reference and failure-mode manifests in `runs/`:
- `runs/hatchling_baseline.json` — healthy Hatchling reference run
- `runs/hatchling_lr_explosion.json` — learning-rate explosion failure mode
- `runs/hatchling_memorization.json` — small-corpus memorization / overfitting failure mode
- `runs/dragon_8gb_dryrun.json` — analytical 8 GB VRAM dry-run budget for the 85.7M `dragon-8gb` preset

```bash
# Full 85.7M-parameter 8 GB VRAM dry-run budget check (or drop --dry-run with --steps 2 on CUDA/MPS)
uv run --extra train python scripts/dragon_train.py \
  --preset dragon-8gb --corpus corpus/abstracts.txt --dry-run
```

## Two Editions: Canonical Interactive Guides vs. Offline Standalone Edition

This project ships in two complementary formats backed by the same **240 metadata-checked papers** in [CATALOG.md](CATALOG.md):

1. **Canonical interactive web guides (7 guides)** at [openpretrain.ai/guides/](https://openpretrain.ai/guides/) — full interactive SVG labs, architecture blueprints, quizzes, [disclosures](https://openpretrain.ai/guides/#verification), [site map](https://openpretrain.ai/sitemap/), and [public revisions](https://openpretrain.ai/guides/#corrections), including the standalone [Personalization](https://openpretrain.ai/guides/personalization/) guide.
2. **Offline standalone edition (`website/` and `guides/`)** — zero-build HTML calculators and Markdown notes you can open directly from disk (`website/index.html`, `website/*-by-the-numbers.md`), plus the companion PersonalLLM research note in [guides/personal-llm-and-pretraining-guide.md](guides/personal-llm-and-pretraining-guide.md).

| Canonical Guide (openpretrain.ai) | What you can explore | Offline / Repo Companion |
|---|---|---|
| [How Pretraining Actually Works](https://openpretrain.ai/guides/pretraining/) | Floor-0 autocomplete toy, `6ND` seesaw, LaTeX Chinchilla decoder & Meet-the-Models workbench | [Offline HTML](website/index.html) · [Notes](website/pretraining-by-the-numbers.md) |
| [How Optimizers Actually Work](https://openpretrain.ai/guides/optimizers/) | Foggy 2D canyon race, 5-step Newton-Schulz toy, LaTeX AdamW/Muon decoder & VRAM workbench | [Offline HTML](website/optimizers.html) · [Notes](website/optimizers-by-the-numbers.md) |
| [How Tokenizers Actually Work](https://openpretrain.ai/guides/tokenizers/) | Live text tokenizer sandbox, 65,537 uint16 cliff, LaTeX BPB decoder & Meet-the-Tokenizers workbench | [Offline HTML](website/tokenizers.html) · [Notes](website/tokenizers-by-the-numbers.md) |
| [How Attention Actually Works](https://openpretrain.ai/guides/attention-and-kernels/) | Context arcs, Q/K/V sticky notes with `÷ √dₖ` collapse toggle, LaTeX QKV decoder & KV-cache workbench | [Offline HTML](website/attention-and-kernels.html) · [Notes](website/attention-and-kernels-by-the-numbers.md) |
| [How Post-Training & Reasoning Work](https://openpretrain.ai/guides/post-training-and-personal-llms/) | Base vs. SFT vs. RLVR prompt shift, GRPO & `pass@k` toy, LaTeX GRPO/LoRA decoder & thinking workbench | [Offline HTML](website/post-training-and-personal-llms.html) · [Notes](website/post-training-and-personal-llms-by-the-numbers.md) |
| [How to Teach a Model Your Taste](https://openpretrain.ai/guides/personalization/) | Live Taste Studio, 20-coin-flip Wilson CI simulator, LaTeX reward vector & cost-crossover workbench | [Companion Note](guides/personal-llm-and-pretraining-guide.md) · [Toolkit](src/personalize.py) |
| [How to Pretrain Your Dragon (an LLM)](https://openpretrain.ai/guides/how-to-pretrain-your-dragon/) | Hands-on 8 GB VRAM pretraining capstone with 5 SVG labs, failure scrubber & Ollama/OpenCode export | [Trainer](scripts/dragon_train.py) |

The budget calculator estimates training FLOPs as `6 × active parameters × tokens`. Its multipliers are hypothetical and start at 1×. Combining them assumes independent gains. Only a controlled experiment can establish the resulting validation loss.

## Open research

Every scaling law, optimizer, attention kernel, and training recipe in this library traces back to researchers who published their methods, math, and empirical results in public—with many also releasing code, weights, datasets, or ablations. Research credit belongs to the original authors linked throughout this catalog of **240 metadata-checked papers**. Maintained by [Ardent](https://tryardent.com).

Read [about Open Pretraining](https://openpretrain.ai/about/) and the [changelog](CHANGELOG.md).

Our fallback for a blocked pretraining question is the [library](CATALOG.md). It has excellent backward compatibility.

We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.

## Run a smoke test

From the repository root, use Python 3.10+ and uv. The runner selects CUDA, Apple Silicon MPS or CPU. Synthetic data exercises the training loop without downloading a corpus.

```bash
uv run --extra train python -m src.train --synthetic --tiny-debug --steps 10
uv run --extra train python -m unittest discover -s tests -v
```

## Train on your own data

The [model](src/model.py) uses RMSNorm, RoPE, grouped-query attention, QK normalization, SwiGLU and optional multi-token prediction. The single-device [trainer](src/train.py) supports hybrid Muon + AdamW or pure AdamW, with WSD or cosine scheduling.

| Preset | Parameters | Training tokens | Vocabulary | Default shard type |
|---|---:|---:|---:|---|
| [Nano](configs/nano_124m.json) | 123,883,776 | 2,516,582,400 | 50,304 | uint16 |
| [Small](configs/small_500m.json) | 500,272,800 | 25,165,824,000 | 50,304 | uint16 |
| [Medium](configs/medium_1b.json) | 1,099,243,936 | 20,027,801,600 | 128,256 | uint32 |

Parameter counts include tied weights once. Training tokens equal batch size × gradient accumulation × sequence length × steps. The loader samples windows with replacement, so the number of unique tokens can be lower. The trainer estimates matrix FLOPs including attention and auxiliary projections. Its static memory estimate counts each optimizer's buffers separately.

Prepare two headerless binary files of consecutive token IDs using the same tokenizer. Split documents before tokenization to keep validation independent. Each file needs at least `seq_len + 1` IDs. The example assumes you already have the two shards shown below.

```bash
uv run --extra train python -m src.train \
  --config configs/nano_124m.json \
  --data data/fineweb_edu_train.bin --val-data data/fineweb_edu_val.bin \
  --optimizer muon --schedule wsd --seed 42 \
  --eval-every 500 --eval-batches 10 \
  --save-dir checkpoints/nano-muon --save-every 500
```

- Use `--data-dtype uint32` if you stored a small vocabulary in 32-bit shards. Both files must have the selected width. Auto mode uses the configured vocabulary size. Raw files contain no type metadata.
- Validation samples the same held-out windows at each evaluation and at the final step. Compare `val_ce` across runs with the same tokenizer. Training loss can include z-loss and auxiliary predictions.
- To compare optimizers, repeat the command with `--optimizer adamw --save-dir checkpoints/nano-adamw`. Keep the seed, data, schedule and token budget fixed.
- Add `--compile` to enable compilation on CUDA. Set `--gpu-hour-usd` to your rental rate for the throughput-based cost estimate.

### Recover an interrupted run

Repeat the training command with `--resume checkpoints/nano-muon/checkpoint.pt`. Keep the same training options and data file. For multi-stage WSD annealing, pass `--stop-at <step>` on Stage 1 (keeping `--steps` at the full schedule horizon) and add `--allow-data-change` when resuming Stage 2 on a cooldown shard. The checkpoint stores the model, optimizer buffers, completed step, schedule settings and sampling state. The runner treats `--steps` as the total target. Changing it recalculates the remaining learning rates.

With real data, the trainer saves every 500 steps by default and at completion. Each save atomically replaces `checkpoint.pt`. Use a separate directory per experiment. Without `--save-dir`, real runs create a fresh directory under `checkpoints/`. Synthetic runs save only when requested.

The preset shapes changed after commit `7c3354c`. For older weights, use the `model_cfg` stored in their checkpoint. Those files lack the optimizer and sampling state required for resume.

## Search the research archive

The [catalog](CATALOG.md) links each paper to its authors and original arXiv record. Download the [plain text corpus](corpus/abstracts.txt) or [JSON Lines corpus](corpus/abstracts.jsonl) for local search. The [arXiv API terms](https://info.arxiv.org/help/api/tou.html) make descriptive metadata, including abstracts, available under CC0. Paper rights remain with their respective holders. This repository links to arXiv and excludes both PDFs and full-text extractions. Before sharing a paper, check the license on its abstract page. The optional download script is for local research. Install `pdftotext` for text extraction.

```bash
# Check metadata, reusing cached entries and querying arXiv for missing titles
python3 scripts/fetch_papers.py --verify-only
python3 scripts/fetch_papers.py
python3 scripts/search_corpus.py "MuonClip"
python3 scripts/search_corpus.py "Smooth-SwiGLU|NVFP4" --regex
```

## Personalization

See the [personal LLM guide](guides/personal-llm-and-pretraining-guide.md) and [PersonalLLM toolkit](src/personalize.py) for prompt retrieval, reward fitting, and DPO/KTO export.

```bash
uv run python -m src.personalize --demo
```

## Contribute

We welcome contributions to the guides, research catalog, and abstract corpus. See the [contribution guide](CONTRIBUTING.md) for metadata, attribution, and a very short poetry assignment.

## License

[NoClaude Reciprocal Open Pretraining License (NROPL v1.0)](LICENSE). Section 2 sets out the reciprocal parity condition.

## Refresh the bibliography

Edit [catalog/papers.csv](catalog/papers.csv) to curate papers. Keep IDs as text, including trailing zeros. Use the keys in [topics.json](catalog/topics.json). Run `python3 scripts/fetch_papers.py --metadata-only` to fetch missing records and regenerate [manifest.json](manifest.json), the catalog, source lists, and both abstract files. Use `--offline` for a network-free rebuild or `--metadata-only --refresh-id 2203.15556` to refresh a single record. The manifest no longer contains machine-specific download stats. Search discovers extracted text by ID under `papers/`.
 The project license applies to our original work. The arXiv metadata in the corpus remains [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
