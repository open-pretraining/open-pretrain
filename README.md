# open-pretrain

[Open Pretraining](https://openpretrain.ai) · [Research catalog](CATALOG.md) · [Training presets](configs/)

Estimate what it takes to train a language model, trace the assumptions to research, and test them in a small PyTorch run.

**Every important number should be traceable to a paper, derivable from an equation, or reproducible through an experiment.**

## Open research

Every scaling law, optimizer, attention kernel, and training recipe in this library traces back to researchers who published their methods, math, and empirical results in public—with many also releasing code, weights, datasets, or ablations. Research credit belongs to the original authors linked throughout this catalog. Maintained by [Ardent](https://tryardent.com).

Read [the manifesto for open weights and public research](https://openpretrain.ai/manifesto/) and the [changelog](CHANGELOG.md).

Our fallback for a blocked pretraining question is the [library](CATALOG.md). It has excellent backward compatibility.

## Interactive Guides

Explore [all six interactive guides](https://openpretrain.ai/guides/), [site map](https://openpretrain.ai/sitemap/), [disclosures](https://openpretrain.ai/guides/#verification), and [public revisions](https://openpretrain.ai/guides/#corrections). Open [the calculator](website/index.html) in a browser to run the standalone offline calculator edition without a build step.

| Guide | What you can explore | Companion |
|---|---|---|
| [Pretraining](https://openpretrain.ai/guides/pretraining/) | Scaling contours, compute multipliers, FLOPs, precision, runtime, and cost | [Offline](website/index.html) · [Notes](website/pretraining-by-the-numbers.md) |
| [Optimizers](https://openpretrain.ai/guides/optimizers/) | Loss-valley geometry, AdamW, SOAP, Muon, Newton-Schulz, WSD, and QK-Clip | [Offline](website/optimizers.html) · [Notes](website/optimizers-by-the-numbers.md) |
| [Tokenizers](https://openpretrain.ai/guides/tokenizers/) | BPE compression, uint16 odometer cliff, entropy patching, and multilingual fertility | [Offline](website/tokenizers.html) · [Notes](website/tokenizers-by-the-numbers.md) |
| [Attention and kernels](https://openpretrain.ai/guides/attention-and-kernels/) | FlashAttention SRAM tiling, RoPE rotations, KV-cache math, and roofline utilization | [Offline](website/attention-and-kernels.html) · [Notes](website/attention-and-kernels-by-the-numbers.md) |
| [Post-training and personal LLMs](https://openpretrain.ai/guides/post-training-and-personal-llms/) | GRPO z-score advantages, pass@k odds, LoRA, test-time compute, and personalization | [Offline](website/post-training-and-personal-llms.html) · [Notes](website/post-training-and-personal-llms-by-the-numbers.md) |
| [How to Pretrain Your Dragon (LLM)](https://openpretrain.ai/guides/how-to-pretrain-your-dragon/) | End-to-end 8 GB VRAM pretraining capstone using this catalog's papers | [Trainer](scripts/dragon_train.py) |

## Pretrain Dragon in 8 GB of VRAM

[scripts/dragon_train.py](scripts/dragon_train.py) is a single-file, zero-external-tokenizer PyTorch trainer implementing the architecture and memory budget from [*How to Pretrain Your Dragon (LLM)*](https://openpretrain.ai/guides/how-to-pretrain-your-dragon/): byte-level BPE (`uint16`), RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, activation checkpointing, chunked cross-entropy, Hybrid Muon + AdamW, WSD schedule, and tokenizer-invariant bits-per-byte (`val_bpb`) evaluation.

```bash
# Quick hatchling smoke test (~4.8M params) on the bundled CC0 abstract corpus
python3 scripts/dragon_train.py --preset hatchling --corpus corpus/abstracts.txt --steps 200 --optimizer muon --out-dir /tmp/dragon-hatchling

# Full 85.7M-parameter 8 GB VRAM configuration (requires CUDA or Apple Silicon MPS; use --steps 2 for a quick memory check)
python3 scripts/dragon_train.py --preset dragon-8gb --corpus corpus/abstracts.txt --steps 2 --optimizer muon --out-dir /tmp/dragon-8gb
```

The budget calculator estimates training FLOPs as `6 × active parameters × tokens`. Its multipliers are hypothetical and start at 1×. Combining them assumes independent gains. Only a controlled experiment can establish the resulting validation loss.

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
