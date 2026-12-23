# Research changelog

[Public guide revisions](https://openpretrain.ai/guides/#corrections) · [Site map](https://openpretrain.ai/sitemap/) · [Website changelog](https://github.com/open-pretraining/open-pretraining.github.io/blob/main/CHANGELOG.md) · [Commit history](https://github.com/open-pretraining/open-pretrain/commits/main/)

## 2026-12-23

- Updated public website links across `README.md`, `CATALOG.md`, and generated companion bibliographies to point to the consolidated interactive [**Guides**](https://openpretrain.ai/guides/) and [**Site map**](https://openpretrain.ai/sitemap/).

## 2026-12-22

- Verification corrections: added `--stop-at` and `--allow-data-change` to [src/train.py](src/train.py) (with unit tests) so Stage-2 WSD cooldown shards can switch `--data` cleanly on `--resume`; aligned `estimate_vram_gb()` in [scripts/dragon_train.py](scripts/dragon_train.py) to the active FP32 loop (plus optional CUDA `--bf16` and BF16 reference printout) and sampled MPS memory inside forward/backward steps; qualified SOAP's shape-dependent Kronecker preconditioner memory in the companion optimizer guides; and narrowed the README catalog claim so it does not imply every cited paper released public weights, code, and ablations.
- Expanded [catalog/papers.csv](catalog/papers.csv) from 159 to 214 live-verified primary arXiv papers across all 9 topics, adding current 2024–2026 frontier recipes, optimizers, attention kernels, test-time scaling, and compute-multiplier landmarks (including Epoch AI `2403.05812`, Olmo 2/3, Gemma 3, Qwen3, DeepSeek-R1/V3.2, Muon/MuonClip/Scion, FlashAttention-3, NSA, Engram, and mHC).
- Added [scripts/dragon_train.py](scripts/dragon_train.py): a standalone, tested PyTorch trainer for the 8 GB VRAM capstone guide (*How to Pretrain Your Dragon*) with a built-in byte-level BPE tokenizer, RMSNorm/RoPE/GQA/QK-Norm/SwiGLU architecture, activation checkpointing, chunked cross-entropy, Hybrid Muon + AdamW, WSD schedule, and bits-per-byte (`val_bpb`) evaluation.
- Removed personal and brand credits from generated bibliographies, `CATALOG.md`, and `README.md` so attribution stays strictly on the primary researchers.
- Moved the initial 159 selections into [papers.csv](catalog/papers.csv). The metadata command regenerates the catalog, credited bibliographies and abstract exports together. Local archive statistics no longer change the published manifest. Full-text search finds files by arXiv ID.
- Added author bylines, thanks to researchers, assembly credit, and links to the interactive series, verification scope, and corrections.
- Corrected binary KV-cache units, the 5:1 window example, and the comparison baseline for MLA. Replaced the fixed rollout time claim with explicit utilization assumptions.
- [Added offline checks](https://github.com/open-pretraining/open-pretrain/commit/2e6201a) for the corpus and citations. [Opened contributions](https://github.com/open-pretraining/open-pretrain/commit/8bfe8bf) to guides and research metadata.
- [Published the abstract corpus and cited guides](https://github.com/open-pretraining/open-pretrain/commit/fdec5db). Reset speculative compute multipliers to 1×, corrected presets, and added training resume support.

## Earlier edition

The [initial release](https://github.com/open-pretraining/open-pretrain/commit/7c3354c) included five calculator guides, the local paper archive tools and a training stack.
