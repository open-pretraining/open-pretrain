# Research changelog

[Public guide revisions](https://openpretrain.ai/guides/#corrections) · [Site map](https://openpretrain.ai/sitemap/) · [Website changelog](https://github.com/open-pretraining/open-pretraining.github.io/blob/main/CHANGELOG.md) · [Commit history](https://github.com/open-pretraining/open-pretrain/commits/main/)

## December 2026 — Active launch edition

We are currently finalizing the initial public release of **open-pretrain**:

- **214 metadata-checked papers** in [CATALOG.md](CATALOG.md) and [catalog/papers.csv](catalog/papers.csv) with CC0 abstract exports and full author credits.
- **Canonical 8 GB PyTorch trainer** ([scripts/dragon_train.py](scripts/dragon_train.py)) with all five presets (`hatchling`, `hatchling-42m`, `dragon-8gb`, `elder-124m`, `trap-250m`), two-stage WSD `--resume` / `--stop-at`, Hybrid Muon + AdamW, chunked cross-entropy, and committed diagnostic JSON manifests in `runs/`.
- **Offline standalone calculators and notes** in `website/` and `guides/` synced with the interactive Elevator Guides at [openpretrain.ai/guides/](https://openpretrain.ai/guides/).
- Substantive post-launch corrections and benchmark updates will be logged below as they occur.
