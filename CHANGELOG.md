# Research changelog

[Public guide revisions](https://openpretrain.ai/by-the-numbers/#corrections) · [Website changelog](https://github.com/open-pretraining/open-pretraining.github.io/blob/main/CHANGELOG.md) · [Commit history](https://github.com/open-pretraining/open-pretrain/commits/main/)

## 2026-12-22

- Moved the 159 selections into [papers.csv](catalog/papers.csv). The metadata command regenerates the catalog, credited bibliographies and abstract exports together. Local archive statistics no longer change the published manifest. Full-text search finds files by arXiv ID.
- Added author bylines, thanks to researchers, assembly credit, and links to the interactive series, verification scope, and corrections.
- Corrected binary KV-cache units, the 5:1 window example, and the comparison baseline for MLA. Replaced the fixed rollout time claim with explicit utilization assumptions.
- [Added offline checks](https://github.com/open-pretraining/open-pretrain/commit/2e6201a) for the corpus and citations. [Opened contributions](https://github.com/open-pretraining/open-pretrain/commit/8bfe8bf) to guides and research metadata.
- [Published the abstract corpus and cited guides](https://github.com/open-pretraining/open-pretrain/commit/fdec5db). Reset speculative compute multipliers to 1×, corrected presets, and added training resume support.

## Earlier edition

The [initial release](https://github.com/open-pretraining/open-pretrain/commit/7c3354c) included five calculator guides, the local paper archive tools and a training stack.
