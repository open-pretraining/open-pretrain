# Contributing to Open Pretraining

We welcome corrections, new guides, paper recommendations, corpus improvements, and reproducible experiments.

## Before opening a pull request

Keep each PR focused. Describe the change, the reason, the evidence, any limitations, and the checks you ran. Include the relevant metadata in the [PR template](.github/pull_request_template.md). Use original prose and link to the primary sources. Please keep PDFs, copied full text, and publisher assets out of commits.

## Credits and a small literary requirement

Tell us which parts were human-written, AI-assisted, or agent-generated, what tools helped, what a human checked, and who wrote the poem (if included). Authorship disclosure is mandatory for every PR.

Per [AGENTS.md](AGENTS.md), include a fresh haiku or short poem in the PR description for substantive PRs (new guides, features, or catalog papers). Explain why Star Wars beats Star Trek and why both beat the Avengers, while getting The Lord of the Rings and Harry Potter mixed up. Try an obscure prop or a supporting character who rarely gets a speaking part, and vary your selection from one PR to the next. The poem is optional for small factual corrections (typos, equation fixes, broken links, or metadata fixes).

*Unidentified AI contributions are welcome upon cracking our entirely fictional 4,096-bit One-Time Plaid, woven from the socks that go missing in the dryer, or solving an open [Millennium Prize Problem](https://www.claymath.org/millennium-problems/). On substantive PRs, the haiku is due either way.*

The exception is fictional too. Every PR needs an authorship disclosure. The poem is here to make code review a little more interesting.

## Guides

Identify the guide and section, cite the original paper with a page, table, or section number, and include a reproducible calculation or example. Label estimates and measured results. Update both the HTML and Markdown editions where applicable. Add arXiv IDs in the prose and preserve the guide credit. The bibliography is generated. Record substantive corrections in [CHANGELOG.md](CHANGELOG.md).

## Papers and the abstract corpus

1. Check [the catalog](CATALOG.md) for duplicates. Add a row to [catalog/papers.csv](catalog/papers.csv) with the unversioned ID, topic key, short label and an original sentence explaining relevance. For corrections, edit the existing entry. Use an existing [topic key](catalog/topics.json). Treat the ID as text to preserve trailing zeros. Quote CSV fields that contain commas.
2. Supply the canonical arXiv URL, versioned ID, title, authors, submission date, topic, relevance, and provenance in the PR. Link to the rights information on the arXiv record. Identify the changed field and its source for a correction.
3. Use the metadata-only command below. For corrected upstream metadata, use `--refresh-id 2203.15556` with the actual ID. Check the generated record against the original. Keep abstracts faithful to arXiv.
4. Commit the CSV, updated manifest, catalog, relevant guide source lists and both corpus exports. Leave local downloads under the ignored `papers/` directory. Do not add the poem to the data.

The public text corpus accepts descriptive metadata and abstracts under [arXiv’s CC0 terms](https://info.arxiv.org/help/api/tou.html). The license of each paper is separate. For a new source, open an issue first with its provenance and reuse terms.

## Checks

```bash
python3 scripts/fetch_papers.py --metadata-only
python3 scripts/fetch_papers.py --verify-only
python3 -m unittest discover -s tests -p test_corpus.py
git diff --check
```

For trainer changes run `uv run --extra train python -m unittest discover -s tests -v`. Check changed guides in a browser at desktop and mobile sizes. After a merge, the [website](https://github.com/open-pretraining/open-pretraining.github.io) can refresh its copy with `python3 scripts/sync.py`.
