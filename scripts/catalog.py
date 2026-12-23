"""Read editorial choices and render the public paper list."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "manifest.json"
CATALOG_PATH = ROOT / "CATALOG.md"
SOURCE = ROOT / "catalog" / "papers.csv"
CATEGORIES = json.loads((SOURCE.parent / "topics.json").read_text(encoding="utf-8"))
FIELDS = ("arxiv_id", "category", "short_label", "why_it_matters")


def validate(specs):
    seen = set()
    for line, row in enumerate(specs, 2):
        if len(row) != len(FIELDS) or any(
            not x.strip() or x != x.strip() or len(x.splitlines()) != 1 for x in row
        ):
            raise ValueError(
                f"papers.csv row {line} needs four nonempty, trimmed fields"
            )
        aid, topic, _, _ = row
        if not re.fullmatch(r"[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{5}", aid):
            raise ValueError(
                f"papers.csv row {line} needs an unversioned arXiv ID, got {aid!r}"
            )
        if aid in seen:
            raise ValueError(f"Duplicate arXiv ID {aid} in row {line}")
        if topic not in CATEGORIES:
            raise ValueError(f"Unknown topic {topic!r} in row {line}")
        seen.add(aid)
    if not seen:
        raise ValueError("Empty paper list")


def read_specs(path=SOURCE):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if tuple(next(reader, [])) != FIELDS:
            raise ValueError(f"Expected header {FIELDS} in {path}")
        rows = [tuple(row) for row in reader]
    validate(rows)
    return rows


def save_specs(rows):
    validate(rows)
    temp = SOURCE.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    temp.replace(SOURCE)


def byline(row):
    names = row["authors"]
    return ", ".join(names) if len(names) <= 3 else names[0] + " et al."


def write_catalog(manifest: list[dict]) -> None:
    by_cat: dict[str, list[dict]] = {k: [] for k in CATEGORIES}
    for item in manifest:
        by_cat.setdefault(item["category"], []).append(item)

    total_papers = len(manifest)
    lines = [
        "# Open Pretraining research catalog",
        "",
        (
            "Every scaling law, optimizer, attention kernel, and post-training method in this catalog traces back to "
            "researchers who published their methods, math, and empirical results in public—with many also releasing code, weights, datasets, or ablations. "
            "Research credit belongs to the original authors."
        ),
        "",
        "[Open Pretraining](https://openpretrain.ai/) · [Guides](https://openpretrain.ai/guides/) · [Site map](https://openpretrain.ai/sitemap/) · [Manifesto](https://openpretrain.ai/manifesto/) · [Revision log](CHANGELOG.md) · Maintained by [Ardent](https://tryardent.com)",
        "",
        "Generated from [papers.csv](catalog/papers.csv) and cached arXiv metadata. [Suggest a paper](CONTRIBUTING.md) or [search by any author](https://openpretrain.ai/#papers).",
        "",
        f"{total_papers} papers across {len(CATEGORIES)} topics. Each entry links to the original arXiv record and its license.",
        "",
        (
            "Descriptive metadata comes from [arXiv](https://info.arxiv.org/help/api/tou.html) under CC0. "
            "The papers retain their individual licenses. PDFs and full-text extracts stay local."
        ),
        "",
        "[Abstracts as plain text](corpus/abstracts.txt) · [Abstracts as JSON Lines](corpus/abstracts.jsonl)",
        "",
        "We used Antigravity, Codex, and Kimi with OpenCode to help build and verify these guides.",
        "",
        "Our recommended fallback for a difficult pretraining question is an earlier paper.",
        "",
        "## Quick Search",
        "Use the local full-text search after fetching papers with `python3 scripts/fetch_papers.py`.",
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
        anchor = re.sub(
            r"[^a-z0-9 -]", "", f"{cat_key} {meta['title']}".lower()
        ).replace(" ", "-")
        lines.append(f"- [`{cat_key}` — {meta['title']}](#{anchor}) ({count} papers)")
    lines.append("")

    for cat_key, meta in CATEGORIES.items():
        items = sorted(by_cat.get(cat_key, []), key=lambda x: x.get("published", ""))
        lines.extend(
            [
                f"## {cat_key}: {meta['title']}",
                f"- **Scope:** {meta['description']}",
                "",
                "| ID | Date | Paper | Authors | Why It Matters |",
                "|---|---|---|---|---|",
            ]
        )
        for m in items:
            aid = m["arxiv_id"]
            date = m.get("published", "")
            label = m["short_label"].replace("|", "\\|")
            title = m["title"].replace("|", "\\|")
            authors = byline(m).replace("|", "\\|")
            why = m["why_it_matters"].replace("|", "\\|")
            lines.append(
                f"| [\x60{aid}\x60]({m['abs_url']}) | {date} | **{label}**<br>{title} | {authors} | {why} |"
            )
        lines.append("")

    CATALOG_PATH.write_text("\n".join(lines), encoding="utf-8")
