"""Refresh guide bibliographies and CC0 abstract files from cached arXiv metadata."""

import json
import re
from html import escape
from pathlib import Path

from fetch_papers import ROOT, MANIFEST_PATH, write_catalog

FIELDS = (
    "arxiv_id",
    "versioned_id",
    "title",
    "authors",
    "published",
    "abs_url",
    "abstract",
)
MARKER = "<!-- Generated bibliography -->"


def bibliography(path, papers):
    text = path.read_text(encoding="utf-8")
    text = re.sub(f"{MARKER}.*?{MARKER}\\n?", "", text, flags=re.S)
    ids = sorted(set(re.findall(r"\b\d{4}\.\d{5}\b", text)))
    links = []
    for aid in ids:
        paper = papers[aid]
        label = escape(f"{paper['title']} (arXiv {aid})")
        links.append(f'<li><a href="{paper["abs_url"]}">{label}</a></li>')
    block = (
        "\n".join(
            [
                MARKER,
                f"<details><summary>Sources on arXiv ({len(ids)})</summary>",
                "<ol>",
                *links,
                "</ol>",
                "</details>",
                MARKER,
            ]
        )
        + "\n"
    )
    anchor = (
        '    <p class="section-desc">We used Antigravity'
        if path.suffix == ".html"
        else "We used Antigravity"
    )
    if anchor in text:
        text = text.replace(anchor, block + anchor, 1)
    elif path.suffix == ".html":
        text = text.replace("</body>", block + "</body>", 1)
    else:
        text = text.rstrip() + "\n\n" + block
    path.write_text(text, encoding="utf-8")


def main():
    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    papers = {item["arxiv_id"]: item for item in rows}
    assert len(papers) == len(rows)
    for aid, row in papers.items():
        assert re.fullmatch(r"\d{4}\.\d{5}", aid)
        assert row["abs_url"] == f"https://arxiv.org/abs/{aid}"
        assert row["abstract"].strip()
    write_catalog(rows)
    for folder in ("guides", "website"):
        for path in (ROOT / folder).iterdir():
            if path.suffix in {".md", ".html"}:
                bibliography(path, papers)
    corpus = ROOT / "corpus"
    corpus.mkdir(exist_ok=True)
    with (
        (corpus / "abstracts.txt").open("w", encoding="utf-8") as txt,
        (corpus / "abstracts.jsonl").open("w", encoding="utf-8") as lines,
    ):
        txt.write(
            "arXiv abstracts · CC0 1.0 · https://info.arxiv.org/help/api/tou.html\n"
        )
        for row in rows:
            lines.write(
                json.dumps({key: row[key] for key in FIELDS}, ensure_ascii=False) + "\n"
            )
            txt.write(
                f"\n{row['title']}\n{', '.join(row['authors'])}\n"
                f"{row['published']} · {row['abs_url']}\n{row['abstract']}\n"
            )


if __name__ == "__main__":
    main()
