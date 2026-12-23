"""Refresh guide bibliographies and CC0 abstract files from cached arXiv metadata."""

import json
import re
from html import escape

if __package__:
    from .catalog import MANIFEST_PATH, ROOT, byline, write_catalog
else:
    from catalog import MANIFEST_PATH, ROOT, byline, write_catalog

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


ASIDES = {
    "pretraining": "Our fallback for pretraining questions is long division.",
    "optimizers": "Adam remembers two moments. The lab notebook should remember the learning rate.",
    "tokenizers": "The tokenizer has divided the committee. It started with the word “committee.”",
    "attention-and-kernels": "Attention is expensive. The cache has kept the receipts.",
    "post-training-and-personal-llms": "The verifier passed eight rollouts. Seven of them had the right answer for the wrong reason.",
    "personal-llm-and-pretraining-guide": "Your model may learn your preferences. It will still suggest a meeting at 8 a.m.",
}


def bibliography(path, papers):
    text = path.read_text(encoding="utf-8")
    text = re.sub(f"{MARKER}.*?{MARKER}\\n?", "", text, flags=re.DOTALL)
    ids = sorted(set(re.findall(r"\b\d{4}\.\d{5}\b", text)))
    links = []
    for aid in ids:
        paper = papers[aid]
        label = escape(f"{paper['title']} (arXiv {aid})")
        links.append(
            f'<li>{escape(byline(paper))} ({paper["published"][:4]}). <a href="{paper["abs_url"]}">{label}</a></li>'
        )
    slug = path.stem.replace("-by-the-numbers", "")
    if slug == "index":
        slug = "pretraining"
    base = "https://openpretrain.ai/guides/"
    link = base + slug + "/" if path.parent.name == "website" else base
    block = (
        "\n".join(
            [
                MARKER,
                f"<p><em>{escape(ASIDES[slug])}</em></p>" if slug in ASIDES else "",
                (
                    "<p>Research credit belongs to the original authors linked below. "
                    'Maintained by <a href="https://tryardent.com">Ardent</a>. '
                    f'<a href="{link}">Interactive Guides</a> · <a href="{base}#verification">Disclosure and checks</a> · '
                    '<a href="https://openpretrain.ai/sitemap/">Site map</a> · '
                    '<a href="https://openpretrain.ai/manifesto/">Manifesto</a> · '
                    '<a href="https://github.com/open-pretraining/open-pretrain/blob/main/CHANGELOG.md">Revision log</a></p>'
                ),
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
