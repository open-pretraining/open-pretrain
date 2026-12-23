#!/usr/bin/env python3
"""
Fast local full-text search across the extracted arXiv pretraining research corpus.

Usage:
  python3 scripts/search_corpus.py "compute multiplier"
  python3 scripts/search_corpus.py "MuonClip" --category 08-frontier-recipes
  python3 scripts/search_corpus.py "FLOPs" --regex --max-per-paper 3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search extracted arXiv papers locally."
    )
    parser.add_argument("query", help="Search string or regex pattern.")
    parser.add_argument(
        "--category", help="Filter by category folder (e.g., 05-scaling-laws)."
    )
    parser.add_argument(
        "--regex", action="store_true", help="Treat query as regular expression."
    )
    parser.add_argument(
        "--case-sensitive", action="store_true", help="Case-sensitive match."
    )
    parser.add_argument(
        "--max-per-paper", type=int, default=2, help="Max snippets per paper."
    )
    parser.add_argument(
        "--limit", type=int, default=25, help="Max matching papers to display."
    )
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        print("manifest.json not found. Run scripts/fetch_papers.py first.")
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    flags = 0 if args.case_sensitive else re.IGNORECASE
    pattern = re.compile(args.query if args.regex else re.escape(args.query), flags)

    local_text = {
        p.name.split("_", 1)[0]: p for p in sorted((ROOT / "papers").glob("*/*.txt"))
    }
    hits = []
    for entry in manifest:
        if args.category and entry.get("category") != args.category:
            continue
        txt_path = local_text.get(entry["arxiv_id"])
        if not txt_path:
            continue
        entry["txt_path"] = str(txt_path.relative_to(ROOT))
        text = txt_path.read_text(encoding="utf-8", errors="ignore")
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        snippets = []
        for m in matches[: args.max_per_paper]:
            start = max(0, m.start() - 100)
            end = min(len(text), m.end() + 140)
            snippet = re.sub(r"\s+", " ", text[start:end]).strip()
            snippets.append(snippet)
        hits.append((len(matches), entry, snippets))

    hits.sort(key=lambda x: x[0], reverse=True)
    print(f"Found matches in {len(hits)} papers for {args.query!r}:\n")
    for count, entry, snippets in hits[: args.limit]:
        print(
            f"[{entry['arxiv_id']}] {entry['short_label']} ({entry['published']}) — {count} hit(s)"
        )
        print(f"  Title: {entry['title']}")
        print(f"  File:  {entry['txt_path']}")
        for s in snippets:
            print(f"    ...{s}...")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
