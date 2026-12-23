#!/usr/bin/env python3
"""
Curated arXiv research library fetcher for LLM pretraining, architectures,
tokenizers, optimizers, scaling laws, GPU kernels, RL/post-training, and PersonalLLM.

Usage:
  python3 scripts/fetch_papers.py --metadata-only
  python3 scripts/fetch_papers.py --verify-only
  python3 scripts/fetch_papers.py
  python3 scripts/fetch_papers.py --add 2501.12948 --category 07-rl-and-post-training
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from http.client import HTTPException
from pathlib import Path

if __package__:
    from .build_references import main as render
    from .catalog import (
        CATEGORIES,
        MANIFEST_PATH,
        ROOT,
        read_specs,
        save_specs,
        validate,
    )
else:
    from build_references import main as render

    from catalog import (
        CATEGORIES,
        MANIFEST_PATH,
        ROOT,
        read_specs,
        save_specs,
        validate,
    )

PAPERS_DIR = ROOT / "papers"
USER_AGENT = "open-pretrain/1.0 (https://github.com/open-pretraining/open-pretrain)"
CURATED_PAPERS = read_specs()


def query_arxiv_metadata(
    arxiv_ids: list[str], cache: dict[str, dict] | None = None
) -> dict[str, dict]:
    """Fetch canonical metadata for a list of arXiv IDs in polite batches, reusing cache."""
    results: dict[str, dict] = {}
    to_fetch: list[str] = []
    for aid in arxiv_ids:
        if cache and aid in cache and cache[aid].get("title"):
            results[aid] = cache[aid]
        else:
            to_fetch.append(aid)

    if not to_fetch:
        return results

    batch_size = 25
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    for i in range(0, len(to_fetch), batch_size):
        batch = to_fetch[i : i + batch_size]
        url = f"https://export.arxiv.org/api/query?id_list={','.join(batch)}&max_results={len(batch)}"
        xml_data = None
        for attempt in range(1, 5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    xml_data = resp.read()
                break
            except (OSError, HTTPException, ValueError) as exc:
                wait_s = 3.5 * attempt
                print(
                    f"  [arXiv API retry {attempt}/4] {exc} — sleeping {wait_s:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
        if xml_data is None:
            continue
        root = ET.fromstring(xml_data)
        for entry in root.findall("atom:entry", ns):
            id_url = entry.findtext("atom:id", "", ns).strip()
            m = re.search(r"/abs/([^/]+)$", id_url)
            if not m:
                continue
            full_id = m.group(1)
            base_id = re.sub(r"v\d+$", "", full_id)
            title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns)).strip()
            summary = re.sub(
                r"\s+", " ", entry.findtext("atom:summary", "", ns)
            ).strip()
            published = entry.findtext("atom:published", "", ns).strip()[:10]
            updated = entry.findtext("atom:updated", "", ns).strip()[:10]
            authors = [
                a.findtext("atom:name", "", ns).strip()
                for a in entry.findall("atom:author", ns)
            ]
            primary_cat_el = entry.find("arxiv:primary_category", ns)
            primary_cat = (
                primary_cat_el.attrib.get("term", "")
                if primary_cat_el is not None
                else ""
            )
            results[base_id] = {
                "arxiv_id": base_id,
                "versioned_id": full_id,
                "title": title,
                "authors": authors,
                "published": published,
                "updated": updated,
                "primary_category": primary_cat,
                "abstract": summary,
                "abs_url": f"https://arxiv.org/abs/{base_id}",
                "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
            }
        if i + batch_size < len(to_fetch):
            time.sleep(3.5)
    return results


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-")


def download_pdf(pdf_url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(pdf_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if data[:4] != b"%PDF":
                raise ValueError(f"Non-PDF response ({len(data)} bytes)")
            tmp = dest.with_suffix(".pdf.tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except (OSError, HTTPException, ValueError) as exc:
            print(f"  [retry {attempt}/{retries}] {pdf_url}: {exc}", file=sys.stderr)
            time.sleep(3.5 * attempt)
    return False


def extract_text(pdf_path: Path, txt_path: Path) -> tuple[bool, int]:
    if txt_path.exists() and txt_path.stat().st_size > 500:
        return True, len(txt_path.read_text(errors="ignore").splitlines())
    try:
        res = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", str(pdf_path), str(txt_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode == 0 and txt_path.exists():
            lines = len(txt_path.read_text(errors="ignore").splitlines())
            return True, lines
        return False, 0
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        print(f"  [pdftotext error] {pdf_path.name}: {exc}", file=sys.stderr)
        return False, 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch & index curated arXiv pretraining research library."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify arXiv IDs and print titles.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.5,
        help="Delay between PDF downloads in seconds (minimum 3).",
    )
    parser.add_argument(
        "--add", help="Add a single arXiv ID to the manifest and download it."
    )
    parser.add_argument(
        "--category", default="08-frontier-recipes", choices=list(CATEGORIES.keys())
    )
    parser.add_argument("--label", default="", help="Short label when using --add.")
    parser.add_argument(
        "--why", default="Added manually.", help="Note when using --add."
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Update the catalog without downloading papers.",
    )
    parser.add_argument(
        "--refresh-id", help="Refresh cached metadata for one curated arXiv ID."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Rebuild all public files using cached metadata only.",
    )
    args = parser.parse_args()

    paper_specs = list(CURATED_PAPERS)
    if args.add:
        existing_ids = {p[0] for p in paper_specs}
        if args.add not in existing_ids:
            paper_specs.append(
                (args.add, args.category, args.label or args.add, args.why)
            )

    validate(paper_specs)
    cache: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        for row in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")):
            cache[row["arxiv_id"]] = row

    ids = [p[0] for p in paper_specs]
    if len(ids) != len(set(ids)):
        parser.error("Duplicate arXiv ID in the catalog")
    if args.refresh_id and args.refresh_id not in ids:
        parser.error("--refresh-id must be a curated arXiv ID")
    if args.offline and args.refresh_id:
        parser.error("--offline cannot refresh metadata")
    if args.refresh_id:
        cache.pop(args.refresh_id, None)
    new_count = sum(1 for aid in ids if aid not in cache)
    print(
        f"Checking metadata for {len(ids)} papers ({new_count} new to fetch from arXiv API)..."
    )
    meta_map = cache if args.offline else query_arxiv_metadata(ids, cache=cache)

    missing = [aid for aid in ids if aid not in meta_map]
    if missing:
        print(f"WARNING: Missing metadata for: {missing}", file=sys.stderr)

    if args.verify_only:
        for aid, cat, label, _ in paper_specs:
            m = meta_map.get(aid)
            if not m:
                print(f"[MISSING] {aid} ({label})")
            else:
                print(f"[OK] {aid} | {m['published']} | {label:34s} | {m['title']}")
        return 0 if not missing else 1

    if missing:
        print("Leaving the existing manifest untouched.", file=sys.stderr)
        return 1
    rows = []
    for aid, category, label, why in paper_specs:
        row = dict(meta_map[aid])
        for key in ("pdf_path", "txt_path", "pdf_bytes", "txt_lines"):
            row.pop(key, None)
        row.update(category=category, short_label=label, why_it_matters=why)
        if not row.get("title") or not row.get("authors") or not row.get("abstract"):
            parser.error(f"Incomplete metadata for {aid}")
        rows.append(row)
    if paper_specs != CURATED_PAPERS:
        save_specs(paper_specs)
    temp = MANIFEST_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    temp.replace(MANIFEST_PATH)
    render()
    if args.metadata_only or args.offline:
        return 0

    total_bytes = 0
    ok_pdf = 0
    ok_txt = 0
    failed: list[str] = []

    for idx, (aid, cat, label, why) in enumerate(paper_specs, start=1):
        m = meta_map.get(aid)
        if not m:
            failed.append(aid)
            continue
        slug = slugify(label)
        base_name = f"{aid}_{slug}"
        cat_dir = PAPERS_DIR / cat
        pdf_path = cat_dir / f"{base_name}.pdf"
        txt_path = cat_dir / f"{base_name}.txt"

        already = pdf_path.exists() and pdf_path.stat().st_size > 10_000
        print(
            f"[{idx:02d}/{len(paper_specs):02d}] {aid} ({label})...",
            end=" ",
            flush=True,
        )
        got_pdf = download_pdf(m["pdf_url"], pdf_path)
        got_txt = False
        txt_lines = 0
        if got_pdf:
            ok_pdf += 1
            got_txt, txt_lines = extract_text(pdf_path, txt_path)
            if got_txt:
                ok_txt += 1
            size_mb = pdf_path.stat().st_size / (1024 * 1024)
            print(f"OK ({size_mb:.2f} MB, {txt_lines} txt lines)")
        else:
            failed.append(aid)
            print("FAILED")

        if got_pdf:
            total_bytes += pdf_path.stat().st_size
        if not already:
            time.sleep(max(3.0, args.delay))

    total_mb = total_bytes / (1024 * 1024)
    print(
        f"\nDone! {ok_pdf}/{len(paper_specs)} PDFs ({total_mb:.1f} MB), {ok_txt} text files extracted."
    )
    if failed:
        print(f"Failed IDs: {failed}", file=sys.stderr)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
