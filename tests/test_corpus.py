"""Offline checks for paper and guide contributions."""

import json
import re
import subprocess
import unittest
from datetime import date
from pathlib import Path

from scripts.fetch_papers import CATEGORIES, CURATED_PAPERS

ROOT = Path(__file__).resolve().parents[1]


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        cls.by_id = {row["arxiv_id"]: row for row in cls.rows}

    def test_unique_curated_metadata(self):
        self.assertEqual(len(self.by_id), len(self.rows))
        self.assertEqual(len(self.by_id), len(CURATED_PAPERS))
        self.assertEqual(set(self.by_id), {entry[0] for entry in CURATED_PAPERS})
        for aid, topic, label, reason in CURATED_PAPERS:
            with self.subTest(arxiv_id=aid):
                row = self.by_id[aid]
                self.assertRegex(aid, r"^\d{4}\.\d{5}$")
                self.assertRegex(row["versioned_id"], re.escape(aid) + r"v[1-9]\d*$")
                self.assertEqual(row["abs_url"], f"https://arxiv.org/abs/{aid}")
                self.assertIn(topic, CATEGORIES)
                self.assertEqual(
                    (row["category"], row["short_label"], row["why_it_matters"]),
                    (topic, label, reason),
                )
                self.assertTrue(
                    row["authors"] and all(name.strip() for name in row["authors"])
                )
                self.assertTrue(
                    all(
                        row[k].strip()
                        for k in ("why_it_matters", "short_label", "title", "abstract")
                    )
                )
                self.assertLessEqual(
                    date.fromisoformat(row["published"]),
                    date.fromisoformat(row["updated"]),
                )

    def test_public_corpus_contains_only_metadata(self):
        fields = (
            "arxiv_id",
            "versioned_id",
            "title",
            "authors",
            "published",
            "abs_url",
            "abstract",
        )
        lines = (
            (ROOT / "corpus/abstracts.jsonl").read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(
            [json.loads(line) for line in lines],
            [{k: row[k] for k in fields} for row in self.rows],
        )
        text = (ROOT / "corpus/abstracts.txt").read_text(encoding="utf-8")
        self.assertEqual(
            text.split("\n", 1)[1],
            "".join(
                f"\n{r['title']}\n{', '.join(r['authors'])}\n{r['published']} · {r['abs_url']}\n{r['abstract']}\n"
                for r in self.rows
            ),
        )
        if (ROOT / ".git").exists():
            tracked = (
                subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
                .decode()
                .split("\0")
            )
            self.assertFalse(
                [
                    path
                    for path in tracked
                    if path.lower().endswith(".pdf") or path.startswith("papers/")
                ]
            )

    def test_guide_source_links(self):
        for folder in ("guides", "website"):
            for path in (ROOT / folder).iterdir():
                if path.suffix not in (".md", ".html"):
                    continue
                with self.subTest(guide=path.name):
                    text = path.read_text(encoding="utf-8")
                    before, sources, after = text.split(
                        "<!-- Generated bibliography -->"
                    )
                    ids = set(re.findall(r"\b\d{4}\.\d{5}\b", before + after))
                    self.assertTrue(ids)
                    self.assertTrue(ids.issubset(self.by_id))
                    self.assertEqual(
                        ids,
                        set(
                            re.findall(r"https://arxiv.org/abs/(\d{4}\.\d{5})", sources)
                        ),
                    )

    def test_reject_invalid_selections(self):
        from scripts.catalog import validate

        row = CURATED_PAPERS[0]
        for records in (
            [],
            [row, row],
            [("2401.12345v2", *row[1:])],
            [("2413.12345", *row[1:])],
            [(row[0], "unknown", *row[2:])],
            [(*row[:3], "")],
            [row[:3]],
        ):
            with self.subTest(records=records), self.assertRaises(ValueError):
                validate(records)

    def test_catalog_credits(self):
        from scripts.catalog import byline

        text = (ROOT / "CATALOG.md").read_text(encoding="utf-8")
        entries = [line for line in text.splitlines() if line.startswith("| [\x60")]
        self.assertEqual(len(entries), len(self.rows))
        for row in self.rows:
            (entry,) = [line for line in entries if row["abs_url"] in line]
            self.assertIn(byline(row), entry)
            self.assertTrue(
                set(row).isdisjoint({"txt_lines", "pdf_bytes", "txt_path", "pdf_path"})
            )

    def test_paper_notes_cover_all_papers(self):
        notes_path = ROOT / "catalog" / "paper_notes.json"
        self.assertTrue(notes_path.exists(), "catalog/paper_notes.json must exist")
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        self.assertEqual(set(notes), set(self.by_id))
        for aid, entry in notes.items():
            with self.subTest(arxiv_id=aid):
                self.assertIsInstance(entry.get("tldr"), str)
                self.assertIsInstance(entry.get("why"), str)
                self.assertGreaterEqual(len(entry["tldr"].strip()), 20)
                self.assertGreaterEqual(len(entry["why"].strip()), 20)
