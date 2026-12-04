"""Offline dataset contract tests using original synthetic company fixtures."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from learning.candidate import build


def source_row(project, path, body, *, allowed=1, rights="內部原創，許可訓練"):
    return (project, path, hashlib.sha256(body.encode()).hexdigest(), "text",
            1, len(body.splitlines()), body, rights, allowed)


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "corpus.sqlite"
        self.out = self.root / "versions"
        self.rows = [
            source_row("company-a", "policy.md", "# 作業準則\n驗收紀錄按月彙整。"),
            source_row("company-a", "policy-copy.md", "# 作業準則\n驗收紀錄按月彙整。"),
            source_row("company-a", "helpers.py", "def to_millis(seconds):\n    return seconds * 1000"),
            source_row("company-b", "rules.txt", "配送分為兩種路線。"),
            source_row("company-a", "eval-copy.txt", "配送分為兩種路線。"),
            source_row("company-a", "same-target.md", "# 特別條款\n配送分為兩種路線。"),
            source_row("company-a", "not-authorized.txt", "保密文本不應匯出。", allowed=0),
            source_row("company-a", "missing-rights.txt", "缺少可追溯授權。", rights=""),
        ]
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE items(source, path, sha256, locator, start_line, end_line, text, rights, train_allowed)")
            conn.execute("CREATE VIEW corpus_segments AS SELECT * FROM items")
            conn.executemany("INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?)", self.rows)

    def produce(self):
        return build(self.db, self.out, {"company-a"}, {"company-b"})

    def test_provenance_rights_and_holdout(self):
        path = self.produce()
        train = [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]
        manifest = json.loads((path / "manifest.json").read_text())
        self.assertEqual(manifest["counts"], {"train": 2, "holdout": 1})
        self.assertEqual(manifest["excluded"], {"rights": 2, "duplicate_segment": 1, "holdout_overlap": 2})
        self.assertEqual({t["messages"][1]["content"] for t in train}, {"1 to_millis", "驗收紀錄按月彙整。"})
        for row in train:
            self.assertEqual(row["provenance"]["source"], "company-a")
            self.assertEqual(row["provenance"]["rights"], "內部原創，許可訓練")
            self.assertEqual(len(row["provenance"]["sha256"]), 64)
        for filename, expected in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((path / filename).read_bytes()).hexdigest(), expected)
        self.assertEqual(path.name, hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest())

    def test_permutation_and_rerun(self):
        path = self.produce()
        with sqlite3.connect(self.db) as conn:
            conn.execute("DELETE FROM items")
            conn.executemany("INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?)", reversed(self.rows))
        self.assertEqual(path, self.produce())

    def test_same_group_and_unknown_group(self):
        with self.assertRaisesRegex(ValueError, "same source group"):
            build(self.db, self.out, {"company-a"}, {"company-a"})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            build(self.db, self.out, {"absent"}, set())

    def test_training_requires_opt_in(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE items SET train_allowed = 0 WHERE source = 'company-a'")
        with self.assertRaisesRegex(ValueError, "No approved training"):
            self.produce()
        self.assertFalse(self.out.exists())

    def test_tampered_snapshot_never_overwritten(self):
        path = self.produce()
        (path / "train.jsonl").write_text("tampered\n")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.produce()
        self.assertEqual((path / "train.jsonl").read_text(), "tampered\n")


if __name__ == "__main__":
    unittest.main()
