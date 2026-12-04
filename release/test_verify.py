"""Regression tests for the negative paths and trust boundary of release review."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from verify import Bundle, BASE_MODEL, TARGET, agent_patch, generation, review


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {"target": TARGET, "artifacts": {}}
        self.bundle = Bundle(self.manifest, self.root)

    def add_file(self, key, value, jsonl=False):
        path = self.root / key
        text = ("\n".join(map(json.dumps, value)) if jsonl else json.dumps(value))
        path.write_text(text)
        self.manifest["artifacts"][key] = {
            "path": key, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_incomplete_and_empty_evidence(self):
        self.assertEqual(review(self.root / "absent", self.root)["判決"], "未達標")
        path = self.root / "manifest.json"
        path.write_text('{"target":"Testmodel 1.0","passed":true,"artifacts":{}}')
        self.assertTrue(all(r["狀態"] == "資料不足" for r in review(path, self.root)["項目"]))

    def test_reject_changed_artifact(self):
        self.add_file("training_receipt", {"job_id": "example"})
        (self.root / "training_receipt").write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.bundle.file("training_receipt")

    def test_oracle_and_public_task_do_not_qualify(self):
        self.add_file("agent_trial", {"agent_info": {"name": "oracle"}, "task_name": "unknown"})
        self.add_file("reload_receipt", {"served_model": "our-model"})
        with self.assertRaisesRegex(ValueError, "非目標"):
            agent_patch(self.bundle)
        self.add_file("agent_trial", {"agent_info": {"name": "openhands-sdk"}, "task_name": "composer/zero-port"})
        with self.assertRaisesRegex(ValueError, "冒煙題"):
            agent_patch(self.bundle)

    def test_recompute_raw_answer(self):
        self.add_file("smoke_tasks", [{"id": "t", "answer_kind": "port"}])
        task_hash = self.manifest["artifacts"]["smoke_tasks"]["sha256"]
        rows = [{"record": "start", "model": BASE_MODEL, "tasks_sha256": task_hash, "planned": 1},
                {"record": "task", "id": "t", "model": BASE_MODEL, "response_model": BASE_MODEL,
                 "response_id": "test-id", "http_status": 200, "usage": {"total_tokens": 8},
                 "content": "{}", "status": "passed"},
                {"record": "summary", "total": 1, "passed": 1, "failed": 0, "errors": 0}]
        for row in rows:
            row["run_id"] = "test"
        self.add_file("base_inference", rows, jsonl=True)
        with self.assertRaisesRegex(ValueError, "重算不符"):
            generation(self.bundle, "base_inference", BASE_MODEL)
        rows[1]["status"] = "failed"
        rows[2].update(passed=0, failed=1)
        self.add_file("base_inference", rows, jsonl=True)
        with self.assertRaisesRegex(ValueError, "冒煙題未通過：0/1"):
            generation(self.bundle, "base_inference", BASE_MODEL)
        rows[1].update(content='{"value":0,"expected":0}', status="passed")
        rows[2].update(passed=1, failed=0)
        self.add_file("base_inference", rows, jsonl=True)
        self.assertIn("1/1", generation(self.bundle, "base_inference", BASE_MODEL))
        rows[1]["passed"] = False
        self.add_file("base_inference", rows, jsonl=True)
        with self.assertRaisesRegex(ValueError, "通過旗標與重算不符"):
            generation(self.bundle, "base_inference", BASE_MODEL)
        rows[1]["passed"] = True
        rows[2]["status"] = "failed"
        self.add_file("base_inference", rows, jsonl=True)
        with self.assertRaisesRegex(ValueError, "摘要判決與逐題結果不符"):
            generation(self.bundle, "base_inference", BASE_MODEL)

    def test_outside_paths_rejected(self):
        self.manifest["artifacts"]["file"] = {"path": "../outside", "sha256": ""}
        with self.assertRaisesRegex(ValueError, "超出"):
            self.bundle.file("file")


if __name__ == "__main__":
    unittest.main(verbosity=2)
