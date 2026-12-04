"""Regression tests for the negative paths and trust boundary of release review."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from verify import BASE_MODEL, DEPLOYMENT_ID, TARGET, Bundle, adapter, agent_patch, comparison, generation, reload_model, review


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

    def test_reload_requires_new_provider_response_even_across_endpoints(self):
        self.add_file("adapter_weights", "fixture-weights")
        common = {"checkpoint_id": "checkpoint-7", "base_revision": "revision-3",
                  "adapter_sha256": self.manifest["artifacts"]["adapter_weights"]["sha256"]}
        self.add_file("training_receipt", common)
        self.add_file("reload_receipt", dict(common, served_model=DEPLOYMENT_ID))
        self.add_file("smoke_tasks", [{"id": "port", "answer_kind": "port"}])
        task_hash = self.manifest["artifacts"]["smoke_tasks"]["sha256"]

        def inference(key, model, identifier):
            rows = [{"record": "start", "model": model, "tasks_sha256": task_hash, "planned": 1,
                     "endpoint": f"https://{key}.invalid"},
                    {"record": "task", "id": "port", "model": model, "response_model": model,
                     "response_id": identifier, "http_status": 200, "usage": {"total_tokens": 9},
                     "content": '{"value":0,"expected":0}', "status": "passed"},
                    {"record": "summary", "total": 1, "passed": 1, "failed": 0, "errors": 0}]
            self.add_file(key, [dict(row, run_id=f"local-{key}") for row in rows], jsonl=True)

        inference("base_inference", BASE_MODEL, "resp-first")
        inference("reload_inference", DEPLOYMENT_ID, "resp-first")
        self.assertIn("1/1", generation(self.bundle, "base_inference", BASE_MODEL))
        self.assertIn("1/1", generation(self.bundle, "reload_inference", DEPLOYMENT_ID))
        with self.assertRaisesRegex(ValueError, "重複使用供應商回應 ID"):
            reload_model(self.bundle)
        inference("reload_inference", DEPLOYMENT_ID, "resp-second")
        self.assertIn("1/1", reload_model(self.bundle))
        for key, model in (("base_inference", BASE_MODEL), ("reload_inference", DEPLOYMENT_ID)):
            for invalid in ("", " ", None, 123):
                with self.subTest(key=key, invalid=invalid):
                    inference(key, model, invalid)
                    with self.assertRaisesRegex(ValueError, "response_id"):
                        reload_model(self.bundle)
            inference(key, model, f"valid-{key}")

    def test_agent_requires_two_changed_text_files_and_clean_test_log(self):
        trial = {"task_name": "private-case", "task_checksum": "a" * 64,
                 "agent_info": {"name": "openhands-sdk"}, "trial_name": "test-trial",
                 "agent_result": {"n_output_tokens": 12}, "reward_valid": True,
                 "exception_info": None, "verifier_result": {"rewards": {"reward": 1}}}
        self.add_file("agent_trial", trial)
        self.add_file("reload_receipt", {"served_model": "testmodel-1.0"})
        self.add_file("agent_trajectory", {"model": "testmodel-1.0",
                                          "steps": [{"source": "agent", "tool_calls": ["test"]}]})

        def raw(key, text):
            path = self.root / key
            path.write_text(text)
            self.manifest["artifacts"][key] = {"path": key, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

        def change(path):
            return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
                    "@@ -1 +1 @@\n-before\n+after\n")

        good = change("a.py") + change("b.py")
        raw("agent_patch", good)
        for log in ("Ran 2 tests in 0.01s\n\nOK\n", "Ran 2 tests in 0.01s\n\nOK (skipped=1)\n",
                    "=== 2 passed in 0.01s ===\n",
                    "2 passed, 1 warning in 0.02s\n"):
            with self.subTest(valid_log=log):
                raw("agent_tests", log)
                self.assertIn("2 個檔案", agent_patch(self.bundle))
        for log in ("1 failed, 1 passed in 0.30s\n", "1 passed, 1 error in 0.30s\n",
                    "Ran 2 tests in 0.01s\n\nFAILED (failures=1)\n",
                    "Ran 2 tests in 0.01s\n\nOK (skipped=2)\n", "0 passed in 0.01s\n"):
            with self.subTest(invalid_log=log):
                raw("agent_tests", log)
                with self.assertRaisesRegex(ValueError, "測試"):
                    agent_patch(self.bundle)
        raw("agent_tests", "2 passed in 0.01s\n")
        for bad in (change("a.py") + "diff --git a/b.py b/b.py\n",
                    change("a.py") + "diff --git a/b.py b/b.py\nold mode 100644\nnew mode 100755\n",
                    change("a.py") + change("a.py")):
            with self.subTest(invalid_patch=bad):
                raw("agent_patch", bad)
                with self.assertRaisesRegex(ValueError, "跨檔補丁"):
                    agent_patch(self.bundle)

    def test_cursor_comparison_checks_checksum_and_binary_reward(self):
        digest = "ab" * 32
        own = {"task_checksum": digest, "verifier_result": {"rewards": {"reward": 1}}}
        cursor = {"task_checksum": digest.upper(), "agent_info": {"name": "cursor-cli"},
                  "exception_info": None, "reward_valid": True, "agent_result": {"n_output_tokens": 10}}
        self.add_file("agent_trial", own)
        for score in (0, 1.0, True, float("nan"), float("inf"), -1, 2, 0.5):
            with self.subTest(score=score):
                row = dict(cursor, verifier_result={"rewards": {"reward": score}})
                self.add_file("cursor_trials", [row], jsonl=True)
                if type(score) in (int, float) and score in (0, 1):
                    self.assertIn("1 筆同題", comparison(self.bundle))
                else:
                    with self.assertRaisesRegex(ValueError, "reward"):
                        comparison(self.bundle)
        valid = dict(cursor, verifier_result={"rewards": {"reward": 1}})
        for own_digest, cursor_digest in (("fixture", "fixture"), (digest, "invalid"), (digest, "1" * 64)):
            with self.subTest(own=own_digest, cursor=cursor_digest):
                self.add_file("agent_trial", dict(own, task_checksum=own_digest))
                self.add_file("cursor_trials", [dict(valid, task_checksum=cursor_digest)], jsonl=True)
                with self.assertRaises(ValueError):
                    comparison(self.bundle)


    @unittest.skipUnless(find_spec("safetensors") and find_spec("numpy"), "optional adapter SDKs")
    def test_adapter_targets_and_explicit_revision_must_match(self):
        from safetensors.numpy import save_file
        import numpy

        module = "base_model.model.model.layers.0.self_attn.q_proj"
        weights = self.root / "adapter_model.safetensors"
        save_file({module + ".lora_A.weight": numpy.ones((1, 2), dtype="float32"),
                   module + ".lora_B.weight": numpy.ones((2, 1), dtype="float32")}, weights)
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.manifest["artifacts"]["adapter_weights"] = {"path": weights.name, "sha256": digest}
        self.add_file("training_receipt", {"adapter_sha256": digest, "base_revision": "a" * 40})
        metadata = {"base_model_name_or_path": BASE_MODEL, "r": 1, "lora_alpha": 2,
                    "revision": "a" * 40, "target_modules": ["q_proj"]}

        def check():
            config = self.root / "adapter_config.json"
            config.write_text(json.dumps(metadata))
            self.manifest["artifacts"]["adapter_config"] = {
                "path": config.name, "sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
            return adapter(self.bundle)

        self.assertIn("1 個 LoRA", check())
        metadata["revision"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "底座修訂版不符"):
            check()
        del metadata["revision"]
        self.assertIn("1 個 LoRA", check())
        metadata["target_modules"] = ["v_proj"]
        with self.assertRaisesRegex(ValueError, "absent from target_modules"):
            check()


if __name__ == "__main__":
    unittest.main(verbosity=2)
