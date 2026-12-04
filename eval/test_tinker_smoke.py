"""Offline native SDK contract and evidence integrity regressions. No real requests."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import tinker_smoke as smoke

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "release"))
from verify import BASE_MODEL, Bundle, file_hash, generation


class NativeSmoke(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = self.root / "tasks.json"
        self.tasks.write_text(json.dumps([dict(id="q", task="test port", answer_kind="port")]))
        self.output = self.root / "sample.jsonl"
        self.flags = ["--dispatch", "--tasks", str(self.tasks), "--output", str(self.output),
                      "--budget-usd", ".1", "--input-usd-per-million", "1", "--output-usd-per-million", "2",
                      "--max-input-tokens", "10", "--max-output-tokens", "9"]
        self.renderer = Mock()
        self.renderer.build_generation_prompt.return_value.to_ints.return_value = [1, 2, 3]
        self.termination = SimpleNamespace(is_clean=True, value="eos")
        self.renderer.parse_response.return_value = ({"content": "final"}, self.termination)
        self.renderer.get_stop_sequences.return_value = [99]
        self.cookbook = Mock()
        self.cookbook.model_info.get_recommended_renderer_name.return_value = smoke.RENDERER
        self.cookbook.renderers.get_renderer.return_value = self.renderer
        self.cookbook.renderers.get_text_content.return_value = '{"value":0,"expected":0}'
        self.service = Mock()
        self.sampler = self.service.create_sampling_client.return_value.result.return_value
        self.sampler._sampling_session_id = "fixture-session"
        self.info = SimpleNamespace(base_model=smoke.BASE_MODEL, model_path=None, sampler_id="fixture-session")
        self.service.create_rest_client.return_value.get_sampler.return_value.result.return_value = self.info
        self.sequence = SimpleNamespace(sequence_id="fixture-sequence", tokens=[4,5,99], stop_reason="stop")
        self.sampler.sample.return_value.result.return_value = SimpleNamespace(sequences=[self.sequence])
        self.sdk = Mock()
        self.sdk.ServiceClient.return_value = self.service
        self.tokenizer = Mock()
        self.enterContext(patch.dict(sys.modules, {"tinker": self.sdk, "tinker_cookbook": self.cookbook,
                     "tinker_cookbook.tokenizer_utils": self.tokenizer}))
        self.enterContext(patch.object(smoke, "version", return_value="0.0.test"))
        self.enterContext(patch.dict(os.environ, {"TINKER_API_KEY": "offline-fixture"}))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def rows(self):
        return [json.loads(line) for line in self.output.read_text().splitlines()]

    def verify(self, rows, key="base_inference", model=BASE_MODEL):
        variant = self.root / "review.jsonl"
        variant.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest = {"artifacts": {name: {"path": path.name, "sha256": file_hash(path)}
                    for name, path in [("smoke_tasks", self.tasks), (key, variant)]}}
        return generation(Bundle(manifest, self.root), key, model)

    def test_native_sdk_fields_and_immutable_evidence(self):
        self.assertEqual(smoke.main(self.flags), 0)
        rows = self.rows()
        self.assertIn("1/1", self.verify(rows))
        self.sdk.ServiceClient.assert_called_once_with(base_url=smoke.API_URL)
        self.service.create_sampling_client.assert_called_once_with(base_model=smoke.MODEL)
        self.service.create_rest_client.return_value.get_sampler.assert_called_once_with("fixture-session")
        self.tokenizer.get_tokenizer.assert_called_once_with(smoke.MODEL)
        self.sdk.types.SamplingParams.assert_called_once_with(max_tokens=9, temperature=0, stop=[99])
        self.assertEqual(self.sampler.sample.call_args.kwargs["num_samples"], 1)
        self.assertEqual(rows[2]["output_ids_sha256"], smoke.token_hash([4,5,99]))
        self.assertEqual((rows[2]["input_tokens"], rows[2]["output_tokens"]), (3, 3))
        original = self.output.read_bytes()
        with self.assertRaises(SystemExit):
            smoke.main(self.flags)
        self.assertEqual(self.output.read_bytes(), original)
        self.sampler.sample.assert_called_once()

    def test_offline_guards_run_before_any_sdk_or_tokenizer(self):
        self.assertEqual(smoke.main([]), 0)
        self.tasks.write_text(json.dumps([dict(id=str(i), task="port", answer_kind="port") for i in range(2)]))
        # Each worst-case sample fits, but their sum exceeds this budget.
        with self.assertRaises(SystemExit):
            smoke.main(self.flags + ["--budget-usd", ".000029"])
        with patch.dict(os.environ, {"TINKER_API_KEY": ""}), self.assertRaises(SystemExit):
            smoke.main(self.flags)
        self.tokenizer.get_tokenizer.assert_not_called()
        self.sdk.ServiceClient.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_whole_suite_rendered_before_sampling(self):
        self.tasks.write_text(json.dumps([dict(id=str(i), task="port", answer_kind="port") for i in range(2)]))
        self.renderer.build_generation_prompt.side_effect = [Mock(to_ints=lambda: [0]),
                                                            Mock(to_ints=lambda: [0] * 11)]
        self.assertEqual(smoke.main(self.flags), 2)
        self.sampler.sample.assert_not_called()
        self.assertEqual(self.rows()[-1]["errors"], 1)

    def test_wrong_server_sampler_never_samples(self):
        self.info.base_model = "other/model"
        self.assertEqual(smoke.main(self.flags), 2)
        self.sampler.sample.assert_not_called()

    def test_truncated_parse_retains_native_usage_without_reasoning(self):
        self.termination.is_clean = False
        self.termination.value = "malformed"
        self.sequence.stop_reason = "length"
        self.assertEqual(smoke.main(self.flags), 1)
        self.cookbook.renderers.get_text_content.assert_not_called()
        row = self.rows()[2]
        self.assertEqual((row["sequence_id"], row["output_tokens"], row["stop_reason"]),
                         ("fixture-sequence", 3, "length"))
        self.assertEqual((row["parse_termination"], row["content"], row["complete"]),
                         ("malformed", "", False))
        with self.assertRaises(ValueError):
            self.verify(self.rows())

    def test_decoder_error_retains_native_receipt(self):
        self.renderer.parse_response.side_effect = ValueError("sensitive response")
        self.assertEqual(smoke.main(self.flags), 2)
        row = self.rows()[2]
        self.assertEqual((row["sequence_id"], row["output_tokens"], row["parse_termination"]),
                         ("fixture-sequence", 3, "decoder_error"))
        self.assertNotIn("sensitive", self.output.read_text())

    def test_empty_native_sequence(self):
        self.sequence.tokens = []
        self.assertEqual(smoke.main(self.flags), 1)
        self.assertEqual(self.rows()[2]["output_tokens"], 0)
        self.assertEqual(self.rows()[2]["sequence_id"], "fixture-sequence")
        with self.assertRaises(ValueError):
            self.verify(self.rows())

    def test_tampered_receipts_and_ineligible_native_reload(self):
        self.assertEqual(smoke.main(self.flags), 0)
        baseline = self.rows()
        for idx, field, value in [(0, "endpoint", "https://other.invalid"), (1, "model_path", "other"),
                                  (1, "base_model", "wrong"), (2, "sequence_id", " "), (2, "sampler_id", "other"),
                                  (2, "response_id", "pretend-http"), (2, "vendor_charge_usd", 0),
                                  (2, "estimated_usd", "1/0"), (2, "estimated_usd", "1e-999999999999999999"),
                                  (0, "worst_case_estimate_usd", "Infinity"),
                                  (2, "content", ""), (2, "input_tokens", 11), (2, "output_tokens", 0),
                                  (2, "passed", False), (2, "parse_termination", "malformed"),
                                  (2, "content", '{"value":3,"expected":0}')]:
            with self.subTest(field=field, value=value):
                rows = deepcopy(baseline)
                rows[idx][field] = value
                with self.assertRaises(ValueError):
                    self.verify(rows)
        rows = deepcopy(baseline)
        rows[0]["model"] = "testmodel-1.0"
        with self.assertRaisesRegex(ValueError, "基礎"):
            self.verify(rows, "reload_inference", "testmodel-1.0")


if __name__ == "__main__":
    unittest.main()
