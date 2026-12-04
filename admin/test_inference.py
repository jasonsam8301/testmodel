"""Loopback HTTP and persistent SQLite tests; no hosted model or paid requests."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from .inference import infer_once
from .store import Store


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        target = self.server
        target.paths.append(self.path)
        target.headers_seen.append(self.headers)
        target.received.set()
        target.release.wait(timeout=10)
        mode = body["messages"][0]["content"]
        if mode == "offline":
            self.connection.close()
            return
        if mode == "redirect":
            self.send_response(307)
            self.send_header("Location", "/unapproved")
            self.end_headers()
            return
        response = {"id": "synthetic-completion", "object": "chat.completion", "created": 1,
                    "model": "other-revision" if mode == "wrong" else body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "fixture"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
        if mode == "separate-revision":
            response["model_revision"] = "r1"
        if mode == "excess":
            response["usage"] = {"prompt_tokens": 5, "completion_tokens": 1000, "total_tokens": 1005}
        encoded = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "ledger.sqlite")
        self.store.set_policy(per_request_usd="1", monthly_usd="5", stopped=False)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        self.http.paths = []
        self.http.headers_seen = []
        self.http.release, self.http.received = threading.Event(), threading.Event()
        self.http.release.set()
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        url = f"http://127.0.0.1:{self.http.server_port}/v1"
        env = patch.dict(os.environ, {"TESTMODEL_OPENAI_BASE_URL": url, "TESTMODEL_OPENAI_MODEL": "base",
                                     "TESTMODEL_OPENAI_REVISION": "r1", "TESTMODEL_OPENAI_API_KEY": "",
                                     "TESTMODEL_OPENAI_SERVED_MODEL": "", "TESTMODEL_OPENAI_CONTEXT_TOKENS": "1024",
                                     "OPENAI_CUSTOM_HEADERS": "X-Unrelated: fixture-only"})
        env.start()
        self.addCleanup(env.stop)
        now = datetime.now(timezone.utc)
        self.service = dict(id="openai-compatible", label="fixture", capability="inference",
                            model="base", revision="r1", enabled=True, verified=True,
                            endpoint=url, evidence="local-fixture", price_source="synthetic",
                            price_in_usd="0.1", price_out_usd="2",
                            quoted_at=(now - timedelta(hours=1)).isoformat(),
                            expires_at=(now + timedelta(hours=1)).isoformat())
        self.store.upsert_service(**self.service)

    def call(self, text="ok", rid="fixture-run"):
        return infer_once(self.store, prompt=text, request_id=rid, max_output_tokens=8)

    def test_settlement_and_replay(self):
        result = self.call()
        self.assertEqual(result["status"], "settled")
        self.assertEqual(result["actual_usd"], "0.000005")
        self.assertEqual(result["response"]["completion_tokens"], 2)
        self.assertEqual(result["response"]["served_model"], "base@r1")
        self.assertEqual(result["response"]["content"], "fixture")
        self.assertEqual(self.call()["response"], result["response"])
        self.assertEqual(self.http.paths, ["/v1/chat/completions"])
        self.assertNotIn("Authorization", self.http.headers_seen[0])
        self.assertNotIn("X-Unrelated", self.http.headers_seen[0])
        with self.assertRaises(ValueError):
            self.call("changed")
        self.assertEqual(len(self.http.paths), 1)

    def test_alias_needs_explicit_verified_revision(self):
        with patch.dict(os.environ, {"TESTMODEL_OPENAI_SERVED_MODEL": "deployment-alias",
                                     "TESTMODEL_OPENAI_API_KEY": "synthetic-loopback-key",
                                     "HTTP_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
            with self.assertRaisesRegex(ValueError, "對帳"):
                self.call("ok", "missing-revision")
            verified = self.call("separate-revision", "verified")
            self.assertEqual(verified["status"], "settled")
            self.assertEqual(verified["response"]["revision"], "r1")
            self.assertEqual(self.http.headers_seen[-1]["Authorization"], "Bearer synthetic-loopback-key")

    def test_concurrent_request_sent_once(self):
        self.http.release.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.call)
            self.assertTrue(self.http.received.wait(5))
            try:
                self.assertEqual(self.call()["status"], "dispatched")
                with self.assertRaises(ValueError):
                    self.store.cancel(request_id="fixture-run")
            finally:
                self.http.release.set()
            self.assertEqual(first.result()["status"], "settled")
        self.assertEqual(len(self.http.paths), 1)

    def test_bad_responses_hold_funds_and_are_never_reissued(self):
        for mode in ("offline", "redirect", "wrong", "excess"):
            with self.subTest(mode=mode):
                before = len(self.http.paths)
                with self.assertRaisesRegex(ValueError, "對帳"):
                    self.call(mode, mode)
                self.assertEqual(self.call(mode, mode)["status"], "dispatched")
                self.assertEqual(self.http.paths[before:], ["/v1/chat/completions"])

    def test_budget_and_provider_policy_before_dispatch(self):
        self.store.set_policy(per_request_usd="0.000001", monthly_usd="1", stopped=False)
        with self.assertRaises(ValueError):
            self.call()
        self.store.set_policy(per_request_usd="1", monthly_usd="1", stopped=False)
        for change in ({"price_in_usd": None}, {"verified": False}, {"enabled": False},
                       {"endpoint": "https://wrong.invalid/v1"}):
            self.store.upsert_service(**(self.service | change))
            with self.assertRaises(ValueError):
                self.call(rid=str(change))
        with self.assertRaises(ValueError):
            infer_once(self.store, request_id="other", prompt="sample", service_id="fireworks")
        self.assertEqual(self.http.paths, [])


if __name__ == "__main__":
    unittest.main()
