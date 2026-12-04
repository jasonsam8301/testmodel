"""Offline regression checks. All model responses in this module are synthetic."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

RUNNER = Path(__file__).with_name("run.py")


@contextmanager
def synthetic_endpoint(replies):
    pending = iter(replies)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] != "fixture":
                self.send_error(400)
                return
            status, reply = next(pending)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def reply(content, model="fixture"):
    return 200, {"id": "fixture-id", "model": model,
                 "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                 "usage": {"total_tokens": 37}}


class RunnerTests(unittest.TestCase):
    def run_fixture(self, replies, *args):
        with TemporaryDirectory() as directory, synthetic_endpoint(replies) as port:
            output = Path(directory, "evidence.jsonl")
            result = subprocess.run([sys.executable, str(RUNNER), "--model", "fixture",
                                     "--port", str(port), "--output", str(output), *args],
                                    capture_output=True, text=True, timeout=15)
            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len({r["run_id"] for r in records}), 1)
            self.assertEqual(records[0]["record"], "start")
            self.assertEqual(records[-1]["record"], "summary")
            self.assertEqual([json.loads(line) for line in result.stdout.splitlines()[:-1]], records)
            return result.returncode, records

    def test_pass_and_record_content_timing_model_usage(self):
        code, records = self.run_fixture([
            reply('{"xs":["a","b"],"n":-1,"expected":[]}'),
            reply('{"value":0,"expected":0}'),
            reply('{"a":2,"b":3,"expected":[2,3]}'),
        ], "--expected-response-model", "fixture")
        self.assertEqual(code, 0)
        self.assertEqual(records[-1]["passed"], 3)
        for record in records[1:-1]:
            self.assertTrue(record["content"])
            self.assertTrue(record["utc"])
            self.assertGreaterEqual(record["seconds"], 0)
            self.assertEqual(record["response_model"], "fixture")
            self.assertEqual(record["usage"]["total_tokens"], 37)

    def test_wrong_answers_and_invalid_json_are_failures(self):
        code, records = self.run_fixture([reply("wrong"), reply("{}"), reply("null")])
        self.assertEqual(code, 1)
        self.assertEqual(records[-1]["failed"], 3)
        self.assertEqual(records[1]["reason"], "invalid_answer_json")

    def test_http_bad_envelope_and_wrong_model_are_errors(self):
        code, records = self.run_fixture([(503, {}), (200, {"choices": []}),
                                          reply("{}", model="different")],
                                         "--expected-response-model", "fixture")
        self.assertEqual(code, 2)
        self.assertEqual(records[-1]["errors"], 3)
        self.assertEqual(records[1]["http_status"], 503)
        self.assertEqual(records[3]["reason"], "unexpected_response_model")

    def test_empty_suite_does_not_pass(self):
        with TemporaryDirectory() as directory:
            tasks = Path(directory, "tasks.json")
            tasks.write_text("[]")
            code, records = self.run_fixture([], "--tasks", str(tasks))
        self.assertEqual(code, 2)
        self.assertEqual(records[-1]["status"], "no_tests")


if __name__ == "__main__":
    unittest.main(verbosity=2)
