import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from admin import providers as api


class ProviderTests(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    @patch.object(api, "_read_json", side_effect=AssertionError("unexpected network"))
    def test_catalog_is_offline_until_configured(self, network):
        self.assertEqual(len(api.providers()), 7)
        self.assertTrue(all(not s["configured"] for s in api.providers()))
        for provider_id in api.SOURCES:
            status = api.probe(provider_id)["status"]
            self.assertIn(status, ("unconfigured", "unsupported"))
        self.assertEqual(api.probe("https://example.org/")["status"], "unsupported")
        network.assert_not_called()

    @patch.object(api, "_read_json")
    def test_tinker_separates_training_capability(self, read):
        os.environ["TINKER_API_KEY"] = "test-only-credential"
        row = {"model_name": api.TINKER_MODEL}
        read.return_value = {"supported_models": [row]}
        for field, expected in [(True, "verified_capability"), (False, "unavailable"),
                                (None, "unknown")]:
            row["trainable"] = field
            result = api.probe("tinker")
            self.assertEqual(result["training"], expected)
            self.assertEqual(result["models"], [api.TINKER_MODEL])
        self.assertEqual(read.call_args.args[1], {"X-API-Key": "test-only-credential"})
        self.assertNotIn("test-only-credential", json.dumps(result))

    @patch.object(api, "_read_json")
    def test_hub_auth_and_model_listing(self, read):
        os.environ["HF_TOKEN"] = "test-only-credential"
        read.side_effect = [{"name": "private-identity"}, [{"id": "zai-org/GLM-5.3"}]]
        result = api.probe("huggingface")
        self.assertEqual(result["models"], ["zai-org/GLM-5.3"])
        self.assertNotIn("private-identity", json.dumps(result))
        self.assertEqual(result["training"], "unknown")

    @patch.object(api, "_read_json")
    def test_fireworks_never_echoes_errors(self, read):
        os.environ["FIREWORKS_API_KEY"] = "test-only-credential"
        read.side_effect = HTTPError("https://x.invalid/", 401, "test-only-credential",
                                     None, None)
        self.assertIn("401", api.probe("fireworks")["detail"])
        self.assertNotIn("test-only-credential", json.dumps(api.probe("fireworks")))
        read.side_effect = None
        read.return_value = {"models": [{"name": "accounts/fireworks/models/sample"}]}
        self.assertEqual(api.probe("fireworks")["status"], "verified")
        read.return_value = {"models": [{"name": "test-only-credential"}]}
        self.assertEqual(api.probe("fireworks")["status"], "error")
        read.return_value = {"unexpected": "shape"}
        self.assertEqual(api.probe("fireworks")["status"], "error")

    @unittest.skipUnless(find_spec("boto3"), "optional AWS SDK")
    def test_bedrock_official_request_and_response(self):
        import boto3
        from botocore.stub import Stubber
        os.environ["TESTMODEL_AWS_BEDROCK_REGION"] = "us-east-1"
        client = boto3.client("bedrock", region_name="us-east-1",
                              aws_access_key_id="test", aws_secret_access_key="test")
        model = {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/test-model",
                 "modelId": "test-model"}
        with Stubber(client) as stub, patch("boto3.client", return_value=client):
            stub.add_response("list_foundation_models", {"modelSummaries": [model]}, {})
            result = api.probe("aws-bedrock")
            self.assertEqual(result["models"], ["test-model"])
            self.assertEqual(result["training"], "unknown")
            stub.assert_no_pending_responses()

    def test_vertex_sdk_list_signature(self):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            self.skipTest("optional Google Gen AI SDK")
        os.environ.update(TESTMODEL_VERTEX_PROJECT="test-project",
                          TESTMODEL_VERTEX_LOCATION="us-central1")
        with patch.object(genai, "Client", autospec=True) as client:
            instance = MagicMock()
            client.return_value.__enter__.return_value = instance
            instance.models.list.return_value = [types.Model(name="publishers/google/models/example")]
            result = api.probe("google-vertex")
            self.assertEqual(result["models"], ["publishers/google/models/example"])
            kwargs = instance.models.list.call_args.kwargs["config"]
            self.assertTrue(types.ListModelsConfig(**kwargs).query_base)

    def test_real_local_catalog_and_redirect_rejection(self):
        paths = []
        auth_headers = []
        os.environ["TESTMODEL_OPENAI_API_KEY"] = "local-fake-credential"
        os.environ["http_proxy"] = "http://127.0.0.1:1"
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                auth_headers.append(self.headers.get("Authorization"))
                if self.path == "/redirect/models":
                    self.send_response(302)
                    self.send_header("Location", "/must-not-receive")
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"fixture-model"}]}')

            def log_message(self, *_):
                pass
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path, expected in [("v1", "verified"), ("redirect", "error")]:
                    os.environ["TESTMODEL_OPENAI_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/{path}"
                    self.assertEqual(api.probe("openai-compatible")["status"], expected)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(paths, ["/v1/models", "/redirect/models"])
        self.assertEqual(auth_headers, ["Bearer local-fake-credential"] * 2)

    @patch.object(api, "_read_json")
    def test_reject_insecure_or_embedded_credentials(self, read):
        for url in ("http://external.invalid", "https://login:pass@x.test",
                    "https://x.test/?token=secret", "file:///var/file"):
            os.environ["TESTMODEL_OPENAI_BASE_URL"] = url
            self.assertEqual(api.probe("openai-compatible")["status"], "error")
        read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
