"""Read-only model catalog probes. All endpoints and credentials are server configuration."""
import ipaddress
import json
import os
import re
from contextlib import closing
from datetime import datetime, timezone
from itertools import islice
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

TINKER_MODEL = "zai-org/GLM-5.3:peft:262144"
SOURCES = {
    "tinker": ("Tinker", ("TINKER_API_KEY",)),
    "fireworks": ("Fireworks AI", ("FIREWORKS_API_KEY",)),
    "huggingface": ("Hugging Face Hub", ("HF_TOKEN",)),
    "openai-compatible": ("私有或企業 OpenAI 相容服務", ("TESTMODEL_OPENAI_BASE_URL",)),
    "aws-bedrock": ("AWS Bedrock", ("TESTMODEL_AWS_BEDROCK_REGION",)),
    "google-vertex": ("Google Vertex AI", ("TESTMODEL_VERTEX_PROJECT", "TESTMODEL_VERTEX_LOCATION")),
    "azure-openai": ("Azure OpenAI", ()),
}


def providers():
    """Return server-side configuration presence only, without network access."""
    return [{"id": key, "name": name,
             "configured": bool(names) and all(bool(os.environ.get(n)) for n in names)}
            for key, (name, names) in SOURCES.items()]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a provider credential to a URL suggested by a response.
        return None


def _read_json(url, headers):
    request = Request(url, headers={"Accept": "application/json", **headers})
    handlers = [_NoRedirect()]
    if urlsplit(url).scheme == "http":
        # Only the explicitly configured loopback service permits HTTP. Keep that
        # request on-device even if the process has a global HTTP proxy.
        handlers.append(ProxyHandler({}))
    with build_opener(*handlers).open(request, timeout=8) as response:
        data = response.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("oversized response")
    return json.loads(data)


def compatible_base_url():
    """Return the approved server-configured base URL without a trailing slash."""
    parsed = urlsplit(os.environ["TESTMODEL_OPENAI_BASE_URL"])
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.scheme not in ("http", "https")):
        raise ValueError("invalid endpoint")
    if parsed.scheme == "http" and parsed.hostname != "localhost":
        if not ipaddress.ip_address(parsed.hostname).is_loopback:
            raise ValueError("remote endpoint requires TLS")
    return parsed.geturl().rstrip("/")


def _ids(rows, field):
    if not isinstance(rows, list):
        raise ValueError("invalid catalog")
    ids = []
    for row in rows:
        value = row[field]
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise ValueError("invalid model identifier")
        ids.append(value)
    return ids


def _catalog(source):
    training = "unknown"
    if source == "tinker":
        data = _read_json("https://tinker.thinkingmachines.dev/services/tinker-prod/api/v1/get_server_capabilities",
                          {"X-API-Key": os.environ["TINKER_API_KEY"]})
        rows = data["supported_models"]
        models = _ids(rows, "model_name")
        target = next((r for r in rows if r["model_name"] == TINKER_MODEL), None)
        if target is None or target.get("trainable") is False:
            training = "unavailable"
        elif target.get("trainable") is True:
            training = "verified_capability"
        if TINKER_MODEL in models:
            models = [TINKER_MODEL, *(name for name in models if name != TINKER_MODEL)]
    elif source == "fireworks":
        account = os.environ.get("TESTMODEL_FIREWORKS_ACCOUNT_ID", "fireworks")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", account):
            raise ValueError("invalid fireworks account")
        data = _read_json(f"https://api.fireworks.ai/v1/accounts/{account}/models?pageSize=100",
                          {"Authorization": "Bearer " + os.environ["FIREWORKS_API_KEY"]})
        models = _ids(data["models"], "name")
    elif source == "huggingface":
        headers = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
        identity = _read_json("https://huggingface.co/api/whoami-v2", headers)
        if not isinstance(identity.get("name"), str) or not identity["name"]:
            raise ValueError("no account identity")
        models = _ids(_read_json("https://huggingface.co/api/models?author=zai-org&search=GLM-5.3&limit=100",
                                 headers), "id")
    elif source == "openai-compatible":
        url = compatible_base_url() + "/models"
        key = os.environ.get("TESTMODEL_OPENAI_API_KEY")
        models = _ids(_read_json(url, {"Authorization": "Bearer " + key} if key else {})["data"], "id")
    elif source == "aws-bedrock":
        import boto3
        from botocore.config import Config
        config = Config(connect_timeout=6, read_timeout=8, retries={"total_max_attempts": 1})
        with closing(boto3.client("bedrock", region_name=os.environ["TESTMODEL_AWS_BEDROCK_REGION"],
                                  config=config)) as client:
            models = _ids(client.list_foundation_models()["modelSummaries"], "modelId")
    elif source == "google-vertex":
        from google import genai
        with genai.Client(vertexai=True, project=os.environ["TESTMODEL_VERTEX_PROJECT"],
                          location=os.environ["TESTMODEL_VERTEX_LOCATION"],
                          http_options={"timeout": 8000}) as client:
            models = _ids([{"name": m.name} for m in islice(
                client.models.list(config={"page_size": 100, "query_base": True}), 100)], "name")
    else:
        raise ValueError("unknown provider")
    return models, training


def probe(provider_id: str) -> dict:
    """Read a catalog; never generate tokens, submit jobs, or echo credentials/errors."""
    result = {"provider": provider_id, "status": "unconfigured", "models": [],
              "training": "unknown", "detail": "", "checked_at": datetime.now(timezone.utc).isoformat()}
    if provider_id not in SOURCES:
        result.update(status="unsupported", detail="未知的服務代號。")
    elif provider_id == "azure-openai":
        result.update(status="unsupported", detail="Azure 原生部署目錄待接入 ARM 與 Microsoft Entra 身分。")
    elif not all(os.environ.get(n) for n in SOURCES[provider_id][1]):
        result["detail"] = "服務端尚未設定所需的連線或憑證。"
    else:
        try:
            ids, training = _catalog(provider_id)
            # A misconfigured service might echo its key in an ID. Never render it.
            secrets = [os.environ[n] for n in (
                "TINKER_API_KEY", "FIREWORKS_API_KEY", "HF_TOKEN", "TESTMODEL_OPENAI_API_KEY")
                if os.environ.get(n)]
            if any(secret in model for secret in secrets for model in ids):
                raise ValueError("unsafe model id")
            result.update(status="verified", models=ids[:100], training=training,
                          detail="目錄讀取成功，最多列出 100 項。實際推理與訓練需要各自驗收。")
        except HTTPError as error:
            result.update(status="error", detail=f"目錄請求收到 HTTP {error.code}。")
        except ImportError:
            result.update(status="error", detail="服務端缺少供應商 SDK。")
        except (TimeoutError, URLError):
            result.update(status="error", detail="連線或逾時錯誤。")
        except Exception:
            # SDK exceptions may include URLs, response body or headers.
            result.update(status="error", detail="連線設定、身分授權或回應格式未通過檢查。")
    return result
