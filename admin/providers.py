"""Read-only model catalog probes. All endpoints and credentials are server configuration."""
import asyncio
import ipaddress
import json
import os
import re
import shutil
from contextlib import closing
from datetime import datetime, timezone
from itertools import islice
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

TINKER_MODEL = "zai-org/GLM-5.3:peft:262144"
TINKER_API = "https://tinker.thinkingmachines.dev/services/tinker-prod"
TINKER_CATALOG_PATH = "/api/v1/get_server_capabilities"
SOURCES = {
    "tinker": ("Tinker", ("TINKER_API_KEY",)),
    "fireworks": ("Fireworks AI", ("FIREWORKS_API_KEY",)),
    "huggingface": ("Hugging Face Hub", ("HF_TOKEN",)),
    "openai-compatible": ("私有或企業 OpenAI 相容服務", ("TESTMODEL_OPENAI_BASE_URL",)),
    "aws-bedrock": ("AWS Bedrock", ("TESTMODEL_AWS_BEDROCK_REGION",)),
    "google-vertex": ("Google Vertex AI", ("TESTMODEL_VERTEX_PROJECT", "TESTMODEL_VERTEX_LOCATION")),
    "azure-openai": ("Azure OpenAI", ("AZURE_SUBSCRIPTION_ID", "TESTMODEL_AZURE_RESOURCE_GROUP",
                                     "TESTMODEL_AZURE_ACCOUNT")),
}


def _azure_identity():
    """Detect declared credentials only. A successful probe establishes actual access."""
    selected = os.environ.get("AZURE_TOKEN_CREDENTIALS", "").strip().lower()
    client_tenant = all(os.environ.get(n) for n in ("AZURE_TENANT_ID", "AZURE_CLIENT_ID"))
    if selected in ("", "prod", "environmentcredential") and client_tenant and (
        os.environ.get("AZURE_CLIENT_SECRET") or os.environ.get("AZURE_CLIENT_CERTIFICATE_PATH")
    ):
        return "environment"
    if selected in ("", "prod", "workloadidentitycredential") and client_tenant and (
        os.environ.get("AZURE_FEDERATED_TOKEN_FILE")
    ):
        return "workload_identity"
    if selected == "managedidentitycredential" or (
        selected in ("", "prod") and os.environ.get("IDENTITY_ENDPOINT")
    ):
        return "managed_identity"
    if selected == "azureclicredential" and shutil.which("az"):
        return "cli"
    return None


def _azure_scope():
    subscription, group, account = (os.environ.get(n, "") for n in SOURCES["azure-openai"][1])
    if (not re.fullmatch(r"[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", subscription)
            or not re.fullmatch(r"[\w.()\-]{1,90}", group) or group.endswith(".")
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,62}[A-Za-z0-9]", account)):
        return None
    return subscription, group, account


def _configured(source):
    if source == "azure-openai":
        return bool(_azure_scope() and _azure_identity())
    return all(os.environ.get(n) for n in SOURCES[source][1])


def providers():
    """Return server-side configuration presence only, without network access."""
    return [{"id": key, "name": name,
             "configured": _configured(key)} for key, (name, _) in SOURCES.items()]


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


async def _read_tinker_with_sdk(key):
    import httpx
    from tinker import APIStatusError
    from tinker._client import AsyncTinker
    from tinker.lib._auth_token_provider import AuthTokenProvider

    class EnvironmentBinding(AuthTokenProvider):
        async def get_token(self):
            # Managed cloud bindings can be opaque until the network proxy resolves them.
            return key

    try:
        async with httpx.AsyncClient(follow_redirects=False) as transport:
            async with AsyncTinker(base_url=TINKER_API, max_retries=0, timeout=8.0,
                                   http_client=transport, _auth=EnvironmentBinding()) as client:
                response = await client.get(TINKER_CATALOG_PATH, cast_to=httpx.Response)
                return response.json()
    except APIStatusError as exc:
        # Preserve HTTP status without exposing provider messages or organization details.
        raise HTTPError(TINKER_API + TINKER_CATALOG_PATH, exc.status_code,
                        "Tinker catalog request failed", None, None) from None


def _read_tinker_catalog():
    key = os.environ["TINKER_API_KEY"]
    try:
        return _read_json(TINKER_API + TINKER_CATALOG_PATH, {"X-API-Key": key})
    except HTTPError as exc:
        if exc.code != 403 or not exc.headers or not exc.headers.get("cf-ray"):
            raise
        exc.close()
        return asyncio.run(_read_tinker_with_sdk(key))


def compatible_base_url(url=None):
    """Return the approved server-configured base URL without a trailing slash."""
    parsed = urlsplit(os.environ["TESTMODEL_OPENAI_BASE_URL"] if url is None else url)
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


def _azure_deployments():
    from azure.core.pipeline.policies import BearerTokenCredentialPolicy, SansIOHTTPPolicy
    from azure.identity import AzureAuthorityHosts, DefaultAzureCredential
    from azure.mgmt.cognitiveservices import CognitiveServicesManagementClient

    subscription, group, account = _azure_scope()
    arm = "https://management.azure.com"
    path = (f"/subscriptions/{subscription}/resourceGroups/{group}/providers/"
            f"Microsoft.CognitiveServices/accounts/{account}/deployments")

    class AccountReadOnly(SansIOHTTPPolicy):
        def __init__(self):
            self.seen = set()

        def on_request(self, request):
            http = request.http_request
            url = urlsplit(http.url)
            if (http.method != "GET" or url.scheme != "https" or url.netloc != "management.azure.com"
                    or unquote(url.path) != path or url.fragment):
                raise ValueError("Unexpected ARM deployment catalog destination")
            if http.url in self.seen or len(self.seen) >= 100:
                raise ValueError("Invalid ARM pagination")
            self.seen.add(http.url)

    selected = _azure_identity()
    sources = ("environment", "workload_identity", "managed_identity", "cli", "developer_cli",
               "powershell", "shared_token_cache", "visual_studio_code", "interactive_browser", "broker")
    exclusions = {f"exclude_{source}_credential": source != selected for source in sources}
    with DefaultAzureCredential(authority=AzureAuthorityHosts.AZURE_PUBLIC_CLOUD, **exclusions) as cred:
        # The default ARM pipeline can register an unregistered resource provider. A
        # minimal read-only pipeline also validates pagination before attaching a token.
        policies = [AccountReadOnly(), BearerTokenCredentialPolicy(cred, arm + "/.default")]
        with CognitiveServicesManagementClient(cred, subscription, base_url=arm, policies=policies,
                                               connection_timeout=6, read_timeout=8) as client:
            items = islice(client.deployments.list(group, account), 100)
            return _ids([{"name": item.name} for item in items], "name")


def _availability(target, flag):
    if target is None or target.get(flag) is False:
        return "unavailable"
    return "verified_capability" if target.get(flag) is True else "unknown"


def _catalog(source):
    training = "unknown"
    sampling = None
    if source == "tinker":
        data = _read_tinker_catalog()
        rows = data["supported_models"]
        models = _ids(rows, "model_name")
        target = next((r for r in rows if r["model_name"] == TINKER_MODEL), None)
        training = _availability(target, "trainable")
        sampling = _availability(target, "sampleable")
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
    elif source == "azure-openai":
        models = _azure_deployments()
    else:
        raise ValueError("unknown provider")
    return models, training, sampling


def probe(provider_id: str) -> dict:
    """Read a catalog; never generate tokens, submit jobs, or echo credentials/errors."""
    result = {"provider": provider_id, "status": "unconfigured", "models": [],
              "training": "unknown", "detail": "", "checked_at": datetime.now(timezone.utc).isoformat()}
    if provider_id not in SOURCES:
        result.update(status="unsupported", detail="未知的服務代號。")
    elif not _configured(provider_id):
        result["detail"] = "服務端尚未設定所需的連線或憑證。"
    else:
        try:
            ids, training, sampling = _catalog(provider_id)
            # A misconfigured service might echo its key in an ID. Never render it.
            secrets = [os.environ[n] for n in (
                "TINKER_API_KEY", "FIREWORKS_API_KEY", "HF_TOKEN", "TESTMODEL_OPENAI_API_KEY",
                "AZURE_CLIENT_SECRET", "AZURE_CLIENT_CERTIFICATE_PASSWORD")
                if os.environ.get(n)]
            if any(secret in model for secret in secrets for model in ids):
                raise ValueError("unsafe model id")
            result.update(status="verified", models=ids[:100], training=training,
                          detail=("ARM 讀取部署清單成功，最多列出 100 個部署名稱。推理與訓練待另驗。"
                                  if provider_id == "azure-openai" else
                                  "目錄讀取成功，最多列出 100 項。實際推理與訓練需要各自驗收。"))
            if sampling is not None:
                result["sampling"] = sampling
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
