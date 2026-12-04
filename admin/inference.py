"""One budgeted chat completion against the operator's configured private endpoint."""
import hashlib
import json
import os
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from .providers import compatible_base_url


SERVICE = "openai-compatible"


def dispatch_endpoints():
    """Read operator-owned configuration only. Credentials stay in their environment bindings."""
    path = os.environ.get("TESTMODEL_ENDPOINTS_FILE")
    if path:
        try:
            rows = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("無法讀取服務端點設定檔。") from exc
        if not isinstance(rows, list):
            raise ValueError("服務端點設定檔必須是 JSON 陣列。")
    else:
        rows = []
    if os.getenv("TESTMODEL_OPENAI_BASE_URL"):
        rows.append(dict(service_id=SERVICE, base_url=os.environ["TESTMODEL_OPENAI_BASE_URL"],
                         model=os.getenv("TESTMODEL_OPENAI_MODEL"), revision=os.getenv("TESTMODEL_OPENAI_REVISION"),
                         context_tokens=os.getenv("TESTMODEL_OPENAI_CONTEXT_TOKENS"),
                         served_model=os.getenv("TESTMODEL_OPENAI_SERVED_MODEL"),
                         api_key_env="TESTMODEL_OPENAI_API_KEY" if os.getenv("TESTMODEL_OPENAI_API_KEY") else None))
    endpoints = {}
    fields = {"service_id", "base_url", "api_key_env", "model", "revision", "context_tokens", "served_model"}
    for row in rows:
        if not isinstance(row, dict) or row.keys() - fields:
            raise ValueError("服務項目含有未知欄位；金鑰請使用環境變數名稱。")
        for name in ("service_id", "base_url", "model", "revision"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError("請填寫服務 ID、模型、版本與端點網址。")
        sid = row["service_id"]
        if sid == "auto" or sid in endpoints:
            raise ValueError("服務 ID 重複或使用保留名稱 auto。")
        binding = row.get("api_key_env")
        if binding is not None and (not isinstance(binding, str) or not binding.isidentifier()):
            raise ValueError("金鑰欄位須為環境變數名稱。")
        try:
            url = compatible_base_url(row["base_url"])
            context = int(str(row["context_tokens"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("請檢查端點 URL 與實際上下文上限。") from exc
        if context <= 1:
            raise ValueError("端點上下文上限須至少為 2。")
        served = row.get("served_model") or f"{row['model']}@{row['revision']}"
        if not isinstance(served, str) or not served.strip():
            raise ValueError("部署別名必須為非空文字。")
        endpoints[sid] = {**row, "context_tokens": context, "base_url": url, "served_model": served}
    return endpoints


def _client(endpoint):
    from openai import OpenAI
    import httpx

    url = endpoint["base_url"]
    binding = endpoint.get("api_key_env")
    key = os.getenv(binding, "") if binding else ""
    if binding and not key:
        raise ValueError("推理金鑰尚未注入服務進程。")

    def private_headers(request):
        # Foreign SDK environment defaults (e.g. OPENAI_CUSTOM_HEADERS) are not shared between providers.
        allowed = {"host", "accept", "content-type", "content-length", "transfer-encoding", "user-agent"}
        for header in list(request.headers):
            if header.lower() not in allowed:
                del request.headers[header]
        if key:
            request.headers["Authorization"] = "Bearer " + key

    transport = httpx.Client(follow_redirects=False, trust_env=not url.startswith("http://"),
                             event_hooks={"request": [private_headers]})
    return OpenAI(base_url=url, api_key=lambda: key, timeout=60.0,
                  max_retries=0, http_client=transport)


def infer_once(store, *, request_id, prompt, max_output_tokens=256, service_id="auto",
               model=None, revision=None, suite_id=None, min_success_pct=None, optimization="estimated_cost"):
    """Route and dispatch one request, or return the ledger record for an existing attempt."""
    from openai import Omit

    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 65536:
        raise ValueError("提示詞必須為有效文字，且不超過 65536 UTF-8 bytes。")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("輸出 token 上限須為正整數。")
    if min_success_pct is not None and not (isinstance(suite_id, str) and suite_id.strip()):
        raise ValueError("依成功率篩選端點時，請指定共同評測套件。")
    model = model or os.getenv("TESTMODEL_OPENAI_MODEL")
    revision = revision or os.getenv("TESTMODEL_OPENAI_REVISION")
    if not model or not revision:
        raise ValueError("請指定確切模型與版本，或在服務端設定預設值。")
    fingerprint = [service_id, model, revision, prompt, max_output_tokens, suite_id, min_success_pct, optimization]
    digest = hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False).encode()).hexdigest()
    existing = store.get_request(request_id=request_id)
    if existing:
        expected = {"input_digest": digest, "model": model, "revision": revision,
                    "capability": "inference", "unit": "million_tokens", "output_qty": str(max_output_tokens)}
        if any(existing.get(key) != value for key, value in expected.items()):
            raise ValueError("相同請求 ID 的內容或路由條件已變更。")
        if existing["status"] != "reserved":
            return existing
    configured = dispatch_endpoints()
    declared_urls = {row["id"]: row["endpoint"].rstrip("/") for row in store.snapshot()["services"]}
    candidates = {sid: row for sid, row in configured.items()
                  if service_id in ("auto", sid) and row["model"] == model and row["revision"] == revision
                  and max_output_tokens < row["context_tokens"]
                  and declared_urls.get(sid) == row["base_url"]
                  and (not row.get("api_key_env") or os.getenv(row["api_key_env"]))}
    if not candidates:
        raise ValueError("沒有同時符合部署設定、金鑰、模型版本與端點網址的可派送服務。")

    # One conservative input bound gives candidate quotes a common quantity.
    context_bound = max(row["context_tokens"] for row in candidates.values())
    record = store.reserve(request_id=request_id, capability="inference", model=model, revision=revision,
                           unit="million_tokens", input_qty=context_bound, output_qty=max_output_tokens,
                           input_digest=digest, service_ids=sorted(candidates), suite_id=suite_id,
                           min_success_pct=min_success_pct, optimization=optimization)
    if record["status"] != "reserved":
        return record
    endpoint = candidates[record["service_id"]]
    if record["endpoint"].rstrip("/") != endpoint["base_url"]:
        store.cancel(request_id=request_id)
        raise ValueError("已選報價與部署不符。")
    served = endpoint["served_model"]
    with _client(endpoint) as client:
        record = store.claim_dispatch(request_id=request_id)
        if not record["newly_dispatched"]:
            return record
        try:
            result = client.chat.completions.create(
                model=served, messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=max_output_tokens, n=1, stream=False,
                extra_headers={} if endpoint.get("api_key_env") else {"Authorization": Omit()},
            )
            return settle_completion(store, request_id, record, result, model, revision,
                                     served, endpoint["context_tokens"], max_output_tokens)
        except Exception as exc:
            # Even a broken connection can have incurred charges. Never automatically retry.
            reason = str(exc) if isinstance(exc, UnverifiedCompletion) else "供應商請求或本機結算未能確認。"
            raise ValueError(f"{reason} 預留保留至對帳；重試相同 request_id 不會重新派送。") from None


class UnverifiedCompletion(ValueError):
    """Response evidence was insufficient for automatic settlement."""


def settle_completion(store, request_id, record, result, model, revision, served, context, maximum):
    reported_revision = getattr(result, "model_revision", None)
    pinned_alias = served == f"{model}@{revision}"
    revision_matches = reported_revision == revision or (reported_revision is None and pinned_alias)
    if result.model != served or not revision_matches:
        raise UnverifiedCompletion("回應的部署別名或模型版本與設定不符。")
    usage = result.usage
    if usage is None or not result.id or not result.choices or len(result.choices) != 1:
        raise UnverifiedCompletion("供應商回應缺少識別碼、用量或唯一回答。")
    inp, out = usage.prompt_tokens, usage.completion_tokens
    if (type(inp) is not int or type(out) is not int or not 1 <= inp <= context
            or not 0 <= out <= maximum or inp + out > context or usage.total_tokens != inp + out):
        raise UnverifiedCompletion("供應商回報用量不符或超過預留範圍。")
    choice = result.choices[0]
    answer = choice.message.content
    if not isinstance(answer, str):
        raise UnverifiedCompletion("此文字推理入口收到缺少文字的回應。")
    encoded = answer.encode()
    limit = 16 * 1024
    response = {"provider_request_id": result.id, "model": model, "revision": revision,
                "served_model": result.model, "finish_reason": choice.finish_reason,
                "prompt_tokens": inp, "completion_tokens": out,
                "content": encoded[:limit].decode(errors="ignore"),
                "content_truncated": len(encoded) > limit,
                "content_sha256": hashlib.sha256(encoded).hexdigest()}
    actual = (Decimal(str(record["price_in_usd"])) * inp
              + Decimal(str(record["price_out_usd"])) * out) / 1_000_000
    billed = actual.quantize(Decimal("0.000001"), rounding=ROUND_CEILING)
    return store.settle(request_id=request_id, actual_usd=str(billed), response=response)
