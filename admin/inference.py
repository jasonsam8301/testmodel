"""One budgeted chat completion against the operator's configured private endpoint."""
import hashlib
import json
import os
from decimal import Decimal, ROUND_CEILING
from .providers import compatible_base_url


SERVICE = "openai-compatible"


def endpoint_settings():
    try:
        url = compatible_base_url()
    except (KeyError, ValueError) as exc:
        raise ValueError("請在服務端配置有效且可驗證的私有推理端點。") from exc
    key = os.environ.get("TESTMODEL_OPENAI_API_KEY", "")
    model = os.environ.get("TESTMODEL_OPENAI_MODEL", "").strip()
    revision = os.environ.get("TESTMODEL_OPENAI_REVISION", "").strip()
    if not model or not revision:
        raise ValueError("請先在服務端固定模型及權重版本。")
    served = os.environ.get("TESTMODEL_OPENAI_SERVED_MODEL", "").strip() or f"{model}@{revision}"
    try:
        context = int(os.environ.get("TESTMODEL_OPENAI_CONTEXT_TOKENS", ""))
    except ValueError as exc:
        raise ValueError("請指定端點實際強制的上下文 token 上限。") from exc
    if context <= 1:
        raise ValueError("上下文上限須至少為 2。")
    return url, key, model, revision, served, context


def infer_once(store, *, request_id, prompt, max_output_tokens=256, service_id=SERVICE):
    """A retry of an already reserved request can inspect status but cannot dispatch again."""
    if service_id != SERVICE:
        raise ValueError("本入口只支援已配置的 openai-compatible 私有端點。")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 65536:
        raise ValueError("提示詞必須為有效文字，且不超過 65536 UTF-8 bytes。")
    url, key, model, revision, served, context = endpoint_settings()
    if type(max_output_tokens) is not int or not 0 < max_output_tokens < context:
        raise ValueError("輸出上限須為正整數，且小於服務端的上下文上限。")

    from openai import OpenAI, Omit
    import httpx

    digest_fields = [service_id, url, model, revision, served, prompt, max_output_tokens]
    digest = hashlib.sha256(json.dumps(digest_fields, ensure_ascii=False).encode()).hexdigest()
    def private_headers(request):
        # The SDK may load OPENAI_CUSTOM_HEADERS from another account in this process.
        allowed = {"host", "accept", "content-type", "content-length", "transfer-encoding", "user-agent"}
        for header in list(request.headers):
            if header.lower() not in allowed:
                del request.headers[header]
        if key:
            request.headers["Authorization"] = "Bearer " + key

    # Reserve the deployed endpoint's full input ceiling. A character estimate can underquote.
    http_client = httpx.Client(follow_redirects=False, trust_env=not url.startswith("http://"),
                               event_hooks={"request": [private_headers]})
    with OpenAI(base_url=url, api_key=lambda: key, timeout=60.0,
                max_retries=0, http_client=http_client) as client:
        record = store.reserve(request_id=request_id, capability="inference", model=model,
                               revision=revision, unit="million_tokens", input_qty=context,
                               output_qty=max_output_tokens, input_digest=digest,
                               service_ids=[SERVICE])
        if record["status"] != "reserved":
            return record
        if record["service_id"] != SERVICE or record["endpoint"].rstrip("/") != url:
            store.cancel(request_id=request_id)
            raise ValueError("已選報價與服務不符。")
        record = store.claim_dispatch(request_id=request_id)
        if not record["newly_dispatched"]:
            return record
        try:
            completion = client.chat.completions.create(
                model=served, messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=max_output_tokens, n=1, stream=False,
                extra_headers={} if key else {"Authorization": Omit()},
            )
            return settle_completion(store, request_id, record, completion,
                                     model, revision, served, context, max_output_tokens)
        except Exception as exc:
            # A remote response, timeout or broken connection may still have incurred charges.
            # Keep this row reserved. Its request_id prevents automatic re-dispatch.
            if isinstance(exc, UnverifiedCompletion):
                reason = str(exc)
            else:
                reason = "供應商請求或本機結算未能確認。"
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
