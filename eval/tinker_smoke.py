"""Run base-model smoke tasks on Tinker only when dispatch and a capped quote are explicit.

No options performs an offline plan. An actual run requires all of --dispatch,
--output, --budget-usd, --input-usd-per-million, --output-usd-per-million and
TINKER_API_KEY. Rates are caller-supplied ceilings for sampling with reasoning,
without cache discounts. Calculated amounts are estimates, not vendor charges.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

if __package__:
    from .check_tinker import MODEL
    from .run import load_tasks, passes
else:
    from check_tinker import MODEL
    from run import load_tasks, passes

BASE_MODEL = MODEL.split(":")[0]
API_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod"
PROTOCOL = "tinker-sample-v1"
RENDERER = "glm5_3_max_reasoning"


def utc():
    return datetime.now(timezone.utc).isoformat()


def token_hash(tokens):
    raw = json.dumps(tokens, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def estimate(args, input_tokens, output_tokens):
    """Decimal USD at the supplied rates; only used after the exact budget check."""
    return str((args.input_usd_per_million * input_tokens
                + args.output_usd_per_million * output_tokens) / Decimal(1_000_000))


def positive_price(value):
    try:
        amount = Decimal(value)
        if amount.is_finite() and 0 < amount <= 1_000_000 and amount.as_tuple().exponent >= -12:
            return amount
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("Provide a positive decimal price or ceiling (up to 12 decimal places)")


def sdk_setup():
    """Delayed imports and tokenizer loading. Never called on an offline plan."""
    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    if renderer_name != RENDERER:
        raise ValueError("Unexpected GLM renderer")
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(MODEL))
    service = tinker.ServiceClient(base_url=API_URL)
    sampler = service.create_sampling_client(base_model=MODEL).result()
    # SDK 0.41 has no public sampler-id getter. Use its assigned id to request
    # the authoritative sampler record via the public REST client.
    sampler_id = sampler._sampling_session_id
    info = service.create_rest_client().get_sampler(sampler_id).result()
    if not sampler_id or info.sampler_id != sampler_id:
        raise ValueError("Sampler identity mismatch")
    metadata = {"base_model": info.base_model, "model_path": info.model_path,
                "sampler_id": info.sampler_id, "renderer": renderer_name,
                "tinker_version": version("tinker"), "cookbook_version": version("tinker-cookbook")}

    def sample(prompt, limit):
        params = tinker.types.SamplingParams(max_tokens=limit, temperature=0,
                                             stop=renderer.get_stop_sequences())
        return sampler.sample(prompt=prompt, sampling_params=params, num_samples=1).result()

    def decode(tokens):
        message, termination = renderer.parse_response(tokens)
        # Some renderers return undecoded raw text (including reasoning) on a
        # malformed termination. Only publish a cleanly parsed assistant final.
        content = renderers.get_text_content(message) if termination.is_clean else ""
        return content, termination.value

    return metadata, renderer.build_generation_prompt, sample, decode


def execute(args, tasks, digest, output, setup=sdk_setup):
    run_id = str(uuid4())
    counts = Counter()
    seen = set()

    def emit(record, **fields):
        json.dump(dict(record=record, run_id=run_id, utc=utc(), **fields), output, ensure_ascii=False)
        output.write("\n")
        output.flush()

    emit("start", protocol=PROTOCOL, endpoint=API_URL, model=MODEL, planned=len(tasks),
         tasks_sha256=digest, max_tokens=args.max_output_tokens, max_input_tokens=args.max_input_tokens,
         max_calls=args.max_calls, budget_usd=str(args.budget_usd),
         worst_case_estimate_usd=estimate(args, len(tasks) * args.max_input_tokens,
                                          len(tasks) * args.max_output_tokens),
         input_usd_per_million=str(args.input_usd_per_million),
         output_usd_per_million=str(args.output_usd_per_million), temperature=0)
    current = None
    receipt = {}
    try:
        metadata, prepare, sample, decode = setup()
        if (metadata["base_model"] not in (MODEL, BASE_MODEL) or metadata["model_path"] is not None
                or not metadata["sampler_id"] or metadata["renderer"] != RENDERER):
            raise ValueError("Unexpected server sampler model, checkpoint or renderer")
        emit("sampler", **metadata)
        prompts = []
        for task in tasks:
            prompt = prepare([{"role": "system", "content": "只輸出一個 JSON 物件。"},
                              {"role": "user", "content": task["task"]}])
            ids = prompt.to_ints()
            if not 0 < len(ids) <= args.max_input_tokens:
                raise ValueError("Rendered input exceeds the authorized per-call bound")
            prompts.append((prompt, len(ids), token_hash(ids)))
        for task, (prompt, n_input, prompt_hash) in zip(tasks, prompts, strict=True):
            current = task["id"]
            start = monotonic()
            receipt = dict(model=MODEL, sampler_id=metadata["sampler_id"], input_tokens=n_input,
                           input_ids_sha256=prompt_hash)
            response = sample(prompt, args.max_output_tokens)
            if len(response.sequences) != 1:
                raise ValueError("Expected exactly one sample sequence")
            sequence = response.sequences[0]
            seq_id = sequence.sequence_id
            tokens = sequence.tokens
            receipt.update(sequence_id=seq_id, output_tokens=len(tokens), output_ids_sha256=token_hash(tokens),
                           stop_reason=sequence.stop_reason, estimated_usd=estimate(args, n_input, len(tokens)))
            if not isinstance(seq_id, str) or not seq_id.strip() or seq_id in seen:
                raise ValueError("Missing or reused native sequence id")
            if len(tokens) > args.max_output_tokens or sequence.stop_reason not in ("length", "stop"):
                raise ValueError("Unexpected output token count")
            seen.add(seq_id)
            receipt["parse_termination"] = "decoder_error"
            content, termination = decode(tokens) if tokens else ("", "empty_sequence")
            receipt["parse_termination"] = termination
            complete = (termination in ("stop_sequence", "eos") and sequence.stop_reason == "stop"
                        and isinstance(content, str) and bool(content.strip()))
            try:
                passed = complete and passes(task["answer_kind"], json.loads(content))
            except ValueError:
                passed = False
            status = "passed" if passed else "failed"
            counts[status] += 1
            emit("task", id=current, **receipt, content=content if complete else "",
                 complete=complete, seconds=round(monotonic()-start, 3), status=status, passed=passed)
            current = None
            receipt = {}
    except Exception as error:
        # Do not serialize SDK exception bodies, which can contain credentials or prompts.
        emit("error", id=current, **receipt, error_type=type(error).__name__)
        counts["error"] += 1
    total = counts["passed"] + counts["failed"]
    status = "error" if counts["error"] else "failed" if counts["failed"] else "passed"
    emit("summary", status=status, total=total, passed=counts["passed"],
         failed=counts["failed"], errors=counts["error"])
    return {"passed": 0, "failed": 1, "error": 2}[status]


def main(argv=None, setup=sdk_setup):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dispatch", action="store_true", help="Submit real, potentially billable samples")
    parser.add_argument("--tasks", type=Path, default=Path(__file__).with_name("tasks.json"))
    parser.add_argument("--output", type=Path, help="Evidence JSONL; must be a new private file")
    parser.add_argument("--budget-usd", type=positive_price)
    parser.add_argument("--input-usd-per-million", type=positive_price)
    parser.add_argument("--output-usd-per-million", type=positive_price)
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    args = parser.parse_args(argv)
    tasks, digest = load_tasks(args.tasks)
    if not 0 < len(tasks) <= args.max_calls or min(args.max_input_tokens, args.max_output_tokens) < 1:
        parser.error("Empty suite, excess calls or invalid token limits")
    if not args.dispatch:
        print(json.dumps({"mode": "offline-plan", "model": MODEL, "planned": len(tasks),
                          "calls_dispatched": 0, "tasks_sha256": digest}))
        return 0
    if not all([args.output, args.budget_usd, args.input_usd_per_million, args.output_usd_per_million]):
        parser.error("Dispatch requires --output, --budget-usd, and both per-million USD rates")
    upper = len(tasks) * (args.max_input_tokens * Fraction(args.input_usd_per_million)
                          + args.max_output_tokens * Fraction(args.output_usd_per_million)) / 1_000_000
    if upper > Fraction(args.budget_usd):
        parser.error("Worst-case charge at supplied rates exceeds the authorized batch ceiling")
    if not os.getenv("TINKER_API_KEY", "").strip():
        parser.error("TINKER_API_KEY missing; no requests dispatched")
    try:
        with open(args.output, "x", encoding="utf-8",
                  opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
            return execute(args, tasks, digest, output, setup)
    except OSError as error:
        parser.error(f"Evidence file unavailable ({type(error).__name__})")


if __name__ == "__main__":
    raise SystemExit(main())
