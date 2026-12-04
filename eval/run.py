"""Evaluate a local OpenAI-compatible endpoint on synthetic coding tasks."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def integers(values):
    return isinstance(values, list) and all(type(value) is int for value in values)


def passes(kind, answer):
    if not isinstance(answer, dict):
        return False
    expected = answer.get("expected")
    if kind == "port":
        return all(type(answer.get(key)) is int and answer[key] == 0
                   for key in ("value", "expected"))
    if kind == "slice":
        xs, n = answer.get("xs"), answer.get("n")
        return (isinstance(xs, list) and type(n) is int and n < 0 and expected == []
                and bool(xs[:n]))
    if kind == "range":
        a, b = answer.get("a"), answer.get("b")
        return (type(a) is int and type(b) is int and 0 <= b - a < 5
                and integers(expected) and expected == list(range(a, b + 1)))
    raise ValueError(f"Unknown task type {kind}")


def load_tasks(path):
    raw = path.read_bytes()
    tasks = json.loads(raw)
    if not isinstance(tasks, list):
        raise ValueError("Task file must contain an array")
    seen = set()
    for item in tasks:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"] or item["id"] in seen
                or not isinstance(item.get("task"), str) or not item["task"].strip()
                or item.get("answer_kind") not in ("port", "slice", "range")):
            raise ValueError("Invalid task or duplicate task ID")
        seen.add(item["id"])
    return tasks, hashlib.sha256(raw).hexdigest()


def evaluate(item, endpoint, model, expected_model):
    messages = [{"role": "system", "content": "只輸出一個 JSON 物件。"},
                {"role": "user", "content": item["task"]}]
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 384}
    request = Request(endpoint, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    record = {"id": item["id"], "model": model, "utc": datetime.now(timezone.utc).isoformat(),
              "response_model": None, "response_id": None, "content": None, "usage": None,
              "status": "error", "passed": False}
    start = monotonic()
    try:
        with urlopen(request, timeout=180) as response:
            record["http_status"] = response.status
            result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("Invalid response envelope")
        record.update(response_model=result.get("model"), response_id=result.get("id"),
                      usage=result.get("usage"))
        choice = result["choices"][0]
        record.update(content=choice["message"]["content"], finish_reason=choice.get("finish_reason"))
        if expected_model is not None and record["response_model"] != expected_model:
            record["reason"] = "unexpected_response_model"
        elif not isinstance(record["content"], str):
            record["reason"] = "missing_text_content"
        else:
            try:
                answer = json.loads(record["content"])
            except ValueError:
                record.update(status="failed", reason="invalid_answer_json")
            else:
                passed = passes(item["answer_kind"], answer)
                record.update(status="passed" if passed else "failed", passed=passed,
                              reason="valid_counterexample" if passed else "incorrect_counterexample")
    except HTTPError as error:
        record.update(http_status=error.code, reason="HTTPError")
        error.close()
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        record["reason"] = type(error).__name__
    record["seconds"] = round(monotonic() - start, 3)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model name requested on the endpoint")
    parser.add_argument("--expected-response-model", help="Require this model ID in the response")
    parser.add_argument("--port", type=int, default=8008, metavar="PORT")
    parser.add_argument("--tasks", type=Path, default=Path(__file__).with_name("tasks.json"))
    parser.add_argument("--output", type=Path, help="Write evidence JSONL to a new file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        tasks, digest = load_tasks(args.tasks)
        log = args.output.open("x", encoding="utf-8") if args.output else nullcontext(None)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    run_id = str(uuid4())
    endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    counts = Counter()
    with log as output:
        def emit(record):
            line = json.dumps(dict(run_id=run_id, **record), ensure_ascii=False)
            print(line, flush=True)
            if output is not None:
                print(line, file=output, flush=True)

        emit({"record": "start", "utc": datetime.now(timezone.utc).isoformat(), "model": args.model,
              "expected_response_model": args.expected_response_model, "endpoint": endpoint,
              "tasks_sha256": digest, "planned": len(tasks), "temperature": 0, "max_tokens": 384})
        for item in tasks:
            record = evaluate(item, endpoint, args.model, args.expected_response_model)
            counts[record["status"]] += 1
            emit({"record": "task", **record})

        if not tasks:
            status = "no_tests"
        elif counts["error"]:
            status = "error"
        elif counts["failed"]:
            status = "failed"
        else:
            status = "passed"
        emit({"record": "summary", "utc": datetime.now(timezone.utc).isoformat(), "status": status,
              "total": len(tasks), "passed": counts["passed"], "failed": counts["failed"],
              "errors": counts["error"]})
    print(f"{counts['passed']}/{len(tasks)}")
    return {"passed": 0, "failed": 1, "error": 2, "no_tests": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
