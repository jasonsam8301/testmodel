"""Read-only evidence review for Testmodel 1.0. See release/README.md."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "training"))
from run import passes
from tinker_smoke import API_URL as TINKER_URL, MODEL as TINKER_MODEL, PROTOCOL as TINKER_PROTOCOL, RENDERER
from check_adapter import inspect_export

BASE_MODEL = "zai-org/GLM-5.3"
TARGET = "Testmodel 1.0"
DEPLOYMENT_ID = "testmodel-1.0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Bundle:
    def __init__(self, manifest, root):
        self.manifest = manifest
        self.root = root
        self.used = {}

    def file(self, name):
        if name not in self.manifest["artifacts"]:
            raise FileNotFoundError(name)
        artifact = self.manifest["artifacts"][name]
        path = (self.root / artifact["path"]).resolve()
        require(path.is_relative_to(self.root), "證據路徑超出資料包")
        if not path.is_file():
            raise FileNotFoundError(name)
        digest = file_hash(path)
        require(digest == artifact["sha256"], f"{name} SHA-256 不符")
        self.used[name] = {"path": str(path.relative_to(self.root)), "sha256": digest}
        return path

    def json(self, name):
        return json.loads(self.file(name).read_text())

    def rows(self, name):
        return [json.loads(line) for line in self.file(name).read_text().splitlines()]


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def amount(value, decimal_places):
    require(isinstance(value, str) and 0 < len(value) <= 64, "採樣價格格式錯誤")
    try:
        parsed = Decimal(value)
        require(parsed.is_finite() and 0 < parsed <= 1_000_000
                and parsed.as_tuple().exponent >= -decimal_places, "採樣價格或上限無效")
        return Fraction(parsed)
    except InvalidOperation as error:
        raise ValueError("採樣價格格式錯誤") from error


def native_sampler(start, row):
    require(start["endpoint"] == TINKER_URL and start["model"] == TINKER_MODEL, "Tinker 端點或型號不符")
    require(row["record"] == "sampler" and row["base_model"] in (BASE_MODEL, TINKER_MODEL)
            and row["model_path"] is None and row["renderer"] == RENDERER, "伺服端採樣模型／設定不符")
    require(all(isinstance(row[k], str) and row[k].strip()
                for k in ("sampler_id", "tinker_version", "cookbook_version")), "缺少原生採樣器或 SDK 識別")
    require(all(type(start[k]) is int and start[k] > 0 for k in
                ("planned", "max_input_tokens", "max_tokens", "max_calls"))
            and start["planned"] <= start["max_calls"], "採樣批次上限不符")
    in_price, out_price, cap = (amount(start[k], 12)
                                for k in ("input_usd_per_million", "output_usd_per_million", "budget_usd"))
    upper = start["planned"] * (start["max_input_tokens"] * in_price + start["max_tokens"] * out_price)
    require(upper <= cap * 1_000_000, "原生採樣紀錄的最壞估價超額")
    require(amount(start["worst_case_estimate_usd"], 18) == upper / 1_000_000,
            "原生採樣全批估價不符")
    return row["sampler_id"]


def validate_native_sequence(record, start, sampler_id):
    require(record["model"] == TINKER_MODEL and record["sampler_id"] == sampler_id, "逐題來源與採樣器不符")
    require(record["complete"] is True and record["parse_termination"] in ("stop_sequence", "eos")
            and record["stop_reason"] == "stop", "原生回應截斷或未能解析完整答案")
    require(not ({"response_id", "response_model", "http_status", "usage", "actual_usd", "vendor_charge_usd"}
                 & record.keys()), "原生採樣含未由 SDK 提供的 HTTP 或計費欄位")
    require(type(record["input_tokens"]) is int and 0 < record["input_tokens"] <= start["max_input_tokens"]
            and type(record["output_tokens"]) is int and 0 < record["output_tokens"] <= start["max_tokens"],
            "原生輸入／輸出 token 缺失或超額")
    estimate = (record["input_tokens"] * Fraction(start["input_usd_per_million"])
                + record["output_tokens"] * Fraction(start["output_usd_per_million"])) / 1_000_000
    require(amount(record["estimated_usd"], 18) == estimate, "逐題估價與原生用量不符")
    require(all(re.fullmatch(r"[0-9a-f]{64}", record[k]) for k in ("input_ids_sha256", "output_ids_sha256")),
            "原生 token 向量雜湊無效")


def upstream_id(record, protocol):
    # OpenAI-compatible services share one namespace for replay detection,
    # regardless of endpoint. Tinker native sequences have a separate namespace.
    if protocol == TINKER_PROTOCOL:
        require("response_id" not in record, "原生序列混入 HTTP 回應 ID")
        field = "sequence_id"
    else:
        require(protocol is None, "未知的推理紀錄協定")
        field = "response_id"
    value = record.get(field)
    require(isinstance(value, str) and value.strip(), f"缺少有效的供應商 {field}")
    return field, value.strip()


def generation(bundle, key, expected_model, previous_ids=()):
    allowed_ids = {expected_model}
    if expected_model == BASE_MODEL:
        allowed_ids.add(BASE_MODEL + ":peft:262144")
    tasks = bundle.json("smoke_tasks")
    rows = bundle.rows(key)
    require(len(rows) >= 3, "缺少逐題輸出")
    start, *trials, summary = rows
    require(start["record"] == "start" and summary["record"] == "summary", "缺少開頭或結尾")
    require(start["model"] in allowed_ids, "請求的模型 ID 不符")
    require(len({row["run_id"] for row in rows}) == 1, "一次紀錄混入多組 run_id")
    require(start["tasks_sha256"] == bundle.used["smoke_tasks"]["sha256"], "題集雜湊不符")
    native = "protocol" in start
    if native:
        require(start["protocol"] == TINKER_PROTOCOL and key == "base_inference" and expected_model == BASE_MODEL,
                "原生 Tinker 僅適用於基礎模型實際推理")
        require(len(trials) >= 2, "缺少原生採樣器或題目紀錄")
        sampler_id = native_sampler(start, trials.pop(0))
    require(len(trials) == len(tasks) == start["planned"] == summary["total"], "題數不一致")
    require(len({t["id"] for t in tasks}) == len(tasks), "題目 ID 重複")
    passed_count = 0
    request_ids = set(previous_ids)
    for record, task in zip(trials, tasks, strict=True):
        require(record["record"] == "task" and record["id"] == task["id"], "題目識別不符")
        if native:
            validate_native_sequence(record, start, sampler_id)
        else:
            require(record["model"] == start["model"] and record["response_model"] in allowed_ids,
                    "缺少指定模型的回應識別")
            require(record["http_status"] == 200 and positive(record["usage"]["total_tokens"]),
                    "缺少成功請求或用量")
        identifier = upstream_id(record, start.get("protocol"))
        require(identifier not in request_ids, "重複使用供應商回應 ID")
        request_ids.add(identifier)
        require(isinstance(record["content"], str) and record["content"].strip(), "缺少原始模型輸出")
        try:
            ok = passes(task["answer_kind"], json.loads(record["content"]))
        except ValueError:
            ok = False
        require(record["status"] == ("passed" if ok else "failed"), "逐題結果與原始答案重算不符")
        if native or "passed" in record:
            require(record["passed"] is ok, "逐題通過旗標與重算不符")
        passed_count += ok
    if native or "status" in summary:
        require(summary["status"] == ("passed" if passed_count == len(trials) else "failed"),
                "摘要判決與逐題結果不符")
    require(summary["passed"] == passed_count and summary["errors"] == 0
            and summary["failed"] == len(trials) - passed_count,
            "摘要與逐題結果不符")
    require(passed_count == len(tasks), f"冒煙題未通過：{passed_count}/{len(tasks)}")
    return f"{passed_count}/{len(trials)} 題獨立重算通過；run_id={start['run_id']}"


def learning_snapshot(bundle):
    info = bundle.json("candidate_manifest")
    rows = {}
    for group, artifact in (("train", "training_data"), ("holdout", "holdout_data")):
        rows[group] = bundle.rows(artifact)
        require(rows[group] and len(rows[group]) == info["counts"][group], "來源樣本數無法對應")
        require(bundle.used[artifact]["sha256"] == info["sha256"][group + ".jsonl"], "候選資料版本不符")
        for row in rows[group]:
            source = row["provenance"]
            require(source["source"] in info[group + "_sources"] and source["rights"].strip()
                    and re.fullmatch(r"[0-9a-f]{64}", source["sha256"]), "資料來源／授權紀錄不完整")
    for field in ("source", "sha256"):
        require({r["provenance"][field] for r in rows["train"]}.isdisjoint(
            r["provenance"][field] for r in rows["holdout"]), "訓練資料與保留資料有重疊")
    return f"訓練 {len(rows['train'])} 筆、獨立專案保留 {len(rows['holdout'])} 筆"


def training(bundle):
    job = bundle.json("training_receipt")
    data = bundle.rows("training_data")
    metrics = bundle.rows("training_metrics")
    require(job["model"] == BASE_MODEL and job["job_id"] and job["checkpoint_id"], "無基礎版本或作業識別")
    require(job["dataset_sha256"] == bundle.used["training_data"]["sha256"], "資料版本無法連結至作業")
    require(data and all(isinstance(row.get("messages"), list) for row in data), "訓練訊息缺失")
    require(any(m.get("job_id") == job["job_id"] and positive(m.get("step"))
                and type(m.get("loss")) in (int, float) and math.isfinite(m["loss"])
                for m in metrics), "無相同作業的實際訓練步數與 loss")
    require(positive(job["training_tokens"]), "缺少訓練用量")
    return f"作業 {job['job_id']}，checkpoint {job['checkpoint_id']}"


def adapter(bundle):
    weights = bundle.file("adapter_weights")
    config = bundle.file("adapter_config")
    require(weights.parent == config.parent and weights.name == "adapter_model.safetensors"
            and config.name == "adapter_config.json", "需要同目錄的原始 LoRA 權重與設定")
    metadata = {"files": {}}
    inspect_export(weights.parent, BASE_MODEL, metadata)
    job = bundle.json("training_receipt")
    revision = job["base_revision"]
    declared = metadata["declared_revision"]
    require(isinstance(revision, str) and revision.strip(), "訓練收據缺少底座修訂版")
    require(declared is None or declared == revision, "權重設定與訓練的底座修訂版不符")
    require(job["adapter_sha256"] == bundle.used["adapter_weights"]["sha256"], "作業與匯出權重雜湊不符")
    return f"配對 {metadata['paired_lora_modules']} 個 LoRA 層；已核對逐檔 SHA-256"


def reload_model(bundle):
    reload = bundle.json("reload_receipt")
    job = bundle.json("training_receipt")
    bundle.file("adapter_weights")
    require(reload["checkpoint_id"] == job["checkpoint_id"] and reload["adapter_sha256"]
            == job["adapter_sha256"] == bundle.used["adapter_weights"]["sha256"], "重載產物無法追溯至訓練")
    require(reload["base_revision"] and reload["base_revision"] == job["base_revision"], "底座版本無法對應")
    model = reload["served_model"]
    require(model == DEPLOYMENT_ID, f"重載端點應提供部署識別碼 {DEPLOYMENT_ID}")
    base_rows = bundle.rows("base_inference")
    reload_rows = bundle.rows("reload_inference")
    require({r["run_id"] for r in base_rows}.isdisjoint(r["run_id"] for r in reload_rows),
            "重複使用基礎模型的回應")
    start = base_rows[0]
    require(start["record"] == "start", "缺少基礎推理紀錄開頭")
    if "protocol" in start:
        require(start["protocol"] == TINKER_PROTOCOL, "未知的基礎推理紀錄協定")
        native_sampler(start, base_rows[1])
    base_ids = [upstream_id(row, start.get("protocol")) for row in base_rows if row["record"] == "task"]
    require(len(set(base_ids)) == len(base_ids), "重複使用供應商回應 ID")
    return generation(bundle, "reload_inference", model, previous_ids=base_ids)


def changed_text_files(patch):
    # --numstat parses Git's patch grammar and disables application of the patch.
    stats = subprocess.run(["git", "apply", "--numstat", "-z"], input=patch.read_bytes(),
                           cwd=patch.anchor, capture_output=True)
    require(stats.returncode == 0, "跨檔補丁無法解析")
    files = set()
    for entry in stats.stdout.split(b"\0"):
        if entry:
            added, removed, path = entry.split(b"\t", 2)
            if added.isdigit() and removed.isdigit() and int(added) + int(removed) > 0:
                files.add(path)
    return files


def passing_test_log(log):
    # Match runner summaries, including pytest -q and output with ANSI colors.
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    if re.search(r"^\s*FAILED(?:\s|$)|\b[1-9]\d* (?:failed|errors?)\b", log, re.M | re.I):
        return False
    for run in re.finditer(r"^Ran ([1-9]\d*) tests?\b[^\n]*\n\s*OK(?: *\(([^\n]*)\))?\s*$", log, re.M):
        not_passed = re.findall(r"(?:skipped|expected failures)=(\d+)", run[2] or "")
        if int(run[1]) > sum(map(int, not_passed)):
            return True
    return bool(re.search(r"^[=\s]*(?:\d+ [a-z]+, )*[1-9]\d* passed\b"
                          r"(?:, \d+ [a-z]+)*(?: in [\d.]+s(?: \([^)]+\))?)?[=\s]*$", log, re.M))


def trial_reward(trial):
    score = trial["verifier_result"]["rewards"]["reward"]
    require(type(score) in (int, float) and score in (0, 1), "任務 reward 應為 0 或 1")
    return score


def task_checksum(trial):
    digest = trial.get("task_checksum")
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest),
            "缺少有效的 Harbor 任務 SHA-256")
    return digest.lower()


def agent_patch(bundle):
    trial = bundle.json("agent_trial")
    model = bundle.json("reload_receipt")["served_model"]
    require(trial["task_name"] != "composer/zero-port", "公開冒煙題不可當作未見任務")
    require(trial["agent_info"]["name"] == "openhands-sdk", "非目標代理執行結果")
    require(trial["exception_info"] is None and trial["reward_valid"] is True
            and trial_reward(trial) == 1, "驗收執行未成功")
    task_checksum(trial)
    require(positive(trial["agent_result"]["n_output_tokens"]), "缺少真實代理用量")
    files = changed_text_files(bundle.file("agent_patch"))
    require(len(files) >= 2, "缺少跨檔補丁")
    trace = bundle.file("agent_trajectory").read_text()
    trajectory = json.loads(trace)
    require(model in trace and any(s.get("tool_calls") for s in trajectory["steps"]
                                   if s.get("source") == "agent"), "軌跡缺少模型與工具呼叫")
    log = bundle.file("agent_tests").read_text()
    require(passing_test_log(log), "缺少通過非零個測試的原始紀錄，或有失敗")
    return f"trial={trial['trial_name']}，補丁涉及 {len(files)} 個檔案"


def comparison(bundle):
    rows = bundle.rows("cursor_trials")
    own = bundle.json("agent_trial")
    digest = task_checksum(own)
    trial_reward(own)
    matches = [row for row in rows if row.get("agent_info", {}).get("name", "").lower().startswith("cursor")
               and task_checksum(row) == digest]
    require(matches, "沒有相同題目版本的 Cursor 原始 trial")
    for row in matches:
        require(row["exception_info"] is None and row["reward_valid"] is True
                and positive(row["agent_result"]["n_output_tokens"]), "Cursor 結果缺少有效測試或實際用量")
        trial_reward(row)
    return f"{len(matches)} 筆同題 Cursor 紀錄；單次對照不能推論整體領先"


CHECKS = {
    "授權資料、學習候選與保留集": learning_snapshot,
    "基礎模型實際推理": lambda b: generation(b, "base_inference", BASE_MODEL),
    "私有資料與微調": training,
    "公司轉接器權重": adapter,
    "獨立重載後生成": reload_model,
    "真實代理跨檔修正": agent_patch,
    "同題 Cursor 對照": comparison,
}


def review(manifest_path, root=ROOT):
    root = root.resolve()
    manifest_error = None
    try:
        manifest = json.loads(manifest_path.read_text())
        require(manifest["target"] == TARGET and isinstance(manifest["artifacts"], dict), "清單目標或格式無效")
    except FileNotFoundError:
        manifest = {"artifacts": {}}
    except (OSError, ValueError, KeyError, TypeError) as error:
        manifest = {"artifacts": {}}
        manifest_error = str(error)
    results = []
    for name, check in CHECKS.items():
        bundle = Bundle(manifest, root)
        try:
            detail = check(bundle)
            status = "已核對檔案"
        except FileNotFoundError as error:
            status, detail = "資料不足", f"缺少 {error}"
        except (OSError, ImportError, ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError) as error:
            status, detail = "核驗失敗", str(error)
        results.append({"項目": name, "狀態": status, "說明": detail, "已讀證據": bundle.used})

    all_present = all(r["狀態"] == "已核對檔案" for r in results) and manifest_error is None
    return {"版本": TARGET, "UTC": datetime.now(timezone.utc).isoformat(),
            "判決": "原始檔案一致，模型來源及未見題獨立複核待確認" if all_present else "未達標",
            "清單錯誤": manifest_error, "項目": results,
            "獨立複核": ["以實際服務作業、請求 ID 與帳單對帳，核對模型、耗用、費用和產物雜湊。",
                     "確認訓練資料獲授權、保留題未用於訓練，且模型獨立產生補丁與工具紀錄。",
                     "查驗重載程序使用匯出權重，清除舊快取後重新生成並獨立重跑隔離測試。",
                     "核算相同題集、費用與時間上限下的模型及 Cursor 結果；人工評閱行為與變更範圍。",
                     "核對繁體報告的每項能力、成功或失敗結果及其實際證據。"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "evidence" / "release-manifest.json")
    parser.add_argument("--evidence-root", type=Path, default=ROOT, help="Trusted artifact directory")
    args = parser.parse_args()
    result = review(args.manifest, args.evidence_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["判決"] == "未達標" else 2


if __name__ == "__main__":
    raise SystemExit(main())
