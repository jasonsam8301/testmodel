"""Run the synthetic two-file repair with Harbor's Docker OpenHands SDK adapter."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
PROFILE = Path(__file__).with_name("openhands.json")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    parser.add_argument("--harbor", default="harbor", help="Harbor 0.28.0 executable")
    parser.add_argument("--model", help="Exact model alias of the private endpoint")
    parser.add_argument("--endpoint", help="Private chat API base URL reachable inside Docker")
    parser.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    args = parser.parse_args()

    if args.action == "run" and not (args.model and args.endpoint and os.getenv("LLM_API_KEY")):
        parser.error("Live runs require --model, --endpoint and LLM_API_KEY")
    endpoint = args.endpoint or "http://example.invalid/v1"
    address = urlsplit(endpoint)
    if (not address.hostname or address.scheme not in ("https", "http")
            or address.username is not None or address.password is not None
            or address.query or address.fragment):
        parser.error("Pass a credential-free HTTP(S) base URL without query or fragment")
    model = args.model or "config-check"
    profile = json.loads(PROFILE.read_text())
    agent = profile["agents"][0]
    agent.update(model_name="openai/" + model, base_url=endpoint)
    job_name = "composer-" + uuid4().hex
    jobs_dir = args.jobs_dir.resolve()
    profile.update(job_name=job_name, jobs_dir=str(jobs_dir))

    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "job.json"
        config.write_text(json.dumps(profile))
        command = [args.harbor, "run", "-c", str(config)]
        if args.action == "check":
            command.append("--print-config")
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            loaded = json.loads(result.stdout)
            print(json.dumps({"status": "configuration_loaded", "agent": loaded["agents"][0]["name"],
                              "environment": loaded["environment"]["type"],
                              "task": loaded["tasks"][0]["path"],
                              "review_agent": "planned"}, ensure_ascii=False))
            return 0
        subprocess.run(command, cwd=ROOT, check=True)

    trial_files = list((jobs_dir / job_name).glob("*/result.json"))
    if len(trial_files) != 1:
        raise RuntimeError("Expected exactly one result in " + str(jobs_dir / job_name))
    trial_file = trial_files[0]
    trial = json.loads(trial_file.read_text())
    metrics = trial.get("agent_result") or {}
    reward = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    trajectory_path = trial_file.parent / "agent" / "trajectory.json"
    trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.is_file() else {}
    calls = sum(len(step.get("tool_calls") or []) for step in trajectory.get("steps", [])
                if step.get("source") == "agent")
    status = "failed"
    if reward == 1 and not trial.get("exception_info"):
        status = "passed" if calls else "missing_agent_evidence"
    print(json.dumps({"status": status, "model": model, "agent_tool_calls": calls,
                      "reward": reward, "input_tokens": metrics.get("n_input_tokens"),
                      "output_tokens": metrics.get("n_output_tokens"),
                      "trial_result": str(trial_file)}, ensure_ascii=False))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(run())
