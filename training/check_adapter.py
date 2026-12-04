"""Audit a single-file PEFT or Tinker LoRA export for Testmodel 1.0.

Run with the project's Python environment (safetensors is required):
    python training/check_adapter.py PATH_TO_EXPORT [--expected-base ORG/MODEL]

The two local fingerprints identify the inspected bytes. Authentication of their
origin, checkpoint reload, model output, and quality require separate evidence.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


def inspect_export(folder, expected_base, report):
    from safetensors import SafetensorError, safe_open

    config_file = folder / "adapter_config.json"
    weights_file = folder / "adapter_model.safetensors"
    for path in (config_file, weights_file):
        with path.open("rb") as stream:
            report["files"][path.name] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }

    config = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("peft_type", "LORA") != "LORA":
        raise ValueError("Expected a LoRA configuration")
    base = config.get("base_model_name_or_path")
    if expected_base and base != expected_base:
        raise ValueError("Declared base model is absent or differs from --expected-base")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if type(rank) is not int or rank < 1:
        raise ValueError("Expected a positive integer LoRA rank")
    if type(alpha) not in (float, int) or not math.isfinite(alpha):
        raise ValueError("Expected a finite numeric lora_alpha")

    rank_pattern = config.get("rank_pattern", {})
    if not isinstance(rank_pattern, dict):
        raise ValueError("Expected a rank_pattern mapping")
    overrides = []
    for name, value in rank_pattern.items():
        if type(value) is not int or value < 1:
            raise ValueError("Invalid rank_pattern value")
        overrides.append((re.compile(r"(?:.*\.)?(?:" + name + r")$"), value))

    try:
        archive = safe_open(weights_file, framework="numpy")
    except SafetensorError as error:
        raise ValueError(f"Invalid safetensors archive: {error}") from error
    with archive as weights:
        keys = set(weights.keys())
        a_modules = {k.removesuffix(".lora_A.weight") for k in keys if k.endswith(".lora_A.weight")}
        b_modules = {k.removesuffix(".lora_B.weight") for k in keys if k.endswith(".lora_B.weight")}
        if not a_modules or a_modules != b_modules:
            raise ValueError("Expected matched LoRA A and B weight tensors")
        targets = config.get("target_modules")
        if isinstance(targets, list) and targets:
            if not all(isinstance(target, str) and target.strip() for target in targets):
                raise ValueError("Invalid target_modules list")
            for name in a_modules:
                module = name.removeprefix("base_model.model.")
                if not any(module == target or module.endswith("." + target) for target in targets):
                    raise ValueError(f"LoRA tensor module is absent from target_modules: {name}")
        for name in sorted(a_modules):
            a = weights.get_slice(name + ".lora_A.weight")
            b = weights.get_slice(name + ".lora_B.weight")
            if not all(tensor.get_dtype().startswith(("F", "BF")) for tensor in (a, b)):
                raise ValueError(f"Expected floating-point LoRA tensors for {name}")
            shapes = [a.get_shape(), b.get_shape()]
            if any(len(shape) < 2 or min(shape) < 1 for shape in shapes):
                raise ValueError(f"Empty or non-matrix LoRA tensor for {name}")
            expected_rank = next((r for pattern, r in overrides if pattern.fullmatch(name)), rank)
            if shapes[0][-2] != expected_rank or shapes[1][-1] != expected_rank:
                raise ValueError(f"LoRA tensor dimensions disagree with configured rank for {name}")
        report.update(declared_base=base, declared_revision=config.get("revision"),
                      rank=rank, lora_alpha=alpha, tensor_count=len(keys),
                      paired_lora_modules=len(a_modules))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected-base", help="Require an exact declared base model identifier")
    args = parser.parse_args()
    report = {"utc": datetime.now(timezone.utc).isoformat(), "check": "local_lora_files",
              "files": {}, "base_model_reload": "unrun", "model_generation": "unrun"}
    try:
        inspect_export(args.folder, args.expected_base, report)
    except (OSError, ValueError, ImportError, re.error, OverflowError) as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}")
    else:
        report["status"] = "passed"
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
