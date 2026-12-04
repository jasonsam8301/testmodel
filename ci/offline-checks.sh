#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1

python3 -m unittest -v admin.test_store admin.test_providers learning.candidate_test eval.test_runner
python3 release/test_verify.py
