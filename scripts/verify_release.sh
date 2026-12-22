#!/bin/sh
# Run from an unpacked release or a clean checkout. No hosted model is used.
set -eu
cd "$(dirname "$0")/.."
unset DEEPSEEK_API_KEY LLM_API_KEY LLM_MODEL LLM_BASE_URL
export UV_NO_ENV_FILE=1
uv sync --locked
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pytest -q
for check in selfcheck recheck research audit assessment; do
    echo "Checking forcetrace.$check"
    .venv/bin/python -m "forcetrace.$check"
done
.venv/bin/python -m scripts.verify_refit
.venv/bin/python -m forcetrace.prepare
.venv/bin/python -m scripts.baselines
.venv/bin/python -m scripts.figures
.venv/bin/python -m forcetrace.workbench.prepare
