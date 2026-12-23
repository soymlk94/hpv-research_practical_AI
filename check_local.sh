#!/usr/bin/env bash
# Verify locally without changing the lab checkout or submitting to GitHub.
set -eu
cd "$(dirname "$0")"
if command -v uv >/dev/null 2>&1; then
    exec uv run --python 3.12 --extra dev python verify_project.py
fi
if command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -e '.[dev]'
    exec .venv/bin/python verify_project.py
fi
echo "Install uv or Python 3.12 first, then rerun bash check_local.sh." >&2
exit 1
