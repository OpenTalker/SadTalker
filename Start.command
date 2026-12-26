#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export GRADIO_ANALYTICS_ENABLED=False
venv="${OPENTALKER_VENV:-.venv-py311}"
if [[ ! -x "$venv/bin/python" ]] || ! shasum -a 256 -c "$venv/.ready" >/dev/null 2>&1; then
    bash scripts/setup-py311.sh
fi
exec "$venv/bin/python" quickstart.py
