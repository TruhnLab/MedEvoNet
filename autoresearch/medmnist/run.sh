#!/usr/bin/env bash
# Self-activating wrapper so run.py always has torch / sklearn / medmnist, even
# when launched from a fresh shell (e.g. a Claude Code tool call).
# Usage: bash run.sh <tag>
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
# Activate the repository's uv venv if present; otherwise assume the current
# environment already provides the dependencies.
if [ -f "$ROOT/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
fi
exec python run.py "$@"
