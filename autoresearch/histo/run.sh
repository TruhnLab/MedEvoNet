#!/usr/bin/env bash
# Self-activating wrapper so run.py always has torch / sklearn, even when
# launched from a fresh shell (e.g. a Claude Code tool call).
# Usage: bash run.sh <tag>
#
# Point MEDEVONET_HISTO_FEATURES at your extracted UNI features first
# (see ../../histo/DATA.md).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
if [ -f "$ROOT/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
fi
exec python run.py "$@"
