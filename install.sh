#!/usr/bin/env bash
# One-click install: create/reuse .venv and install the project in editable mode.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ ! -x .venv/bin/python ]]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating .venv with Python 3.12 (uv)..."
    uv venv --python 3.12 .venv
  else
    PYTHON=""
    for candidate in python3.12; do
      if command -v "$candidate" >/dev/null 2>&1; then PYTHON="$candidate"; break; fi
    done
    if [[ -z "$PYTHON" ]]; then
      echo "Python 3.12 not found. Install Python 3.12 or uv, then retry." >&2
      exit 1
    fi
    echo "Creating .venv with $PYTHON..."
    "$PYTHON" -m venv .venv
  fi
fi

PY=".venv/bin/python"
"$PY" - <<'PY'
import sys
if not (3, 12) <= sys.version_info[:2] < (3, 13):
    sys.exit(f"Python 3.12 required, found {sys.version.split()[0]}. Remove .venv or install Python 3.12.")
PY

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" -e .
else
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m ensurepip --upgrade
  fi
  "$PY" -m pip install -e .
fi

echo
echo "Installed. Run:"
echo "  ./run.sh            # original table scene"
echo "  ./run.sh --factory  # factory-room example shown in README"
