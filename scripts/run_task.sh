#!/usr/bin/env bash
# Run the G2 pick-and-lift task with the project virtualenv.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python tasks/pick_lift.py "$@"
