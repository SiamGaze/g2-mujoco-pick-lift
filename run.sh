#!/usr/bin/env bash
# One-click run.  Use --factory for the ESEnv-2k factory-room example.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ ! -x .venv/bin/g2-pick-lift ]]; then
  echo "Not installed yet. Run ./install.sh first." >&2
  exit 1
fi

if [[ "${1:-}" == "--factory" ]]; then
  shift
  set -- --scene model/scene_pick_factory.xml --out-dir results/factory_room "$@"
fi
exec .venv/bin/g2-pick-lift "$@"
