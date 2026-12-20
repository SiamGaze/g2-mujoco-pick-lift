#!/usr/bin/env bash
# Interactive MuJoCo viewer for the G2 pick scene (macOS needs mjpython).
#
# The project venv uses a uv-managed Python.  mjpython's embedded app needs
# libpython3.12.dylib on the loader path, so derive LIBDIR from sysconfig.
set -euo pipefail
cd "$(dirname "$0")/.."

LIBDIR="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
if [[ "$(uname -s)" == "Darwin" ]]; then
  export DYLD_LIBRARY_PATH="$LIBDIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
  exec .venv/bin/mjpython -m mujoco.viewer --mjcf=model/scene_pick.xml
else
  exec .venv/bin/python -m mujoco.viewer --mjcf=model/scene_pick.xml
fi
