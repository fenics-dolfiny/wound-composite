#!/usr/bin/env bash
# Configure, build and admit the regncontrol native extension in the active environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
  '') ;;
  *) echo "usage: imppy/tools/build_regncontrol.sh" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Only one build mode is accepted.' >&2; exit 2; }
exec "${PYTHON:-python3}" "$ROOT/imppy/tools/install_native.py" --domain regncontrol \
  ${IMPY_BUILD_JOBS:+--jobs="$IMPY_BUILD_JOBS"} --threads "${IMPY_THREADS:-1}"
