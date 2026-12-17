#!/usr/bin/env bash
# Configure, build and admit the constitutive native extension in the active environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
  '') ;;
  *) echo "usage: imppy/tools/build_constitutive.sh" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Only one build mode is accepted.' >&2; exit 2; }
exec "${PYTHON:-python3}" "$ROOT/imppy/tools/install_native.py" --domain constitutive \
  ${IMPY_BUILD_JOBS:+--jobs="$IMPY_BUILD_JOBS"} --threads "${IMPY_THREADS:-1}"
