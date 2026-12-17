#!/usr/bin/env bash
# Keep each MPI rank's data separate until all pytest sessions succeed.
set -euo pipefail

if [[ $1 == rank ]]; then
    rank=${OMPI_COMM_WORLD_RANK:?Open MPI rank missing}
    [[ ${OMPI_COMM_WORLD_SIZE:?} == 3 && $rank =~ ^[012]$ ]] || {
        echo "Coverage requires exactly three Open MPI ranks" >&2
        exit 1
    }
    export COVERAGE_FILE="$COVERAGE_FILE.$rank"
    shift
    exec "$PYTHON" -B -m coverage run "$@"
fi

makefile=$1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# Defer the percentage check until MPI has contributed. Any failed test
# still stops this command immediately.
export COVERAGE_FILE="$work/.coverage.serial"
"$PYTHON" -B -P -m pytest -n auto --cov --cov-report= --cov-fail-under=0
inputs=("$COVERAGE_FILE")
for target in check-install-mpi check-features-mpi check-lending; do
    export COVERAGE_FILE="$work/.coverage.$target"
    "$MAKE" -f "$makefile" "$target" MPI_PYTHON="bash $0 rank"
    inputs+=("$COVERAGE_FILE".{0,1,2})
done
for file in "${inputs[@]}"; do
    [[ -s $file ]] || { echo "Missing coverage data: $file" >&2; exit 1; }
done
export COVERAGE_FILE="$work/combined"
"$PYTHON" -B -m coverage combine "${inputs[@]}"
# Coverage leaves unreadable inputs behind and can still return success.
for file in "${inputs[@]}"; do
    [[ ! -e $file ]] || { echo "Uncombined coverage data: $file" >&2; exit 1; }
done
mv "$COVERAGE_FILE" .coverage
unset COVERAGE_FILE
"$PYTHON" -B -m coverage report --format=markdown \
    | tee -a "${COVERAGE_REPORT:-/dev/null}"
# Keep both package checks independent of their relative sizes.
printf 'IMPPY statement coverage (%%)  '
"$PYTHON" -B -m coverage report --include='imppy/*' --format=total
printf 'wound_composite statement coverage (%%)  '
"$PYTHON" -B -m coverage report --include='wound_composite/*' --fail-under=90 --format=total
