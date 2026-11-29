#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ARCHS="${CUDA_ARCHS:-sm_121}"
CUDAD3_ARCHS="$ARCHS" bash d3/build.sh &
d3_pid=$!
CUDAD4_ARCHS="$ARCHS" bash d4/build.sh &
d4_pid=$!

build_status=0
wait "$d3_pid" || build_status=$?
wait "$d4_pid" || build_status=$?
exit "$build_status"
