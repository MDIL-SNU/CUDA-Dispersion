#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${CUDAD3_ARCH:-sm_121}"; NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ARCHS="${CUDAD3_ARCHS:-$ARCH}"
GENCODE=""; LAST=""
for a in $ARCHS; do c="${a#sm_}"; GENCODE="$GENCODE -gencode=arch=compute_${c},code=${a}"; LAST="$c"; done
GENCODE="$GENCODE -gencode=arch=compute_${LAST},code=compute_${LAST}"
FMAD="${CUDAD3_FMAD:-true}"
OUT="${CUDAD3_OUT:-python/cuda_d3/libcudad3.so}"
NCCL=""
if [ "${CUDAD3_NCCL:-auto}" != 0 ]; then
  NH="${NCCL_HOME:-$(python3 -c 'import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])' 2>/dev/null || true)}"
  LIB=$(ls "$NH"/lib/libnccl.so "$NH"/lib/libnccl.so.* 2>/dev/null | head -1 || true)
  if [ -n "$NH" ] && [ -f "$NH/include/nccl.h" ] && [ -n "$LIB" ]; then
    NCCL="-DCUDAD3_NCCL -I$NH/include -Xlinker $LIB -Xlinker -rpath=$NH/lib"
  elif [ "${CUDAD3_NCCL:-auto}" = 1 ]; then
    echo "CUDAD3_NCCL=1: no include/nccl.h and lib/libnccl.so* under NCCL_HOME=$NH" >&2 && exit 1
  fi
fi
mkdir -p "$(dirname "$OUT")"
# Hide the shared ATM symbols to avoid interposition by libcudad4.so.
ATMO="$(dirname "$OUT")/.atm_$$.o"
"$NVCC" ${CUDAD3_DEFS:-} -O3 -std=c++17 -lineinfo -fmad=$FMAD --expt-relaxed-constexpr $GENCODE \
    -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -Xptxas -v -c src/atm.cu -o "$ATMO" 2> build_ptxas_atm.log ||
    { cat build_ptxas_atm.log; rm -f "$ATMO"; exit 1; }
"$NVCC" ${CUDAD3_DEFS:-} $NCCL -O3 -std=c++17 -lineinfo -fmad=$FMAD --expt-relaxed-constexpr \
    $GENCODE \
    -Xcompiler -fPIC --shared -Xptxas -v src/cudad3.cu "$ATMO" -o "$OUT" 2> build_ptxas.log ||
    { cat build_ptxas.log; rm -f "$ATMO"; exit 1; }
rm -f "$ATMO"
grep -E "k_pair|k_cn\b|k_cngrad|registers" build_ptxas.log | grep -A1 -E "Function properties for .*k_(energy|cn|cnforce)" | grep -E "Function|registers" | sed 's/_Z[0-9]*//' | head -12
echo "OK -> $OUT (fmad=$FMAD, archs: $ARCHS, $([ -n "$NCCL" ] && echo "NCCL $LIB" || echo "no NCCL"))"
