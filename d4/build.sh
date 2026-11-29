#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${CUDAD4_ARCH:-sm_121}"; NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ARCHS="${CUDAD4_ARCHS:-$ARCH}"
GENCODE=""; LAST=""
for a in $ARCHS; do c="${a#sm_}"; GENCODE="$GENCODE -gencode=arch=compute_${c},code=${a}"; LAST="$c"; done
GENCODE="$GENCODE -gencode=arch=compute_${LAST},code=compute_${LAST}"
OUT="${CUDAD4_OUT:-python/cuda_d4/libcudad4.so}"
NCCL=""
if [ "${CUDAD4_NCCL:-auto}" != 0 ]; then
  NH="${NCCL_HOME:-$(python3 -c 'import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])' 2>/dev/null || true)}"
  LIB=$(ls "$NH"/lib/libnccl.so "$NH"/lib/libnccl.so.* 2>/dev/null | head -1 || true)
  if [ -n "$NH" ] && [ -f "$NH/include/nccl.h" ] && [ -n "$LIB" ]; then
    NCCL="-DCUDAD4_NCCL -I$NH/include -Xlinker $LIB -Xlinker -rpath=$NH/lib"
  elif [ "${CUDAD4_NCCL:-auto}" = 1 ]; then
    echo "CUDAD4_NCCL=1: no include/nccl.h and lib/libnccl.so* under NCCL_HOME=$NH" >&2 && exit 1
  fi
fi
mkdir -p "$(dirname "$OUT")"
"$NVCC" ${CUDAD4_DEFS:-} $NCCL -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr \
    $GENCODE \
    -Xcompiler -fPIC --shared -Xptxas -v src/cudad4.cu -o "$OUT" -lcusolver -lcublas -lcufft 2> build_ptxas.log || { cat build_ptxas.log; exit 1; }
grep -E "error|warning" build_ptxas.log || true
echo "OK -> $OUT (archs: $ARCHS, $([ -n "$NCCL" ] && echo "NCCL $LIB" || echo "no NCCL"))"
