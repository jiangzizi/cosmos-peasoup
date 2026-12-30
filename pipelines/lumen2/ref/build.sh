#!/bin/bash
# Review copy. No automatic host configuration. Use the temporary tree prepared by review/sources.py.
set -eo pipefail
cd "$(dirname "$0")"
set -u
X=${X25:-$PWD/x25}
CUDA_DIR=${CUDA_DIR:-/usr/local/cuda-11.8}
nv="$CUDA_DIR/bin/nvcc"
if [[ ! -f "$X/obj/kernels.o" || ! -f "$X/bin/peasoup" ]]; then (cd "$X" && bash build.sh);fi
python3 src/prepare.py "$X" work
flags=(-std=c++17 -O3 -arch=sm_89 -lineinfo -Isrc -I"$X/include" -I"$X/deps/stream/include")
"$nv" "${flags[@]}" -DUSE_NVTX -DPEASOUP_EXPERIMENTAL_N26_FUSION -I"$CUDA_DIR/include/nvtx3" -c work/pipeline_multi.cu -o work/main.o &
m=$!
"$nv" "${flags[@]}" -c work/fft25.cu -o work/lumen.o &
l=$!
"$nv" "${flags[@]}" bench/inject.cu -o inject
wait "$m"
wait "$l"
"$nv" -arch=sm_89 work/main.o "$X/obj/utils.o" "$X/obj/kernels.o" work/lumen.o -L"$X/deps/stream/lib" -lcudart -ldedisp -lcuda -lcufft -lnvToolsExt -lpthread -o lumen
sha256sum src/prepare.py src/lumen.cuh bench/inject.cu work/*.cu work/output_lumen.hpp "$X/bin/peasoup" "$X/deps/stream/lib/libdedisp.so" lumen inject > build.sha256
cat build.sha256
