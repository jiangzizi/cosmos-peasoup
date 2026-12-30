#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
NV=${CUDA_DIR:-/usr/local/cuda-11.8}/bin/nvcc
X=ref/x25
tag=${1:-fast}
mkdir -p bin build results
obj=build/$tag.o
if [[ $tag == original ]];then
 MAIN=ref/work/main.o
 obj=ref/work/lumen.o
 "$NV" -std=c++17 -O3 -I"$X/include" -c bench/capture.cpp -o build/capture.o
else
 shift || :
 python3 src/generate.py
 "$NV" -std=c++17 -O3 -lineinfo -arch=sm_89 -Isrc -Iref/src -I"$X/include" -I"$X/deps/stream/include" -c build/fast.cu -o "$obj" "$@"
fi
link_args=(-arch=sm_89 "${MAIN:-build/main.o}" "$X/obj/utils.o" "$X/obj/kernels.o" "$obj" -L"$X/deps/stream/lib" -lcudart -ldedisp -lcuda -lcufft -lnvToolsExt -lpthread)
if [[ $tag != original ]];then
 "$NV" "${link_args[@]}" -o "bin/$tag"
fi
"$NV" "${link_args[@]}" build/capture.o -Xlinker --wrap=_Z8search25PKfdffRKSt6vectorI7Trial25SaIS2_EE8Ranges25RS1_I6Peak25SaIS8_EE -o "bin/$tag.capture"
