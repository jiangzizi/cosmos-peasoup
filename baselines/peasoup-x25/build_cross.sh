#!/bin/bash
# Local review copy. Removed automatic sourcing of the original host configuration.
# Optional independent materialization and bytewise check of native peaks.
set -eo pipefail
cd "$(dirname "$0")"
set -u
nv="${CUDA_DIR:-/usr/local/cuda-11.8}/bin/nvcc"
flags=(-std=c++17 -O3 -arch=sm_89 -lineinfo -Iinclude -Ideps/stream/include)
libs=(-Ldeps/stream/lib -lcudart -ldedisp -lcuda -lcufft -lnvToolsExt -lpthread)
sha256sum -c built.sha256
label=$(nm --defined-only obj/fft25.o | awk '/ T _Z8search25/{print $3}')
test -n "$label" && test "$(echo "$label"|wc -l)" -eq 1
python3 tests/compare_native.py 25
"$nv" "${flags[@]}" -c obj/full25.cu -o obj/full.o
"$nv" "${flags[@]}" -DSEARCH_LABEL="\"$label\"" -c tests/compare_native.cpp -o obj/cross.o
"$nv" "${flags[@]}" -c tests/safe11.cu -o obj/safe11.o
"$nv" -arch=sm_89 obj/{main,utils,kernels,safe11}.o "${libs[@]}" -o bin/safe11
for main in main sweep_main; do
  dest=cross
  if [[ "$main" != main ]];then dest=cross_sweep;fi
  "$nv" -arch=sm_89 "obj/$main.o" obj/{utils,kernels,fft25,full,cross}.o -Xlinker "--wrap=$label" "${libs[@]}" -o "bin/$dest"
  nm --defined-only "bin/$dest" | grep -E " T (__wrap_)?$label$" >"obj/$dest.symbols"
  test "$(wc -l < "obj/$dest.symbols")" -eq 2
done
sha256sum built.sha256 bin/{cross,cross_sweep,safe11} obj/fft25.o tests/{safe11.cu,compare_native.py,compare_native.cpp} >cross.sha256.tmp
mv cross.sha256.tmp cross.sha256
cat cross.sha256
