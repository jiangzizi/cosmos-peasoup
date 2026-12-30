#!/bin/bash
# Local review copy. Removed automatic sourcing of the original host configuration.
# Build the timed binary and the independent comparison tools from source.
set -eo pipefail
cd "$(dirname "$0")"
set -u
export CUDA_DIR=${CUDA_DIR:-/usr/local/cuda-11.8}
nv="$CUDA_DIR/bin/nvcc"
flags=(-std=c++17 -O3 -arch=sm_89 -lineinfo -Iinclude -Ideps/stream/include)
mainflags=(-DUSE_NVTX -DPEASOUP_EXPERIMENTAL_N26_FUSION -I"$CUDA_DIR/include/nvtx3")
libs=(-Ldeps/stream/lib -lcudart -ldedisp -lcuda -lcufft -lnvToolsExt -lpthread)
mkdir -p deps/stream/include bin obj
  make -C deps/stream GPU_ARCH_FLAG=-arch=sm_89 CUDA_DIR="$CUDA_DIR"
  python3 - <<'PY'
from pathlib import Path
s=Path('src/pipeline_multi.cu').read_text()
line='        if (idx == -1) break;'
if s.count(line)!=1: raise ValueError('Unexpected DM loop')
s=s.replace(line,line+'''
        if (idx < std::stoi(std::getenv("AUDIT_BEGIN")) ||
            idx >= std::stoi(std::getenv("AUDIT_END"))) continue;
        std::cerr << "audit_dm_index=" << idx << std::endl;
''')
Path("obj/sweep_main.cu").write_text(s)
PY
  "$nv" "${flags[@]}" "${mainflags[@]}" -c src/pipeline_multi.cu -o obj/main.o &
  a=$!
  "$nv" "${flags[@]}" "${mainflags[@]}" -c obj/sweep_main.cu -o obj/sweep_main.o &
  b=$!
  "$nv" "${flags[@]}" "${mainflags[@]}" -c src/kernels.cu -o obj/kernels.o
  "$nv" "${flags[@]}" -c src/utils.cpp -o obj/utils.o
  wait "$a"
  wait "$b"

python3 tests/instrument.py src/fft25.cu obj/ref25.instrument.cuh
"$nv" "${flags[@]}" -c src/fft25.cu -o obj/fft25.o &
a=$!
"$nv" "${flags[@]}" -Iobj -c tests/ref25.cu -o obj/audit.o &
b=$!
"$nv" "${flags[@]}" -c tests/control11.cu -o obj/control11.o
wait "$a"
wait "$b"
link_op(){
  "$nv" -arch=sm_89 "obj/$1.o" obj/utils.o obj/kernels.o "obj/$2.o" "${libs[@]}" -o "bin/$3"
}
link_op main fft25 peasoup
link_op main control11 control11
link_op main audit audit
link_op sweep_main audit audit_sweep
for t in check_indices check_screen check_triple test_counter64;do
  "$nv" "${flags[@]}" "tests/$t.cu" -lcufft -lcuda -o "bin/$t"
done
sha256sum src/{fft25.cu,pipeline_multi.cu,utils.cpp,kernels.cu} obj/ref25.instrument.cuh tests/{ref25.cu,control11.cu} bin/{peasoup,control11,audit,audit_sweep,check_indices,check_screen,check_triple,test_counter64} deps/stream/lib/libdedisp.so >built.sha256.tmp
mv built.sha256.tmp built.sha256
cat built.sha256
