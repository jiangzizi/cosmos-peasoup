#!/bin/bash
# Local review copy. Removed automatic sourcing of the original host configuration.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p bin
"${CUDA_DIR:-/usr/local/cuda-11.8}/bin/nvcc" -std=c++17 -O3 -arch=sm_89 -lineinfo '-DOPERATOR_SOURCE="../src/fft25.cu"' -DSELECTED_ENCODING=3 -Iinclude -Ideps/stream/include tests/packcheck.cu -lcufft -lcuda -o bin/check_pack
sha256sum src/fft25.cu tests/packcheck.cu bin/check_pack > pack.sha256
