#!/bin/bash
# Local review copy. Removed automatic sourcing of the original host configuration.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p bin
"${CUDA_DIR:-/usr/local/cuda-11.8}/bin/nvcc" -std=c++17 -O3 -arch=sm_89 -lineinfo -Iinclude -Ideps/stream/include tests/check_codec.cu -lcufft -lcuda -o bin/check_codec
sha256sum src/fft25.cu tests/check_codec.cu bin/check_codec > codec.sha256
