#!/bin/bash
set -euo pipefail
NV=${CUDA_DIR:-/usr/local/cuda-11.8}/bin/nvcc
X=ref/x25
python3 src/main.py
"$NV" -std=c++17 -arch=sm_89 -O3 -lineinfo -Isrc -Iref/work -I"$X/include" -I"$X/deps/stream/include" -DUSE_NVTX -DPEASOUP_EXPERIMENTAL_N26_FUSION -I/usr/local/cuda-11.8/include/nvtx3 -c build/main.cu -o build/main.o
