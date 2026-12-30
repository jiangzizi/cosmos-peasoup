#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
"${CUDA_DIR:-/usr/local/cuda-11.8}/bin/nvcc" -std=c++17 -arch=sm_89 -O3 -lineinfo -Isrc -Ibuild -Iref/x25/include tests/device.cu -lcuda -lcufft -o build/test_device
c++ -std=c++17 -O3 -Iref/x25/include tests/ratios.cpp -o build/ratios
c++ -std=c++17 -O3 -Isrc -Ibuild -Iref/x25/include tests/terminal.cpp -o build/terminal
