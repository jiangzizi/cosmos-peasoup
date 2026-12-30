#!/bin/bash
# Review copy. No automatic host configuration. Use the temporary tree prepared by review/sources.py.
set -eo pipefail
cd "$(dirname "$0")"
set -u
unset X25
if [[ ! -f ref/work/lumen.o || ! -x ref/lumen ]]; then bash ref/build.sh; fi
mkdir -p build bin
bash bench/compile.sh original
bash bench/host.sh
MAIN=build/main.o bash bench/compile.sh lumen2
sha256sum ref/lumen ref/x25/bin/peasoup ref/work/fft25.cu ref/work/pipeline_multi.cu bin/{original.capture,lumen2,lumen2.capture} >build/sha256
cat build/sha256
