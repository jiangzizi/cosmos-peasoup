#!/bin/bash
# One-GPU sequential replay in a clean copy, using the pinned prior metadata.
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
source bench/env.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ORBIT_CACHE="${ORBIT_CACHE:-/dev/shm/veil3_replay_$$}"
v=results/veil3
if test -e "$v";then echo 'Use a fresh copy without results/veil3' >&2;exit 1;fi
mkdir -p "$v" bin
mkdir "$ORBIT_CACHE"
cp bench/veil3_protocol.md "$v/protocol.md"
for k in dedisp arc_micro v3_paths v3_fold;do
  nvcc -O3 -arch=sm_89 -std=c++17 -shared -Xcompiler -fPIC "src/$k.cu" -o "bin/$k.so"
done
run_veil3() { python -Bu "src/$1.py" "${@:2}"; }
run_veil3 v3_cache am13 at13 ac13 am21 at21 ac21 n21
for day in 13 21;do run_veil3 v3_probe "$day";done
for m in 34 40;do
    run_veil3 v3_scan "$m"
    run_veil3 v3_select "$m"
    for lane in bench wide;do
        run_veil3 v3_fit "$m" "$lane"
        run_veil3 v3_polish "$m" "$lane"
    done
    run_veil3 v3_harm "$m"
    run_veil3 v3_hselect "$m"
    run_veil3 v3_hfit "$m"
done
run_veil3 v3_pool
run_veil3 arc_alias "$v/pool.csv" "$v/alias.csv" --details "$v/relations.csv" --qmax 8
for day in 13 21;do run_veil3 v3_channels "$day" train;done
run_veil3 v3_lock
for day in 13 21;do
    run_veil3 v3_confirm "$day" >"$v/confirm$day.log"
    run_veil3 v3_channels "$day" test
    run_veil3 v3_profile "$day"
done
run_veil3 v3_test
run_veil3 v3_profile report
run_veil3 v3_space "$v/locked.csv" "$v/spatial.csv"
run_veil3 arc_alias "$v/locked.csv" "$v/alias128.csv" --details "$v/relations128.csv" --pmax 128 --qmax 8
run_veil3 v3_integrity
run_veil3 v3_reach
for m in 34 40;do run_veil3 v3_trace "$m";done
run_veil3 v3_bench_report
