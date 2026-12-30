# Lumen 2 · 生成链核验

先看 [Lumen 1 的生成器](ref/src/prepare.py) 如何在固定 X-25 源码上引入 [lumen.cuh](ref/src/lumen.cuh)。再看 [GPU 生成器](src/generate.py) 和 [主机生成器](src/main.py) 怎样产生第二代检测器。Lumen 2 的输出沿用 Lumen-1 XML 标签，归档正式运行采用 `LM_CONFIG=6`，直接运行时默认配置为 1。

在仓库根目录运行 `python3 -B review/sources.py`，自动从唯一的 X-25 快照重建 6 个文件并核对哈希。需要查看展开后的实现时，执行 `python3 -B review/sources.py --stage scratch/lumen2`，指定目录必须尚不存在。进入生成的工作树后可对比 `ref/x25/src/fft25.cu`、`ref/work/fft25.cu` 及 `build/fast.cu`。所有旧版路径依赖都留在工作树中。

保留的 build.sh 与 tests/build.sh 是 GPU 构建参考，须在组装后的工作树内使用。需要 Linux、CUDA 11.8、sm_89、C++17、cuFFT 和 NVTX。没有将原主机配置、调度或自动停止任务的脚本纳入仓库。
