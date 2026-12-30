# Peasoup 搜索基线

`baselines/` 提供原版 [Peasoup](https://github.com/ewanbarr/peasoup) 和 [Peasoup-X-25](peasoup-x25/README.md) 的源码及构建配置。两者沿用相同的观测格式、轨道模板和候选评分方法，可以在相同的搜索参数下比较端到端性能和候选输出。

| 实现 | 搜索入口 | 去色散库 | 构建方式 |
|---|---|---|---|
| [Peasoup](peasoup/) | [pipeline_multi.cu](peasoup/src/pipeline_multi.cu#L397-L430) | [dedisp](peasoup/deps/dedisp/) | [Makefile](peasoup/Makefile) |
| [Peasoup-X-25](peasoup-x25/) | [pipeline_multi.cu](peasoup-x25/src/pipeline_multi.cu#L638-L658) | [stream](peasoup-x25/deps/stream/) | [build.sh](peasoup-x25/build.sh) |

## 环境配置

两套实现均依赖 CUDA、cuFFT、NVTX 和 `libdedisp`。以下命令在 Linux 下执行，使用 CUDA 11.8 和 RTX 4090。请分别在新的终端中从仓库根目录开始，避免加载另一套实现的 `libdedisp`。

### Peasoup

先编译随仓库提供的去色散库，再通过 `DEDISP_DIR` 指定头文件和动态库的位置。这里使用 Makefile 的默认目标 `bin/peasoup`。

```bash
cd baselines/peasoup
export CUDA_DIR=/usr/local/cuda-11.8
export DEDISP_DIR="$PWD/deps/dedisp"
make -C "$DEDISP_DIR" CUDA_DIR="$CUDA_DIR" GPU_ARCH_FLAG=-arch=sm_89
make CUDA_DIR="$CUDA_DIR" THRUST_DIR="$CUDA_DIR/include" \
  DEDISP_DIR="$DEDISP_DIR" GPU_ARCH_FLAG=-arch=sm_89 UCFLAGS="-DUSE_NVTX -std=c++17"
export LD_LIBRARY_PATH="$DEDISP_DIR/lib:$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd bin/peasoup | grep libdedisp
```

### Peasoup-X-25

构建脚本会编译配套的去色散库、搜索程序和 GPU 测试工具。运行示例和专用 FFT 的适用范围见 [X-25 文档](peasoup-x25/README.md)。

```bash
cd baselines/peasoup-x25
export CUDA_DIR=/usr/local/cuda-11.8
bash build.sh
export LD_LIBRARY_PATH="$PWD/deps/stream/lib:$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd bin/peasoup | grep libdedisp
```

## 性能对比

比较两个版本时，分别运行各自的 `bin/peasoup`，使用相同的观测片段、DM 列表、轨道模板、检测阈值和 GPU 数量，并指定不同的输出目录。X-25 的 `PS25_ORIGINAL` 开关只禁用专用 FFT，通用搜索流程仍包含其他优化，因此原版计时需要使用上游实现。

[基准测试](../experiments/fft25/README.md)提供了两套实现共用的输入参数和候选表。[源码对照表](../docs/delta.md)按计算阶段列出改动，[版本说明](../docs/scope.md)记录了实测程序和动态库的校验值。
