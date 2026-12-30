# Lumen 2

**Lumen 2** 是基于 [Peasoup-X-25](../../baselines/peasoup-x25/README.md) 的弱信号检测器。它复用 X-25 的去色散、轨道重采样和 FFT 实现，在复数频谱上联合分析谐波能量和相位，对候选信号重新评分。

在[弱信号注入测试](../../experiments/fft25/README.md)中，每个程序复核 471 条候选，Lumen 2 找回了 512 条弱信号中的 **95 条**，Peasoup 和 X-25 各找回 43 条。在相同的双卡圆轨道搜索中，Lumen 2 相对原版 Peasoup 加速 **6.18 倍**。

## 设计特点

**两阶段检测**　[初筛](src/scan.cuh)使用 1、2、4、8、16 项谐波的累计功率定位候选频率。[精细搜索](src/phase.cuh)在候选附近插值，最多使用 16 个谐波，比较 32 个相位下的 3 种脉冲轮廓。同时保留仅使用谐波能量的评分方式，覆盖与预设轮廓差异较大的信号。

**复用复数频谱**　[FFT 输出](src/columns.cuh)保留实部和虚部。初筛、[功率复算](src/recover.cuh)和相位匹配共用同一份频谱。初筛使用的整数上界只决定是否需要继续计算，进入精细搜索的频点由恢复后的 FP32 功率决定。

**候选合并**　CPU 端分别优化了[单条轨道内的谐波匹配](src/ratios.inc)和[最终的谐波合并](src/terminal.inc)。程序先用频率索引缩小比较范围，再按原有条件判断候选之间的关系。

Lumen 2 优化的是 Lumen 1 的执行效率。两版可以直接比较检测结果。X-25 使用不同的评分方法，与 Lumen 的比较采用相同复核数量下的信号召回率。

## 快速开始

### 生成源码

在仓库根目录运行以下命令。脚本会在新的 `scratch/lumen2` 目录中准备 X-25 源码，依次生成 Lumen 1 和 Lumen 2，并按 [source.json](source.json) 校验 6 个生成文件。此步骤无需 GPU。

```bash
python3 -B review/sources.py --stage scratch/lumen2
cd scratch/lumen2
```

| 目录 | 内容 | 生成脚本 |
|---|---|---|
| `ref/x25/` | X-25 源码及配套的去色散库 | [sources.py](../../review/sources.py) |
| `ref/work/` | Lumen 1 的搜索入口、FFT 和 XML 输出代码 | [prepare.py](ref/src/prepare.py) |
| `build/` | Lumen 2 的 `fast.cu`、`main.cu` 和 `fast_distiller.hpp` | [generate.py](src/generate.py) 和 [main.py](src/main.py) |

### 编译与运行

以下命令在生成的 `scratch/lumen2` 中执行。构建依赖 Linux、CUDA 11.8、NVTX、GNU Make、C++17 和 Python 3。[构建脚本](build.sh)使用 `sm_89`，默认 CUDA 安装路径为 `/usr/local/cuda-11.8`。

```bash
export CUDA_DIR=/usr/local/cuda-11.8
bash build.sh
export LD_LIBRARY_PATH="$PWD/ref/x25/deps/stream/lib:$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

下面的示例使用与基准测试相同的计算配置。请替换观测文件、DM 列表和圆轨道模板的路径。输入格式及采样间隔、模板范围和 cuFFT 版本要求见 [X-25 支持范围](../../baselines/peasoup-x25/README.md#支持范围)。

```bash
unset LUMEN_ENERGY_ONLY LUMEN_RAW PS25_ORIGINAL
OUT=$(mktemp -d)
echo "$OUT"
LM_CONFIG=6 ./bin/lumen2 -i /path/to/observation.fil \
  --dm_file /path/to/dm_list.txt -K /path/to/orbits.txt \
  --start_sample 0 --nsamples 33554432 --fft_size 33554432 \
  --min_freq 1 --max_freq 1000 --single_precision_harmonic_sums \
  -n 4 -m 6.5 -t 2 --ram_limit_gb 32 --limit 1000 -p -o "$OUT"
```

## 参数说明

Lumen 2 要求三列圆轨道模板、最近邻重采样、2²⁵ 点 FFT 和四层 FP32 谐波求和。频率范围须满足 `0.01 ≤ min_freq < max_freq ≤ 1600`（Hz）。专用搜索无法执行时，Lumen 会报错退出，避免在同一份输出中混用两种评分方法。

| 参数 | 默认行为 | 用途 |
|---|---|---|
| `LM_CONFIG` | `1` | 控制 GPU 处理频谱的分块及内存布局。基准测试使用 `6`，每块处理 512 列 |
| `LUMEN_ENERGY_ONLY` | 未设置 | 设置后仅按能量评分，用于评估相位匹配的贡献 |
| `LUMEN_RAW` | 未设置 | 设置后跳过导出前基于观测中点频率的去重，其他候选合并步骤仍然生效 |
| `-m` | 命令行默认值为 `9` | Lumen 候选的最低排名分数。基准测试使用 `6.5` |

`overview.xml` 沿用 `Lumen-1` 标签和 `snr` 字段名。该字段存放排名分数，不能直接解释为高斯显著性。确认实测版本时请对照[程序校验值](source.json)。

## 正确性测试

生成源码后，可以单独编译 CPU 测试。[ratios.cpp](tests/ratios.cpp) 检查频率比接近容差边界时的比较结果，[terminal.cpp](tests/terminal.cpp) 比较合并后保留的候选及其关联关系。

```bash
c++ -std=c++17 -O3 -Iref/x25/include tests/ratios.cpp -o build/ratios
c++ -std=c++17 -O3 -Isrc -Ibuild -Iref/x25/include tests/terminal.cpp -o build/terminal
./build/ratios
./build/terminal
```

两项测试的预期输出均包含 `mismatches 0`。在 CUDA 环境下，执行 `bash tests/build.sh` 和 `./build/test_device` 可进一步比较 Lumen 1 与 Lumen 2 的 FFT 输出、初筛结果和精细评分。具体测试见 [device.cu](tests/device.cu)。
