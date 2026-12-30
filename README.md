# Cosmos Peasoup

**Cosmos Peasoup** 是一套基于 [Peasoup](https://github.com/ewanbarr/peasoup) 开发的 GPU 脉冲星搜索工具，主要面向大规模双星轨道搜索和弱信号检测。

- **[Peasoup-X-25](baselines/peasoup-x25/README.md)** 优化了轨道重采样、FFT、谐波求和与峰值检测等 CUDA 算子，在保留 Peasoup 检测和评分方法的基础上加速搜索。
- **[Lumen 2](pipelines/lumen2/README.md)** 复用 X-25 的轨道重采样与 FFT 算子，利用谐波间的相位关系和脉冲轮廓对候选重新评分，提升弱信号召回率。

X-25 和 Lumen 2 沿用 Peasoup 的输入格式。观测文件、色散量（DM）列表和轨道模板均通过命令行指定。核心算子不依赖特定天区、波束或已知脉冲星星表。

仓库还提供了用于多次观测联合搜索的实验性工具 [Lumen Orbit Veil 3](pipelines/veil3/README.md)。针对仅在部分时段可见的双星系统，Veil 3 在每次观测中为同一频率保留多组轨道参数，再利用多次观测联合拟合轨道。

## 设计特点

**算子融合与批处理**　Peasoup 需要对每组 DM 和轨道参数单独生成重采样序列。X-25 将重采样融入 FFT 的第一步，省去中间序列的写入和读取。每批处理 8 条轨道，通过 CUDA Graph 减少内核启动开销。

**按需计算谐波和**　X-25 先估计各层谐波和的上界，跳过所有层都不可能超过检测阈值的频点。其余频点按原有运算顺序使用 FP32 计算，预筛选使用的 8 位数值不参与最终评分。

**谐波相位匹配**　Lumen 2 保留复数频谱，在初筛得到的候选频率附近做精细搜索。除了谐波能量，Lumen 2 还会比较不同相位下的脉冲轮廓，支持最多 16 个谐波、32 个相位和 3 种脉冲轮廓模板。

**正确性验证**　项目提供 [cuFFT 逐频点对照测试](baselines/peasoup-x25/tests/ref25.cu)、[原始峰值比较](baselines/peasoup-x25/tests/compare_native.cpp)和[候选列表比较](review/fft25.py)，分别检查频谱计算、峰值检测和最终输出。

## 快速开始

### 编译和运行 Peasoup-X-25

下面以两张 RTX 4090 为例。编译环境为 Linux、CUDA 11.8、NVTX、C++17、GNU Make 和 Python 3。

X-25 的专用 FFT 针对 **2²⁵ 点圆轨道搜索**优化，要求 GPU 计算能力为 8.9、cuFFT 版本号为 10900、采样间隔大于 300 微秒且小于 310 微秒，轨道模板数为 8 的倍数。完整的参数范围及回退条件见 [X-25 运行说明](baselines/peasoup-x25/README.md)。

```bash
git clone https://github.com/jiangzizi/cosmos-peasoup.git
cd cosmos-peasoup/baselines/peasoup-x25

export CUDA_DIR=/usr/local/cuda-11.8
bash build.sh
export LD_LIBRARY_PATH="$PWD/deps/stream/lib:$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

X-25 沿用 Peasoup 的命令行参数。使用自己的观测数据时，替换下面的三个输入路径，并根据观测配置调整搜索范围。

```bash
mkdir -p results
./bin/peasoup -i /path/to/observation.fil \
  --dm_file /path/to/dm_list.txt -K /path/to/orbits.txt \
  --nsamples 33554432 --fft_size 33554432 \
  --min_freq 1 --max_freq 1000 \
  --single_precision_harmonic_sums -n 4 -m 8 \
  -t 2 --limit 1000 -o results
```

`--dm_file` 指定 [DM 列表](experiments/fft25/inputs/n_21_dm_file.txt)，每行一个值。`-K` 指定[圆轨道模板](experiments/fft25/inputs/n_21_bank.txt)，每行依次为轨道角速度（rad/s）、投影半长轴（光秒）和轨道相位（rad）。搜索结果写入 `results/overview.xml`。完整参数见 [cmdline.hpp](baselines/peasoup-x25/include/utils/cmdline.hpp)。

### 生成 Lumen 2 源码

在仓库根目录执行以下命令，从 X-25 生成 Lumen 2 源码并校验生成结果。脚本会新建 `scratch/lumen2` 目录。

```bash
python3 -B review/sources.py --stage scratch/lumen2
```

生成的 GPU 和 CPU 代码分别位于 `scratch/lumen2/build/fast.cu` 和 `scratch/lumen2/build/main.cu`。编译方法和运行配置见 [Lumen 2 文档](pipelines/lumen2/README.md)。

### 离线验证

无需 GPU 或原始观测文件即可检查仓库中的实验结果。在仓库根目录使用 Python 3.11 或更高版本运行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B review/check.py
```

验证脚本会重建 Lumen 2 源码，比较 Peasoup 和 X-25 的候选列表，并重新计算弱信号召回率和 Veil 3 的统计结果。GPU 耗时取自原始实验记录。详见[版本与数据说明](docs/scope.md)。

## 基准测试

我们使用 Terzan 5 的射电观测数据评估搜索性能。在两张 RTX 4090 上，三个程序分别处理同一段 2²⁵ 点的观测数据，搜索 20 个 DM 和 20,000 条圆轨道，共 40 万组参数。端到端耗时包括数据读取、去色散、轨道搜索、候选合并和结果导出。

| 实现 | 端到端耗时 | 相对 Peasoup 加速比 | 前 10 条候选命中的已知源 | 前 1,000 条候选命中的已知源 |
|---|---:|---:|---:|---:|
| Peasoup | 858.47 s | 1.00× | 3/22 | 9/22 |
| Peasoup-X-25 | **82.53 s** | **10.40×** | 3/22 | 9/22 |
| Lumen 2 | 139.01 s | 6.18× | **5/22** | 9/22 |

在这次测试中，X-25 和 Peasoup 导出的 1,000 条候选逐条匹配，每条记录的 19 个字段均一致，仅有两条同分候选的排序不同。每个程序各运行一次，表中加速比仅对应上述配置。

我们还在四份真实观测数据中注入模拟脉冲，按批次从每个程序的输出中选取相同数量的候选，各复核 471 条。Peasoup 和 X-25 均找回 512 条弱信号中的 43 条（8.4%），Lumen 2 找回 **95 条（18.6%）**。详细配置、逐源排名和分组结果见[基准测试报告](experiments/fft25/README.md)。

## 代码阅读指南

| 模块 | 入口 | 主要内容 |
|---|---|---|
| Peasoup | [原版源码](baselines/peasoup/) · [源码对照表](docs/delta.md) | 原版搜索流程及 X-25 的改动 |
| Peasoup-X-25 | [pipeline_multi.cu](baselines/peasoup-x25/src/pipeline_multi.cu#L638-L658) · [api25.hpp](baselines/peasoup-x25/include/api25.hpp) · [fft25.cu](baselines/peasoup-x25/src/fft25.cu#L3360-L3389) | 从主循环调用 `search25`，批量执行轨道搜索并返回峰值 |
| Lumen 2 | [scan.cuh](pipelines/lumen2/src/scan.cuh) · [phase.cuh](pipelines/lumen2/src/phase.cuh) | 频率初筛、谐波相位匹配与候选评分 |
| Lumen Orbit Veil 3 | [v3_paths.cu](pipelines/veil3/src/v3_paths.cu) · [v3_fit.py](pipelines/veil3/src/v3_fit.py) · [双夜实验](experiments/veil3/README.md) | 轨道配对与联合拟合，当前实验脚本使用固定的观测列表和波束权重 |
