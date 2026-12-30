# Peasoup-X-25

**Peasoup-X-25** 是针对 2²⁵ 点圆轨道搜索优化的 Peasoup 实现。X-25 保留了原版的命令行接口、谐波求和方式和候选评分规则，主要优化轨道重采样、FFT 和峰值检测。

在两张 RTX 4090 上，X-25 完成 20 个 DM、20,000 条圆轨道的搜索用时 **82.53 秒**，相对原版加速 **10.40 倍**。两版导出的 1,000 条候选完全匹配，仅有两条同分候选的排序不同。详细配置见[基准测试](../../experiments/fft25/README.md)。

## 设计特点

**融合重采样与 FFT**　[原版 Peasoup](../peasoup/src/pipeline_multi.cu#L397-L430) 为每条轨道生成完整的重采样序列。X-25 在 [FFT 首次读取输入](src/fft25.cu#L515-L581)时直接计算采样地址，省去中间序列的写入和读取。

**批量执行轨道模板**　X-25 将延迟变化相近的轨道分组，每批 8 条，使用 [CUDA Graph](src/fft25.cu#L3150-L3285) 重复执行。每 1,024 个采样点只记录起始延迟和跳变位置。若一段内发生多次跳变，该组改用原始正弦公式逐点计算。搜索完成后，程序恢复输入模板的编号和顺序。

**按需计算谐波和**　检测阈值不低于 8 时，X-25 先计算 1、2、4、8、16 项谐波和的上界。只有可能过阈的频点才需要恢复完整的 FFT 数据并计算最终得分。筛选使用 8 位整数，评分沿用原版的 FP32 运算顺序。

## 快速开始

在 Linux 下准备 CUDA 11.8、NVTX、C++17 编译器、GNU Make 和 Python 3。从本目录执行以下命令，编译搜索程序和测试工具。

```bash
export CUDA_DIR=/usr/local/cuda-11.8
bash build.sh
export LD_LIBRARY_PATH="$PWD/deps/stream/lib:$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

下面以双卡搜索为例。将 `FIL`、`DM_FILE` 和 `BANK` 替换为自己的观测文件、DM 列表和轨道模板路径。`-t` 控制 GPU 数量，`-m` 设置检测阈值，`--limit` 指定最多导出的候选数。

```bash
FIL=/path/to/observation.fil
DM_FILE=/path/to/dm_list.txt
BANK=/path/to/orbits.txt
OUT=$(mktemp -d)
echo "$OUT"
set -o pipefail
./bin/peasoup -i "$FIL" --dm_file "$DM_FILE" -K "$BANK" \
  --start_sample 0 --nsamples 33554432 --fft_size 33554432 \
  --min_freq 1 --max_freq 1000 --single_precision_harmonic_sums \
  -n 4 -m 8 -t 2 --ram_limit_gb 32 --limit 1000 -p -o "$OUT" 2>&1 | tee "$OUT/log"
```

候选列表写入 `$OUT/overview.xml`。日志中的 `FFT25 trials` 记录每个模板块完成的轨道数。使用[基准测试的输入表](../../experiments/fft25/inputs/)时，每个 DM 对应一个完整模板块，预期出现 20 条 `FFT25 trials 20000`。

## 支持范围

[主程序](src/pipeline_multi.cu#L638-L658)根据搜索方式选择实现，[专用 FFT](src/fft25.cu#L3073-L3139)再检查设备和模板参数。更换天区时可以沿用相同算子，下列条件决定能否启用专用实现。

| 配置 | 要求 |
|---|---|
| 运行环境 | GPU 计算能力 8.9，cuFFT 版本号 10900，首次分配工作区前至少有 5 GiB 空闲显存 |
| 采样与 FFT | 采样间隔大于 300 微秒且小于 310 微秒，FFT 长度为 2²⁵ |
| 轨道搜索 | 圆轨道、最近邻重采样，模板总数为 8 的倍数 |
| [模板格式](include/transforms/template_bank_reader.hpp) | 每行依次为角速度 `n`（rad/s）、投影半长轴 `a1`（光秒）、相位 `phi`（rad），要求 `abs(n) ≤ 0.0003`、`abs(a1) ≤ 3.01`、`abs(phi) < 6.4` |
| 谐波求和 | 四层单精度求和，即 `-n 4 --single_precision_harmonic_sums` |

每块最多处理 20,000 条轨道。单块原始峰超过 500 万条时，程序将该块[拆成两半重新计算](src/fft25.cu#L3327-L3389)。如果最小块仍然超限，或中间结果超出编码范围，程序丢弃本次临时结果，改用通用流程重新搜索该 DM。部分 cuFFT 校准错误会直接报错。

## 正确性验证

**筛选和评分**　[中间结果](src/fft25.cu#L582-L635)按高低位分开保存。预筛选根据高位编码估算区间中心，并[调整均值](src/fft25.cu#L3134-L3142)以覆盖估算误差。[筛选函数](src/fft25.cu#L1180-L1216)将上界编码为 `ceil(4x) + 7`，取值限制在 0 至 255。等于筛选界限的项仍参与复算。[最终评分](src/fft25.cu#L2914-L2955)恢复完整数值，分数严格大于阈值才输出。

**对照运行**　设置 `PS25_NOSCREEN=1` 可以保留专用 FFT 并关闭上界筛选，阈值低于 8 时也会自动关闭筛选。设置 `PS25_ORIGINAL=1` 可以跳过整个 `search25` 调用。开关按环境变量是否存在判断，测试结束后使用 `unset PS25_NOSCREEN PS25_ORIGINAL` 恢复默认行为。与上游比较时请单独编译[原版 Peasoup](../README.md)。

**GPU 测试**　执行 `bash build.sh` 后，可在本目录运行以下测试。前三项使用生成的测试数据，最后一项使用仓库中的轨道表，均无需原始观测文件。

```bash
./bin/check_screen
./bin/check_triple
./bin/test_counter64
./bin/check_indices ../../experiments/fft25/inputs/n_21_bank.txt 20000
```

对实际观测进行逐频点检查时，用 `bin/audit` 替换示例中的 `bin/peasoup`，保持筛选开启并指定新的输出目录。[核验程序](tests/ref25.cu)独立调用 cuFFT，比较功率、上界和原始峰。需要检查实际搜索程序链接的 GPU 对象时，先执行 `bash build_cross.sh`，再用 `bin/cross` 运行相同参数。[交叉测试](tests/compare_native.cpp)逐字节比较两组原始峰。两种测试均有额外计算和显存开销，请使用 `bin/peasoup` 测量性能。

## 代码阅读指南

从 [search25 接口](include/api25.hpp) 开始，依次查看[模板分块](src/fft25.cu#L3360-L3389)、[轨道分组](src/fft25.cu#L320-L375)、[频点筛选与复算](src/fft25.cu#L3210-L3266)和[候选合并](include/transforms/peakfinder.hpp#L119-L186)。通用搜索流程和去色散库的改动见[源码对照表](../../docs/delta.md)。
