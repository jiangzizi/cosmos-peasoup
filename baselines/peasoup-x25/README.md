# Peasoup-X-25 与原版 Peasoup 的差异

**X-25 加速的是每个 DM 下反复执行的圆轨道搜索。** 原版对每条轨道生成重采样时间序列，计算完整频谱与各层谐波和，再找峰。X-25 将重采样并入 FFT，按 8 条轨道成组执行，先用保守上界排除不可能过阈的频点，再对可能过阈的项恢复完整 FP32 数据并复算。两版在下面的实测中搜索相同的 40 万个 DM 与轨道组合，端到端加速 **10.40 倍**。

## 时间省在哪里

2025 年 4 月 21 日 Terzan 5 波束 00012，取开头 2²⁵ 个采样点。两版都用两张 RTX 4090、[20,000 条圆轨道](../../experiments/fft25/inputs/n_21_bank.txt)、[20 档 DM](../../experiments/fft25/inputs/n_21_dm_file.txt)（237.5 至 239.4，步长 0.1）、1 至 1,000 Hz、四层单精度谐波求和、阈值 8，最多导出 1,000 条候选。

| [历史计时](../../experiments/fft25/full.csv) | 原版 Peasoup | X-25 | 原版耗时减去 X-25 |
|---|---:|---:|---:|
| 端到端 | 858.47 s | 82.53 s | 775.94 s |
| 搜索 | 853.03 s | 77.86 s | 775.17 s |
| 去色散 | 3.28 s | 3.38 s | −0.11 s |

差值按原始记录计算。节省的时间中，99.9% 来自搜索阶段，去色散略慢。[这组记录](../../experiments/fft25/manifest.json)每版只有一次完整运行，无法估计计时波动或各项优化分别贡献了多少加速。

## 从一条轨道看实现

先对照[原版的逐模板循环](../peasoup/src/pipeline_multi.cu#L397-L430)和 [X-25 的分派入口](src/pipeline_multi.cu#L618-L692)。去色散、红噪声白化和统计量计算在模板循环外完成。关键分叉发生在每个 DM 的时间序列准备好以后。

| 步骤 | 原版 Peasoup | X-25 专用路径 |
|---|---|---|
| 圆轨道重采样 | 每条轨道单独计算最近邻采样地址，写出整条时间序列 | [按延迟轨迹分组](src/fft25.cu#L320-L375)，每 1,024 点记录起始延迟和跳变位置。单跳无法表达时，该组直接按原正弦公式取样。所有模板都参与搜索 |
| FFT 与频谱 | [依次调用 cuFFT、频点间插值和归一化](../peasoup/src/pipeline_multi.cu#L145-L171) | [FFT 第一级读取时应用延迟](src/fft25.cu#L515-L581)，省掉独立重采样数组的写回和重读。用本机 cuFFT 的[脉冲响应](src/fft25.cu#L122-L240)校准旋转因子，按组重放 [CUDA Graph](src/fft25.cu#L3150-L3285) |
| 谐波求和与找峰 | 生成各层谐波和，分别[扫描基频谱和四层谐波谱](../peasoup/include/transforms/peakfinder.hpp#L71-L95) | [先筛选再复算](src/fft25.cu#L3210-L3266)。对 1、2、4、8、16 项求和分别检查上界，合并同模板内重复的 FFT 列请求，按需重建参与打分的项 |
| 候选归并 | 每条轨道找峰后做谐波归并，再跨轨道、跨 DM 归并 | [恢复输入模板编号并按层和频点排序](src/fft25.cu#L3299-L3324)，再[解包与合并邻峰](include/transforms/peakfinder.hpp#L119-L186)。跨 DM 候选足够多时，[额外的频率索引](include/transforms/distiller.hpp#L235-L269)缩小匹配范围 |

**8 位筛选会改变分数吗？** [中间复数的每个 FP32 分量](src/fft25.cu#L582-L635)分成两部分存储，低 16 位原样保留。筛选时读取高位编码，用区间中心估算功率，并[将均值下调 1,700,000 再向负无穷取相邻浮点数](src/fft25.cu#L3134-L3142)，给估算误差留出余量。这个常数只用于预筛选。对标准化值 `x`，[筛选字节](src/fft25.cu#L1180-L1216)采用 `ceil(4x) + 7` 并截到 0 至 255。饱和或恰好达到筛选界限的项仍有机会进入复算。[最终打分](src/fft25.cu#L2914-L2955)读取两部分恢复原值，按参考次序做 FP32 加法，只有分数严格大于设定阈值且频点在对应范围内才输出。8 位值只决定哪些项需要复算。

两棵树的 `src/` 和 `include/` 有 56 个同路径文件相同、11 个改动，新增 [api25.hpp](include/api25.hpp) 和 [fft25.cu](src/fft25.cu)。[完整差异](../../docs/delta.md)还包括通用搜索路径、白化、流同步、XML 序列化和另行维护的 [stream 去色散库](deps/stream/src/dedisp.cu)。例如[让 DM 序列留在 GPU 上的分支](src/pipeline_multi.cu#L1070-L1101)要求单工作线程，本次双卡计时没有用它。这里比较的是[原版固定提交](../peasoup/source.json)与 [X-25 实测快照](source.json)之间的累计改动。

## 哪些结果一致

| 核验对象 | 这次对照的结果 |
|---|---|
| [导出候选](../../experiments/fft25/candidates/) | 每条比较 19 个字段的原始文本，保留重复次数，1,000 条全部配对。其中 998 条排名相同，第 845、846 名互换，两者的 S/N 都是 `8.5023136138916` |
| [已知源回收](../../experiments/fft25/known_sources.csv) | 对导出结果事后匹配参考模型，两版前 1,000 名均找回 22 颗中的 9 颗。限于参考 DM 落在扫描区间的 15 颗，两版均找回 8 颗 |
| [弱信号注入](../../experiments/fft25/weak.csv) | 独立的八组注入实验中，两版在相同的 471 条候选复核预算下均命中 43/512 条弱注入。该结果没有显示 X-25 提高了弱信号召回率 |

在仓库根目录安装 [Python 依赖](../../requirements.txt) 后运行 `python3 -B review/fft25.py`，可从已导出的候选和注入排名[复算上述比较](../../experiments/fft25/README.md)。持有[原始归档](../../docs/artifacts.json)时，还可检查 `Peasoup-Lumen-2.zip` 内的 `peasoup-lumen-fast/results/x25_v3/log`。其中有 20 条 `FFT25 trials 20000`，合计 16,738,675 条归并前过阈记录。这个数字包含不同模板、谐波层和相邻频点的重复响应。

导出结果相符只能说明这次候选表的情况。要查 GPU 内部数值，可读 [cuFFT 对照程序](tests/ref25.cu)和[生产算子交叉检查](tests/compare_native.cpp)。前者独立重采样并调用 cuFFT，比较功率、筛选上界和复算项，后者逐字节比较生产算子与核验版的原始峰。这些检查需要 GPU，离线复算不执行它们。

## 何时会走其他路径

[入口](src/pipeline_multi.cu#L638-L658)要求 2²⁵ 点、圆轨道最近邻重采样、四层 FP32 谐波和。[运行时检查](src/fft25.cu#L3073-L3139)还要求计算能力 8.9、cuFFT 版本号 10900、采样间隔严格介于 300 和 310 微秒之间、模板数为 8 的倍数，轨道参数满足 `abs(n) ≤ 0.0003`、`abs(a1) ≤ 3.01`、`abs(phi) < 6.4`。首次分配工作区前检查至少 5 GiB 空闲显存。

阈值低于 8 或设置 `PS25_NOSCREEN=1` 时，专用 FFT 仍可运行，改为计算全功率谱与全部谐波和。设置 `PS25_ORIGINAL=1` 会跳过 `search25`，但仍运行 X-25 的通用实现。要测原版基线，须单独构建 [Peasoup](../peasoup/)。这些开关按环境变量是否存在判断，恢复默认时用 `unset`。

每块最多 20,000 条模板。生产版单块超过 500 万条原始峰时会[二分重算并恢复全局编号](src/fft25.cu#L3327-L3389)。最小块仍超限、中间分量绝对值达到 3,768,320 或出现非有限值或专用路径返回失败时，调用方用通用路径重算该 DM。部分校准错误会直接抛出异常。排查性能时应核对日志中的 `FFT25 trials` 和 `fallback`，不能仅凭可执行文件名判断。

## 按归档参数运行 X-25

以下 Bash 命令从本目录执行。需要 Linux、CUDA 11.8、NVTX、C++17、GNU Make、Python 3 和两张可见的 RTX 4090。将 `FIL` 设为与[输入 SHA-256](../../experiments/fft25/manifest.json) 匹配的原始观测文件路径，仓库只提供轨道和 DM 表。[构建脚本](build.sh)会同时生成生产版和核验工具。

```bash
set -euo pipefail
export CUDA_DIR="${CUDA_DIR:-/usr/local/cuda-11.8}"
bash build.sh
export LD_LIBRARY_PATH="$PWD/deps/stream/lib:$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PS25_ORIGINAL PS25_NOSCREEN PEASOUP_SEGMENTS
inputs=../../experiments/fft25/inputs
out=$(mktemp -d)
echo "$out"
./bin/peasoup -i "${FIL:?Set FIL to the 00012 observation}" \
  -K "$inputs/n_21_bank.txt" --dm_file "$inputs/n_21_dm_file.txt" \
  --start_sample 0 --nsamples 33554432 --fft_size 33554432 \
  --min_freq 1 --max_freq 1000 --single_precision_harmonic_sums \
  -n 4 -m 8 -t 2 --ram_limit_gb 32 --limit 1000 -p -o "$out" 2>&1 | tee "$out/log"
```
