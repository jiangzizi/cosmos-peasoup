# Peasoup-X-25 源码对照

Peasoup-X-25 沿用 Peasoup 的输入格式和候选输出接口，在圆轨道搜索中增加了 [`search25`](../baselines/peasoup-x25/include/api25.hpp)。原版按模板依次执行重采样、FFT、谐波求和和峰值检测，X-25 将同一 DM 下的轨道模板交给 GPU 分批处理。

两版的 `src/` 和 `include/` 共有 56 个同路径文件内容一致，11 个文件有改动，X-25 新增 2 个文件。下文比较的是[实测版本](scope.md)之间的累计改动，去色散库单独列出。

## 搜索流程

建议先对照[原版轨道循环](../baselines/peasoup/src/pipeline_multi.cu#L397-L430)和 [X-25 的调用入口](../baselines/peasoup-x25/src/pipeline_multi.cu#L618-L692)，再从 `search25` 进入 CUDA 实现。

```text
pipeline_multi.cu
├── search25                 按工作区容量划分轨道模板
│   └── bank_search25        处理单个模板块，原始峰超限时拆分重算
│       └── fft25::run       校验参数、分组、执行 CUDA Graph、恢复模板编号
├── PeakFinder::unpack25     按模板和谐波层读取原始峰，合并相邻频点
└── HarmonicDistiller        在单条轨道内合并谐波候选
```

[`Trial25`](../baselines/peasoup-x25/include/api25.hpp) 描述轨道角速度、投影半长轴和相位。`Ranges25` 给出各谐波层的频点范围及检测阈值。`search25` 返回的 `Peak25` 记录包含模板编号、谐波层、频点和分数。若专用实现返回 `false`，调用方将使用通用流程重新计算该 DM。

## 专用 CUDA 算子

| 阶段 | 实现 | 主要改动 |
|---|---|---|
| 模板调度 | [search25 和 bank_search25](../baselines/peasoup-x25/src/fft25.cu#L3327-L3389) | 每块最多处理 20,000 条轨道，分块后保留全局模板编号 |
| 重采样 | [延迟编码](../baselines/peasoup-x25/src/fft25.cu#L320-L375) · [FFT 输入](../baselines/peasoup-x25/src/fft25.cu#L515-L581) | 将采样地址计算并入 FFT，减少中间数组读写 |
| 功率计算 | [中间结果编码](../baselines/peasoup-x25/src/fft25.cu#L582-L635) · [上界判定](../baselines/peasoup-x25/src/fft25.cu#L1180-L1216) | 分开保存高低位，使用保守上界筛选频点 |
| 谐波求和 | [频点筛选](../baselines/peasoup-x25/src/fft25.cu#L3210-L3266) · [最终评分](../baselines/peasoup-x25/src/fft25.cu#L2914-L2955) | 合并同一模板内重复的频谱列请求，恢复 FP32 输入后按参考顺序累加 |
| 结果输出 | [峰值排序](../baselines/peasoup-x25/src/fft25.cu#L3299-L3324) | 恢复轨道顺序，按谐波层和频点排序后交给主程序 |

## 通用搜索流程

下表按处理阶段列出两版中路径相同、内容有改动的文件。专用 FFT 只在满足[运行条件](../baselines/peasoup-x25/README.md#支持范围)时启用。其余实现还包含面向其他 FFT 长度和输入格式的优化。

| 文件 | Peasoup | X-25 | 改动 |
|---|---|---|---|
| `pipeline_multi.cu` | [原版](../baselines/peasoup/src/pipeline_multi.cu) | [X-25](../baselines/peasoup-x25/src/pipeline_multi.cu) | 输入分段、工作区复用、专用 FFT 调度及回退 |
| `dedisperser.hpp` | [原版](../baselines/peasoup/include/transforms/dedisperser.hpp) | [X-25](../baselines/peasoup-x25/include/transforms/dedisperser.hpp) | 支持直接读写 GPU 上的去色散数据 |
| `dereddener.hpp` | [原版](../baselines/peasoup/include/transforms/dereddener.hpp) | [X-25](../baselines/peasoup-x25/include/transforms/dereddener.hpp) | 针对特定频谱长度优化红噪声白化 |
| `ffter.hpp` | [原版](../baselines/peasoup/include/transforms/ffter.hpp) | [X-25](../baselines/peasoup-x25/include/transforms/ffter.hpp) | 管理 FFT 工作区、CUDA 流和计算图 |
| `spectrumformer.hpp` | [原版](../baselines/peasoup/include/transforms/spectrumformer.hpp) | [X-25](../baselines/peasoup-x25/include/transforms/spectrumformer.hpp) | 融合频点间插值与归一化 |
| `kernels.h` | [原版](../baselines/peasoup/include/kernels/kernels.h) | [X-25](../baselines/peasoup-x25/include/kernels/kernels.h) | 增加算子接口和各谐波层的频率范围 |
| `kernels.cu` | [原版](../baselines/peasoup/src/kernels.cu) | [X-25](../baselines/peasoup-x25/src/kernels.cu) | 优化输入解码、功率计算和峰值检测 |
| `peakfinder.hpp` | [原版](../baselines/peasoup/include/transforms/peakfinder.hpp) | [X-25](../baselines/peasoup-x25/include/transforms/peakfinder.hpp) | 批量读取原始峰，支持稀疏输出和超限重算 |
| `distiller.hpp` | [原版](../baselines/peasoup/include/transforms/distiller.hpp) | [X-25](../baselines/peasoup-x25/include/transforms/distiller.hpp) | 使用频率索引加速跨 DM 候选合并 |
| `exceptions.hpp` | [原版](../baselines/peasoup/include/utils/exceptions.hpp) | [X-25](../baselines/peasoup-x25/include/utils/exceptions.hpp) | 调整 CUDA 同步和错误检查时机 |
| `xml_util.hpp` | [原版](../baselines/peasoup/include/utils/xml_util.hpp) | [X-25](../baselines/peasoup-x25/include/utils/xml_util.hpp) | 写入同一输出流，减少 XML 字符串复制 |

两套程序分别使用[原版 dedisp](../baselines/peasoup/deps/dedisp/src/dedisp.cu) 和 [X-25 的 stream 库](../baselines/peasoup-x25/deps/stream/src/dedisp.cu)。后者调整了流同步方式，在同一线程和设备上复用去色散临时缓冲区。

## 本地对照

在仓库根目录执行以下命令。前两条命令显示各文件的改动规模，去掉 `--stat` 可查看逐行差异。`git diff --no-index` 发现差异时返回 1。

```bash
git diff --no-index --stat baselines/peasoup/src baselines/peasoup-x25/src
git diff --no-index --stat baselines/peasoup/include baselines/peasoup-x25/include
git diff --no-index baselines/peasoup/deps/dedisp/src/dedisp.cu baselines/peasoup-x25/deps/stream/src/dedisp.cu
```

算子级测试见 [X-25 正确性验证](../baselines/peasoup-x25/README.md#正确性验证)。最终输出的字段比较、排名变化和已知源召回率见 [FFT25 基准测试](../experiments/fft25/README.md)。
