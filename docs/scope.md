# 版本与数据说明

Cosmos Peasoup 提供搜索程序、基准测试配置和离线验证工具。源码按实现组织，实验数据按测试任务组织。同一套算子可以用于不同搜索任务，性能和召回率则对应具体的数据集、硬件和搜索参数。

## 源码版本

| 模块 | 版本来源 | 仓库内容 |
|---|---|---|
| [Peasoup](../baselines/peasoup/source.json) | [ewanbarr/peasoup@e37cd9e](https://github.com/ewanbarr/peasoup/tree/e37cd9e32c56cd590cfcdf36d126164c393d906c) 和 [vishnubk/dedisp@2573749](https://github.com/vishnubk/dedisp/tree/25737499ba765dd2f48cd78c7ecf7301b440ee45) | 默认构建所需的三个源文件、头文件、去色散库和构建配置 |
| [Peasoup-X-25](../baselines/peasoup-x25/source.json) | `Peasoup-Lumen-2.zip` 中的 `ref/x25` | 搜索源码、stream 去色散库、构建脚本和 GPU 测试 |
| [Lumen 2](../pipelines/lumen2/source.json) | 由本仓库的 X-25 依次生成 Lumen 1 和 Lumen 2 | 源码生成脚本、弱信号检测算子、候选合并代码和测试 |
| [Lumen Orbit Veil 3](../pipelines/veil3/source.json) | `Lumen-Orbit-Veil-3.zip` | 双夜轨道搜索、候选筛选、统计检验和离线验证程序 |

X-25 使用实测源码快照，与另一份归档中的 `px160/Peasoup-X-25` 逐文件核对过。当前没有可确认的独立上游提交号。构建脚本已移除对原服务器环境配置的自动加载。Veil 3 通过 `LUMEN_DATA_ROOT` 指定数据根目录，使用当前 Python 环境。

### 实测程序识别

各模块的 `source.json` 记录了程序和依赖库的完整 SHA-256。下表列出前 8 位，便于和 [FFT25 运行记录](../experiments/fft25/manifest.json)交叉检查。

| 实现 | 可执行文件 | `libdedisp` | 运行标识 |
|---|---|---|---|
| Peasoup | `be177ad8` | `f72bbddd` | `peasoup_full` |
| Peasoup-X-25 | `4059384f` | `9b260c80` | `x25_v3` |
| Lumen 2 | `ce1c0977` | `9b260c80` | `timed_final`，`LM_CONFIG=6` |

Lumen 2 的 XML 保留了 `Lumen-1` 标签，版本以运行记录和程序校验值为准。早期单卡实验的 284.47 秒来自 X-00，本仓库报告的 X-25 耗时为双卡实测的 82.53 秒。

## 离线验证

在仓库根目录使用 Python 3.11 或更高版本和 NumPy 2.x。以下命令只读取本地文件，无需访问观测服务器或使用 GPU。

```bash
python3 -m pip install -r requirements.txt
python3 -B review/check.py
```

| 入口 | 验证内容 |
|---|---|
| [review/check.py](../review/check.py) | 根据 [SHA256SUMS](SHA256SUMS) 校验文件内容，依次执行以下三项检查 |
| [review/sources.py](../review/sources.py) | 核对基线版本、DM 列表和轨道模板，重新生成并检查 Lumen 的 6 个源文件 |
| [review/fft25.py](../review/fft25.py) | 检查导出候选的 19 个字段，用参考模型重算已知源排名，根据注入信号排名统计命中数 |
| [review/veil3.py](../review/veil3.py) | 核对复查前确定的 25 个文件，重算已知频段测试和 262,144 组随机化检验的结果 |

### 使用完整归档

如持有原始压缩包，将 `Peasoup-Lumen-2.zip` 和 `Lumen-Orbit-Veil-3.zip` 放入同一目录，运行以下命令。

```bash
python3 -B review/check.py --archives /path/to/archives
```

程序先按 [artifacts.json](artifacts.json) 核对归档，再读取三份原始 XML、四份 Veil 3 分通道数组和一份随机化结果数组。验证成功时，输出中的 `original XML checked` 和 `channel arrays checked` 均为 `True`。只使用 Git 仓库时，这两项显示 `False`。

## 数据范围

**FFT25**　仓库提供[搜索参数](../experiments/fft25/inputs/)、[候选表](../experiments/fft25/candidates/)和[逐条注入排名](../experiments/fft25/weak_by_signal.csv)。离线验证从保存的候选和排名开始。重新计时或生成注入信号需要原始观测和 GPU 环境。

**Veil 3**　仓库提供[观测清单](../experiments/veil3/input/observations.json)、[候选参数](../experiments/veil3/results/veil3/locked.csv)和两晚的分段复振幅。数据覆盖 2025 年 4 月 13 日和 21 日。[协议说明](veil3-protocol.md)列出数据划分、候选选取和统计方法。原始协议和校验记录保留不变。完整搜索需要另备七份观测，配置见 [Veil 3 运行说明](../pipelines/veil3/README.md)。

仓库不分发原始望远镜观测、完整压缩包、私有下载链接和服务器作业脚本。文件校验用于确认内容一致，独立观测验证需要另行开展。

## 许可

源码保留上游版权声明。原版 Peasoup 和 X-25 的许可分别见 [Peasoup LICENSE](../baselines/peasoup/LICENSE) 和 [X-25 LICENSE](../baselines/peasoup-x25/LICENSE)。仓库未对所有代码及观测数据统一授予许可。
