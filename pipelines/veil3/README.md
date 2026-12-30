# Lumen Orbit Veil 3

**Lumen Orbit Veil 3** 是面向多次观测的双星脉冲星搜索程序。对于仅在部分时段可见的信号，单次观测中得分最高的轨道可能无法解释其他观测。Veil 3 为同一频率保留多组轨道参数，先跨观测配对，再联合拟合自转频率和轨道参数。

Veil 3 独立处理观测数据，无需先运行 Peasoup 或 Lumen 2。当前实现用于[双夜搜索实验](../../experiments/veil3/README.md)，固定了输入文件、波束权重和观测时间。迁移到新数据时需要同步更新这些配置。

## 搜索流程

| 阶段 | 实现 | 功能 |
|---|---|---|
| 数据预处理 | [v3_cache.py](src/v3_cache.py) · [arc_base.py](src/arc_base.py) | 按通道归一化并去色散，按目标方向合并波束，划分拟合和复核时段 |
| 轨道搜索 | [v3_base.py](src/v3_base.py) · [v3_paths.cu](src/v3_paths.cu) | 分组保留候选轨道，比较整段与部分时段的得分，跨观测匹配轨道 |
| 联合拟合 | [v3_fit.py](src/v3_fit.py) · [v3_polish.py](src/v3_polish.py) | 搜索两次观测间可能的轨道周数，最多使用 8 个谐波细化轨道模型 |
| 候选筛选 | [v3_pool.py](src/v3_pool.py) · [v3_lock.py](src/v3_lock.py) | 合并不同搜索方法的输出，检查色散、子带响应及已知源混叠，固定候选参数 |
| 统计检验 | [v3_confirm.py](src/v3_confirm.py) · [v3_test.py](src/v3_test.py) | 按固定参数提取留出时段的信号，计算单条候选及整批候选的检验结果 |

### 轨道保留策略

`K` 表示每晚在每组自转频率和 DM 下保留的轨道数量。`K=1` 只保留得分最高的轨道，作为对照。`K=183` 按 61 个轨道角速度和 3 档速度分组，每组保留一条轨道。分组可以避免得分相近的同类轨道占据全部名额。

两晚配对时，GPU 同时检查自转频率、轨道角速度和速度分组的差异。通过配对的轨道再进入联合拟合。评分会降低只在一晚有明显响应的候选的排名。具体分组和配对规则见[实验协议说明](../../docs/veil3-protocol.md)。

## 快速开始

### 离线验证

在仓库根目录安装 [Python 依赖](../../requirements.txt)，执行以下命令即可在 CPU 上重算双夜实验结果。指定 `--stage` 后，脚本会将源码、观测信息和历史结果保存在新目录中，便于逐步检查。省略此参数时使用临时目录。

```bash
python3 -B review/veil3.py --stage scratch/veil3
```

在 `scratch/veil3/results/veil3/` 下，可以通过 `id` 关联三个阶段的输出。`selection.csv` 包含筛选得分和排除原因，`locked.csv` 记录复核前固定的参数，`tested.csv` 给出两晚的得分与检验结果。各列的含义及实测结果见[双夜实验报告](../../experiments/veil3/README.md)。

### GPU 搜索

完整搜索依赖 Linux、CUDA 11.8、支持 `sm_89` 的 GPU、NumPy、支持 CUDA 的 PyTorch 和原始观测文件。[运行脚本](bench/veil3_replay.sh)使用单张 GPU 顺序执行所有阶段，程序会先核对[观测清单](../../experiments/veil3/input/observations.json)中的文件名、文件大小和校验值。

从仓库根目录准备独立的运行目录。下列命令复制本轮搜索依赖的配置和历史结果，排除本轮已有的输出，避免覆盖归档。

```bash
set -e
mkdir -p scratch
mkdir scratch/veil3-run
cp -R pipelines/veil3/src pipelines/veil3/bench experiments/veil3/input scratch/veil3-run/
mkdir scratch/veil3-run/results
cp -R experiments/veil3/results/{13,21,arc,veil} scratch/veil3-run/results/
cp experiments/veil3/results/*.cache.json scratch/veil3-run/results/
cd scratch/veil3-run
```

设置 `LUMEN_DATA_ROOT` 后，按下表放置七份原始观测。文件路径由 [common.py](src/common.py) 解析，`input/` 相对于本次运行目录。

| 波束 | 观测日期（2025 年） | 数据目录 |
|---|---|---|
| 00037 | 4 月 13 日、21 日 | `input/` |
| 00044 | 4 月 13 日、21 日 | `$LUMEN_DATA_ROOT/runs/core37x44/` |
| 00027 | 4 月 13 日、21 日 | `$LUMEN_DATA_ROOT/datasets/Table6_Sheet2_nearest_beams_20261210/` |
| 00012 | 4 月 21 日 | `$LUMEN_DATA_ROOT/datasets/peasoup/0012/` |

将 `ORBIT_CACHE` 指向尚未创建的缓存目录。脚本会在该目录中保存去色散后的时间序列，并将搜索结果写入 `results/veil3/`。

```bash
export LUMEN_DATA_ROOT=/path/to/data
export ORBIT_CACHE="$PWD/cache"
CUDA_VISIBLE_DEVICES=0 bash bench/veil3_replay.sh
```

[离线验证程序](src/v3_verify.py)使用原实验的文件校验值。重新执行搜索会生成新的候选记录和时间戳，请将新结果与原实验分开保存。
