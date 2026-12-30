# Terzan 5 · 搜索程序与实验证据

先选核验问题。**Peasoup、Peasoup-X-25 与 Lumen 2** 有同一工作负载上的三方对照。**Lumen Orbit Veil 3** 有独立的双夜多轨道实验。两组的搜索空间、统计量和结论不同。当前记录不支持确认新脉冲星。

| 想核验什么 | 从哪里看 | 证据与边界 |
|---|---|---|
| Peasoup 到 X-25 改了什么 | [加速原理与实测](baselines/peasoup-x25/README.md) · [源码差异索引](docs/delta.md) | 逐文件对照主流程、CUDA 内核、头文件、去色散库 |
| X-25 与 Lumen 2 怎样关联 | [生成链](pipelines/lumen2/README.md) | 从 X-25 生成两个阶段的六个文件，比对历史 SHA-256 |
| 三路结果是否可比 | [FFT25 说明](experiments/fft25/README.md) | 逐条重评 00012 候选，重算等预算弱注入召回。计时沿用历史记录 |
| 多保留轨道是否有用 | [Veil 3 核验范围](experiments/veil3/README.md) | 两个已知频段和两个方向的四项局部回收，与全频筛查分开 |
| 哪些结论可以从 Git 独立得到 | [版本和材料清单](docs/scope.md) | 明确外部依赖、未覆盖的实验和权限边界 |

## 从干净副本开始

安装 Python 3.11 或更新版本和 NumPy。已有依赖时，只需运行最后一条命令。复核使用 CPU，临时文件写入系统临时目录。

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B review/check.py
```

已持有两份原始代码归档时，执行 `python3 -B review/check.py --archives /path/to/archives`，按[归档指纹](docs/artifacts.json)校验后复核原始 XML 和 Veil 的逐频道数组。两种检查都不下载数据，也不调用 GPU。详细输出由 `review/fft25.py` 和 `review/veil3.py` 分别提供。

## 目录约定

```text
baselines/    peasoup/        实测原版所需的上游文件，附原版 dedisp
              peasoup-x25/    独立实现快照，附 stream 去色散库和核验代码
pipelines/    lumen2/         Lumen 1 生成步骤和 Lumen 2 实现
              veil3/          双夜搜索、别名检查和原版统计核验代码
experiments/  fft25/          单文件实测、弱注入、输入参数和逐条候选
              veil3/          双夜实验的配置、锁定名单、复振幅和预期结果
review/                       CPU 核验入口与临时工作目录组装
docs/                         来源、差异索引、归档和文件校验清单
```

为便于逐行审阅，已归档实验所用的同一份源文件只在相应版本中存放一次。两套基线使用同样的相对路径，可直接打开对应文件。修改一轮实验时，保留旧的锁定版本及其证据，另建实验目录，避免覆盖原输出。原始观测、私有配置和大体积中间数组留在 Git 之外。
