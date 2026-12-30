# 仓库里有哪些材料？能用它们检查什么？

只下载 GitHub 仓库，就可以回答三个问题。X-25 和原版交出的候选是否相同？让人看同样多的候选，Lumen 2 能多找回多少条人工信号？Veil 3 挑出的第一名能否通过事先定好的检验？如果想从望远镜的原始采样开始重新搜索，还需要观测文件和 GPU。

## 手头的文件够做哪一步？

| 手头有什么 | 可以检查什么 | 在仓库根目录运行 |
|---|---|---|
| GitHub 仓库与 [Python 依赖](../requirements.txt) | 从源码生成 Lumen 2，比较候选表，重算已知源和弱信号的命中数，重做 Veil 3 的统计检验 | `python3 -B review/check.py` |
| 另有两份原始压缩包 | 在上面几项之外，逐条核对三份原始 XML，并检查 Veil 3 各接收频率上的信号和随机试验结果 | `python3 -B review/check.py --archives /path/to/archives` |
| 另有原始观测和匹配的 GPU 环境 | 重新运行搜索、测量耗时、比较 GPU 中间结果 | 参考 [X-25 运行说明](../baselines/peasoup-x25/README.md)和 [Veil 3 运行说明](../pipelines/veil3/README.md) |

第二行需要把 `Peasoup-Lumen-2.zip` 和 `Lumen-Orbit-Veil-3.zip` 放进同一个目录。程序按[文件校验值](artifacts.json)检查两份压缩包，再读取指定的文件。仓库没有附带压缩包、望远镜原始观测、私人云盘链接、机器登录配置或控制服务器作业的脚本。项目报告的 GPU 耗时来自原实验记录，用 CPU 复算不会产生新的计时。

## 当时运行的是哪个版本？

| 程序 | 来源和保留的内容 |
|---|---|
| [Peasoup](../baselines/peasoup/source.json) | 取自 [ewanbarr/peasoup 的 e37cd9e](https://github.com/ewanbarr/peasoup/tree/e37cd9e32c56cd590cfcdf36d126164c393d906c)。保留默认构建用的三个源文件、头文件、构建文件和许可。去色散库取自 [vishnubk/dedisp 的 2573749](https://github.com/vishnubk/dedisp/tree/25737499ba765dd2f48cd78c7ecf7301b440ee45) |
| [Peasoup-X-25](../baselines/peasoup-x25/source.json) | 取自原实验压缩包里的 `ref/x25`，并与另一份保存的源码逐文件比较过。没有可确认的独立上游提交号。保留了配套的去色散库和 GPU 测试代码 |
| [Lumen 2](../pipelines/lumen2/source.json) | 从本仓库的 X-25 源码生成。保留生成脚本、检测算法和测试代码。XML 里仍沿用旧标签 `Lumen-1`，本次运行配置为 `LM_CONFIG=6` |
| [Veil 3](../pipelines/veil3/source.json) | 使用自己的双夜搜索代码。保存了观测信息、候选表、分段信号，以及复查前确定的 25 个文件的校验值。这里的 `K=1` 指每晚只留一条轨道的设置 |

如果需要确认两次运行用的是不是同一个程序，可以比较各目录 `source.json` 里记录的 SHA-256。它给文件内容生成一串校验值，哪怕只改一个字节也能查出来。[实验记录](../experiments/fft25/manifest.json)里保存了对应的程序校验值。请注意，早期单卡实验的 284.47 秒属于 X-00。本次 X-25 的 82.53 秒来自双卡实验。

## 为了在其他电脑上使用，改了哪些文件？

X-25 和 Lumen 2 的构建脚本不再自动读取原服务器配置。Veil 3 用环境变量 `LUMEN_DATA_ROOT` 指定数据目录，并使用当前 Python 环境。这两处 Veil 3 改动都在实验前固定的 25 个文件之外。[实验协议](../experiments/veil3/results/veil3/protocol.md)和[运行脚本使用的副本](../pipelines/veil3/bench/veil3_protocol.md)保留了原文，便于逐字节核对。[实验说明](../experiments/veil3/README.md)用实际候选解释了协议中的检验规则。

[SHA256SUMS](SHA256SUMS) 记录了仓库中除清单自身以外的文件校验值。它能帮你发现文件变化，不能证明观测时间或天体身份。源码保留了原有版权声明，许可条款见 [Peasoup LICENSE](../baselines/peasoup/LICENSE) 和 [X-25 LICENSE](../baselines/peasoup-x25/LICENSE)。仓库没有给所有代码和观测数据另行指定统一许可。
