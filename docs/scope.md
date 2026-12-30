# 版本边界与来源

| 材料 | 本仓库的处理 | 原因 |
|---|---|---|
| [Peasoup](../baselines/peasoup/source.json) | [ewanbarr/peasoup 固定提交](https://github.com/ewanbarr/peasoup/tree/e37cd9e32c56cd590cfcdf36d126164c393d906c) 的默认构建子集 | 从实测机只读 Git 对象导出，直接保留默认构建的三个翻译单元、include、Makefile、Makefile.inc 和 LICENSE。三个关键文件与实测记录的哈希一致 |
| [原版 dedisp](../baselines/peasoup/deps/dedisp/src/dedisp.cu) | [vishnubk/dedisp 固定提交](https://github.com/vishnubk/dedisp/tree/25737499ba765dd2f48cd78c7ecf7301b440ee45) 的源码、接口和构建文件 | 原版工作树的动态库与实测加载库哈希一致。排除 SVN 元数据和临时备份 |
| [Peasoup-X-25](../baselines/peasoup-x25/source.json) | 实测三方包的 ref/x25，另一份 px160/Peasoup-X-25 逐文件对照。以文件哈希锁定 | 本地交付树没有足够证据指定独立上游提交。保留 src、include、deps/stream、构建脚本和测试源码。测试内 X-11 是对照夹具 |
| [Lumen 2](../pipelines/lumen2/source.json) | 保留生成器、检测器、编译与测试源文件 | 依赖 X-25。中间的 Lumen 1 文件可重建，无须重复提交源码树或目标文件 |
| [Veil 3](../pipelines/veil3/source.json) | 保留本次用到的 v3 和共享源码、发现日元数据、25 项锁定文件与轻量证据 | 运行不需要安装 Peasoup 或 X-25。K=1 是 Veil 3 内部消融实验 |
| 旧 FFT25、X-00 至 X-24、Orion 与探索性版本 | 暂不设独立实现目录 | 早期单卡 284.47 秒对应 X-00。不能代替双卡 X-25，机器上的其他旧源码也不能冒充原版 |
| 多卡 ordered、ordered_retry、分片调度 | 另有调度与主机归并逻辑，本次不收录 | 若要评审大规模搜索，单建实验，记录主机补丁、重试策略、分块范围与覆盖证据 |
| 私有云盘、原始观测、凭据、机器作业脚本、历次压缩包 | 排除 | 只登记需要的输入摘要。没有纳入留出观测、其验证结果或远端作业控制 |

## 确认版本的方法

原版实测可执行文件的 SHA-256 以 `be177ad8` 开头，X-25 为 `4059384f`，Lumen 2 为 `ce1c0977`。原版库为 `f72bbddd`，X-25 与 Lumen 2 的配套库均为 `9b260c80`。精确值在各自的 source.json。两个目录的 Git tree 记录指向上游完整提交，仓库只提取必要子集。版本名、XML 内部历史标记和本地目录名都不能单独证明身份。

两套基础库按原目录保留，X-25 与 Lumen 的构建脚本去掉特定主机的配置加载行。Veil 3 的 common.py 将主机绝对路径改成 LUMEN_DATA_ROOT 环境变量，bench/env.sh 使用当前 Python 环境。source.json 登记对应原文件哈希。已核验这些改动不在 Veil 原锁定文件内。仅做过 CPU 复算及 Lumen 源文件重建，本仓库没有重新编译或计时 GPU 实现。上游源内的版权和许可声明、[Peasoup LICENSE](../baselines/peasoup/LICENSE) 与 [X-25 LICENSE](../baselines/peasoup-x25/LICENSE) 均保留。仓库未对全部代码或科研数据统一另授许可。

## 证据分级

普通副本能从三方的 19 字段候选 CSV 重算匹配，从注入排名重算统计，从双夜搜索区间记录重算相干性，并从两份分段复振幅重算候选和对照的反号比例。增强模式需要同一目录中的 `Peasoup-Lumen-2.zip` 和 `Lumen-Orbit-Veil-3.zip`，仅读取指纹相符的指定成员。它增加三份原 XML 的逐字段核对，以及四份逐频道数组和反号分布数组的核验。两级均不重放原始望远镜采样。清单可检查对象的一致性，不能证明采集时间或替代第三方独立观测。
