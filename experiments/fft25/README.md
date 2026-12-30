# FFT25 三方对照

在仓库根目录用 `python3 -B review/fft25.py` 离线复核，只需 Python 和 NumPy。若持有三份原始 XML，可加 `--xml-root DIR`，其中 DIR 包含 `peasoup_full/`、`x25_v3/`、`timed_final/`，各有一份 `overview.xml`。程序会再核验原 XML 哈希、候选序号、字段顺序和全部数值文本。默认的 `xml_checked: false` 表明本次只读仓库内的逐行导出。

**真实观测。** 共用 2025 年 4 月 21 日波束 00012 的前 2²⁵ 点、20,000 条圆轨道、20 档 DM（237.5 至 239.4）。Peasoup 和 X-25 阈值为 8，Lumen 2 的排序阈值为 6.5。原实验采用两张 RTX 4090，Lumen 2 运行配置为 `LM_CONFIG=6`。运行标签 `x25_v3` 指 Peasoup-X-25。Lumen 2 的 XML 沿用 Lumen-1 标记，应按 [manifest.json](manifest.json) 的二进制哈希区分。

[候选表](candidates/)逐行保留 XML 的 19 个字段，第一行数据为第 1 名。Peasoup 与 X-25 含重复项的候选集合一致，同位置相符 998/1,000，仅第 845、846 名同分互换。这项检查不覆盖 GPU 内部浮点值。[评分函数](phase_score.py)取自原 `ref/bench/real_score.py`，对 [n21 参考模型](n21.json) 要求基频相干振幅至少 0.70、DM 偏差至多 0.75。逐源复算与 [known_sources.csv](known_sources.csv) 比较后汇总到 [full.csv](full.csv) 的口径，三者前 1,000 名均为 9/22，参考 DM 在扫描范围内的子集均为 8/15。计时一栏仅核对归档数字，没有重跑 GPU 计时。

**弱注入。** 从 [weak_by_signal.csv](weak_by_signal.csv) 的 8 组共 768 条注入排名，结合原注入 XML 的候选数，复算 [分组表](weak_by_group.csv) 与 [总表](weak.csv)。名义信噪比 6、7、8、9 共 512 条。每组名额上限为 100 时，三者实际复核 471、471、800 条。每组按最短名单截断到共同预算后，三者各复核 471 条，分别命中 43、43、95 条弱注入。`x25_low` 是阈值降至 5.9 的额外对照。此处复核从已有逐条排名开始，不重做注入或注入相位匹配。
