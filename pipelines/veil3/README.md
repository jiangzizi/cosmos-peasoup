# Lumen Orbit Veil 3 · 源码阅读顺序

1. [时间划分、方向权重与屏蔽](src/arc_base.py)和[原始通道处理](src/v3_cache.py)。
2. [GPU 轨道保留与双夜配对](src/v3_paths.cu)、[单解对照与输出压缩](src/v3_scan.py)、[基准和全频候选选择](src/v3_select.py)。
3. [双晚相干精排](src/v3_fit.py)、[高次谐波精排](src/v3_polish.py)和[补充搜索](src/v3_harm.py)。
4. [锁定候选](src/v3_lock.py)、[相位复核](src/v3_confirm.py)、[整批统计](src/v3_test.py)及[独立复算](src/v3_verify.py)。

核验包保留了原有模块名，便于按哈希对照。对应实验材料在 [experiments/veil3](../../experiments/veil3/README.md)。请从仓库根目录运行 `python3 -B review/veil3.py`，需要检查原始相对路径时加 `--stage scratch/veil3`。临时目录内会组装 src、input 和 results；正式代码与历史结果不相互写入。

bench/veil3_replay.sh 是原搜索的串行执行清单。完整 GPU 复跑需要独立干净的输出目录、本地观测、LUMEN_DATA_ROOT、ORBIT_CACHE 和原 GPU 依赖。旧记录的锁定摘要只用于审核此次归档，不能直接用于证明新一轮搜索。
