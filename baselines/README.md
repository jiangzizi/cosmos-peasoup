# 基线快照

原版默认构建用 [Makefile](peasoup/Makefile) 与 [Makefile.inc](peasoup/Makefile.inc)，使用 [原版 dedisp](peasoup/deps/dedisp/) 的接口和库。X-25 的 [build.sh](peasoup-x25/build.sh) 另建自身的 [stream](peasoup-x25/deps/stream/) 版本。两个程序用各自的运行库，Lumen 2 与 X-25 共用库。二进制哈希与来源分别见 [原版](peasoup/source.json) 和 [X-25](peasoup-x25/source.json)。

两份树各自保留默认构建所需的实现与头文件，便于[逐文件核查](../docs/delta.md)。X-25 构建脚本保留编译、插桩与对照代码，移除机器配置的自动加载。历史单机运行脚本、扩展网格、大型测试 XML 和设备调度不随仓库分发。本次三方实验的轨道表和 DM 表各保留一份，位于 [experiments/fft25/inputs](../experiments/fft25/inputs/)。
