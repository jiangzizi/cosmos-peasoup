# 为什么这里有两份 Peasoup？

我们想知道，在搜索同一批轨道、使用同一个检测标准的情况下，能把 Peasoup 加速多少。为此保留了两次实测各自用到的源码。两个目录的文件布局基本相同，便于把同一个函数放在一起读。

| 目录 | 里面有什么 | 从哪里开始读 |
|---|---|---|
| [peasoup](peasoup/) | 原版 Peasoup 默认构建需要的源码、头文件和去色散库 | [逐条轨道搜索的循环](peasoup/src/pipeline_multi.cu#L397-L430) |
| [peasoup-x25](peasoup-x25/) | 在原版基础上做过多轮加速的版本，以及检查计算结果的测试程序 | [X-25 怎样把搜索从 858 秒缩短到 83 秒](peasoup-x25/README.md) |

**比较速度时，要分别运行这两份程序。** 即使关掉 X-25 的专用 FFT，它仍会使用改过的找峰和候选合并代码。两版还各自带了一套 `libdedisp`。这个库负责把不同接收频率上先后到达的脉冲对齐。构建原版时看 [Makefile.inc](peasoup/Makefile.inc) 里的 `DEDISP_DIR`，X-25 的 [build.sh](peasoup-x25/build.sh) 会编译本目录的 [stream 库](peasoup-x25/deps/stream/)。

[实验目录](../experiments/fft25/README.md)保存了两版共用的轨道表、色散参数表和各自的候选名单。[版本说明](../docs/scope.md)记录了源码出处、当时运行的程序和库，以及仓库没有收录的文件。
