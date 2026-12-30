# 想看 X-25 改了哪几行，应该打开哪个文件？

如果想先了解为什么会快十倍，可以从 [X-25 的说明](../baselines/peasoup-x25/README.md)开始。直接读代码时，建议先把[原版的轨道循环](../baselines/peasoup/src/pipeline_multi.cu#L397-L430)和 [X-25 的同一段](../baselines/peasoup-x25/src/pipeline_multi.cu#L618-L692)放在一起看。原版在循环里逐条调用搜索函数。X-25 先尝试把整张轨道表交给 `search25`。顺着这个函数就能看到最主要的改动。

## 从读入数据到输出候选

两版在 `src/` 和 `include/` 里有 56 个同名文件内容完全相同。下表列出其余 11 个改过的文件和 2 个新增文件，最后一行另列配套的去色散库。这些变化来自多轮开发。

| 想查的问题 | Peasoup | X-25 |
|---|---|---|
| 什么条件下会启用专用 FFT？不满足条件时怎么办？ | [原版](../baselines/peasoup/src/pipeline_multi.cu) | [pipeline_multi.cu](../baselines/peasoup-x25/src/pipeline_multi.cu) |
| 主程序怎样把一组轨道交给 GPU，又怎样取回峰的位置和分数？ | 无此文件 | [api25.hpp](../baselines/peasoup-x25/include/api25.hpp) |
| FFT 在读数据时怎样校正脉冲时间？哪些频点要重新计算？ | 无此文件 | [fft25.cu](../baselines/peasoup-x25/src/fft25.cu) |
| FFT 如何重复使用显存，如何安排不同计算的执行顺序？ | [原版](../baselines/peasoup/include/transforms/ffter.hpp) | [ffter.hpp](../baselines/peasoup-x25/include/transforms/ffter.hpp) |
| 怎样直接在 GPU 上处理各频率通道的到达时间差？ | [原版](../baselines/peasoup/include/transforms/dedisperser.hpp) | [dedisperser.hpp](../baselines/peasoup-x25/include/transforms/dedisperser.hpp) |
| 怎样减弱频谱里缓慢变化的背景噪声？ | [原版](../baselines/peasoup/include/transforms/dereddener.hpp) | [dereddener.hpp](../baselines/peasoup-x25/include/transforms/dereddener.hpp) |
| 如何估计两个频点之间的信号强度，并按噪声大小调整数值？ | [原版](../baselines/peasoup/include/transforms/spectrumformer.hpp) | [spectrumformer.hpp](../baselines/peasoup-x25/include/transforms/spectrumformer.hpp) |
| GPU 怎样把输入转成采样值，再从频谱中找峰？ | [原版](../baselines/peasoup/src/kernels.cu) | [kernels.cu](../baselines/peasoup-x25/src/kernels.cu) |
| 各层谐波分别检查哪一段频率？ | [原版](../baselines/peasoup/include/kernels/kernels.h) | [kernels.h](../baselines/peasoup-x25/include/kernels/kernels.h) |
| 程序如何把 GPU 返回的频点合成候选？峰太多时怎么办？ | [原版](../baselines/peasoup/include/transforms/peakfinder.hpp) | [peakfinder.hpp](../baselines/peasoup-x25/include/transforms/peakfinder.hpp) |
| 怎样按频率快速找到可能重复的候选，并保留关联顺序？ | [原版](../baselines/peasoup/include/transforms/distiller.hpp) | [distiller.hpp](../baselines/peasoup-x25/include/transforms/distiller.hpp) |
| 哪些地方需要等 GPU 完成计算？怎样检查运行错误？ | [原版](../baselines/peasoup/include/utils/exceptions.hpp) | [exceptions.hpp](../baselines/peasoup-x25/include/utils/exceptions.hpp) |
| 怎样减少写出 XML 时反复复制字符串的开销？ | [原版](../baselines/peasoup/include/utils/xml_util.hpp) | [xml_util.hpp](../baselines/peasoup-x25/include/utils/xml_util.hpp) |
| 去色散库在哪些情况下可以重复使用上一批的临时显存？ | [原版](../baselines/peasoup/deps/dedisp/src/dedisp.cu) | [dedisp.cu](../baselines/peasoup-x25/deps/stream/src/dedisp.cu) |

## 怎样在自己的电脑上逐行比较？

在仓库根目录运行下面的命令。前两条列出每个文件改了多少行，去掉 `--stat` 就能看具体代码。第三条直接显示去色散库的改动。这里 Git 返回 1 表示找到了差异。

```sh
git diff --no-index --stat baselines/peasoup/src baselines/peasoup-x25/src
git diff --no-index --stat baselines/peasoup/include baselines/peasoup-x25/include
git diff --no-index baselines/peasoup/deps/dedisp/src/dedisp.cu baselines/peasoup-x25/deps/stream/src/dedisp.cu
```

## 如果怀疑漏掉了一个峰

先看[筛选测试](../baselines/peasoup-x25/tests/check_screen.cu)，它检查分数上界的换算和谐波频点的位置。再看 [cuFFT 对照程序](../baselines/peasoup-x25/tests/ref25.cu)，它单独计算每个频点的参考值。最后看[原始峰比较程序](../baselines/peasoup-x25/tests/compare_native.cpp)，检查合并相邻峰之前，两套计算交出的记录是否逐字节相同。

这些程序都需要 GPU。用 CPU 运行 `python3 -B review/fft25.py` 可以比较最终导出的 1,000 条候选，但看不到在此前被排除的峰。
