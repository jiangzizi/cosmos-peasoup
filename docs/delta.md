# 从原版 Peasoup 到 X-25

两份默认构建源码与头文件合计有 56 个同路径文件内容一致，另有 11 个改动和 2 个新增。下表是整棵实测树之间的差异，包含早期优化累积，无法据此将所有变化归因于 X-25 最后一次迭代。去色散依赖另列。

|原版|X-25|检查重点|
|:--|:--|:--|
|新增|[src/fft25.cu](../baselines/peasoup-x25/src/fft25.cu)|专用 FFT、上界筛选与精确复算|
|新增|[include/api25.hpp](../baselines/peasoup-x25/include/api25.hpp)|主流程与专用算子的接口|
|[src/pipeline_multi.cu](../baselines/peasoup/src/pipeline_multi.cu)|[src/pipeline_multi.cu](../baselines/peasoup-x25/src/pipeline_multi.cu)|输入、调度、快速路径和回退|
|[src/kernels.cu](../baselines/peasoup/src/kernels.cu)|[src/kernels.cu](../baselines/peasoup-x25/src/kernels.cu)|解码、功率计算与峰搜索内核|
|[include/kernels/kernels.h](../baselines/peasoup/include/kernels/kernels.h)|[include/kernels/kernels.h](../baselines/peasoup-x25/include/kernels/kernels.h)|内核接口和谐波频带范围|
|[include/transforms/dedisperser.hpp](../baselines/peasoup/include/transforms/dedisperser.hpp)|[include/transforms/dedisperser.hpp](../baselines/peasoup-x25/include/transforms/dedisperser.hpp)|设备端去色散调用|
|[include/transforms/dereddener.hpp](../baselines/peasoup/include/transforms/dereddener.hpp)|[include/transforms/dereddener.hpp](../baselines/peasoup-x25/include/transforms/dereddener.hpp)|白化路径|
|[include/transforms/distiller.hpp](../baselines/peasoup/include/transforms/distiller.hpp)|[include/transforms/distiller.hpp](../baselines/peasoup-x25/include/transforms/distiller.hpp)|候选归并及顺序|
|[include/transforms/ffter.hpp](../baselines/peasoup/include/transforms/ffter.hpp)|[include/transforms/ffter.hpp](../baselines/peasoup-x25/include/transforms/ffter.hpp)|FFT 工作区与流|
|[include/transforms/peakfinder.hpp](../baselines/peasoup/include/transforms/peakfinder.hpp)|[include/transforms/peakfinder.hpp](../baselines/peasoup-x25/include/transforms/peakfinder.hpp)|稀疏与密集路径、候选解包|
|[include/transforms/spectrumformer.hpp](../baselines/peasoup/include/transforms/spectrumformer.hpp)|[include/transforms/spectrumformer.hpp](../baselines/peasoup-x25/include/transforms/spectrumformer.hpp)|插值与归一化|
|[include/utils/exceptions.hpp](../baselines/peasoup/include/utils/exceptions.hpp)|[include/utils/exceptions.hpp](../baselines/peasoup-x25/include/utils/exceptions.hpp)|CUDA 同步和错误检查|
|[include/utils/xml_util.hpp](../baselines/peasoup/include/utils/xml_util.hpp)|[include/utils/xml_util.hpp](../baselines/peasoup-x25/include/utils/xml_util.hpp)|XML 输出序列化|
|[dedisp.cu](../baselines/peasoup/deps/dedisp/src/dedisp.cu)|[dedisp.cu](../baselines/peasoup-x25/deps/stream/src/dedisp.cu)|流同步与临时工作区|

在仓库根目录可直接执行以下命令。Git 遇到内容差异时按约定返回 1。

```sh
git diff --no-index --stat baselines/peasoup/src baselines/peasoup-x25/src
git diff --no-index --stat baselines/peasoup/include baselines/peasoup-x25/include
git diff --no-index baselines/peasoup/deps/dedisp/src/dedisp.cu baselines/peasoup-x25/deps/stream/src/dedisp.cu
```

核心差异核对完后，读 [原始峰交叉检查](../baselines/peasoup-x25/tests/compare_native.cpp)、[cuFFT 对照](../baselines/peasoup-x25/tests/ref25.cu)和[筛选测试](../baselines/peasoup-x25/tests/check_screen.cu)。这些是 GPU 核验源码。本仓库的轻量复算只核对已导出候选的 19 个字段，不能据此证明每个内部浮点值相同。
