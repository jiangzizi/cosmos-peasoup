#pragma once
#include <algorithm>
#include "cuda.h"
#include "cufft.h"
#include "data_types/timeseries.hpp"
#include "utils/exceptions.hpp"

#ifdef PEASOUP_EXPERIMENTAL_N26_FUSION
#include <cstring>
#include <map>
#include <vector>
#include <kernels/kernels.h>
#endif

class CuFFTer {
protected:
  cufftHandle fft_plan;
  unsigned int size; 
  CuFFTer(void):fft_plan(0),size(0){}
  unsigned int get_size(void){return size;}


public:
  double get_resolution(float tsamp){
    return (double) 1.0/(size * tsamp);
  }
  
  virtual unsigned int get_output_size(void){
    return size/2+1;
  }

  virtual ~CuFFTer(){
    if(fft_plan !=0){
      cudaDeviceSynchronize();
      cufftDestroy(fft_plan);
    }
  }

};

class CuFFTerC2C: public CuFFTer {
public:
  CuFFTerC2C(unsigned int size, unsigned int batch=1)
    :CuFFTer()
  {
    this->size = size;
    cufftResult error = cufftPlan1d(&fft_plan, size, CUFFT_C2C, batch);
    ErrorChecker::check_cufft_error(error);
  }
  
  void execute(cufftComplex* input, cufftComplex* output, int direction)
  {
    cufftResult error = cufftExecC2C(fft_plan, input, output, direction);
    ErrorChecker::check_cufft_error(error);
  }
  
  unsigned int get_output_size(void){
    return size;
  }
};

class CuFFTerR2C: public CuFFTer {
  float* workspace = nullptr;
  cudaStream_t cache_stream = nullptr;
  size_t prior_cache_limit = 0;

#ifdef PEASOUP_EXPERIMENTAL_N26_FUSION
  cufftComplex* twiddles = nullptr;
  std::map<std::pair<float*,cufftComplex*>, cudaGraphExec_t> fused_graphs;
  bool fusion_available = true;

  cudaGraphExec_t capture_packed_transform(float* input, cufftComplex* output)
  {
    if (cudaStreamBeginCapture(cache_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
      return nullptr;
    const auto fft_status = cufftExecR2C(fft_plan, input, output);
    cudaGraph_t graph = nullptr;
    const auto capture_status = cudaStreamEndCapture(cache_stream, &graph);
    if (capture_status != cudaSuccess || fft_status != CUFFT_SUCCESS || !graph) {
      if (graph)
        cudaGraphDestroy(graph);
      return nullptr;
    }

    cudaGraphExec_t exec = nullptr;
    size_t count=3;
    cudaGraphNode_t nodes[3],final=nullptr;
    if(cudaGraphGetNodes(graph,nodes,&count)==cudaSuccess && count==3) {
      unsigned stages=0;
      for(auto node:nodes) {
        CUDA_KERNEL_NODE_PARAMS params{};
        size_t children=0;
        if(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),&params)!=CUDA_SUCCESS ||
           !params.kernelParams || cudaGraphNodeGetDependentNodes(node,nullptr,&children)!=cudaSuccess) break;
        void* pair[2];
        std::memcpy(pair,params.kernelParams[0],sizeof(pair));
        if(params.gridDimX==32769 && params.blockDimX==256 && children==0 &&
           pair[0]==workspace && pair[1]==output) {final=node;stages|=4;}
        else if(params.gridDimX==2048 && params.blockDimX==2 && children==1) {
          if(pair[0]==input && pair[1]==output) stages|=1;
          if(pair[0]==output && pair[1]==workspace) stages|=2;
        }
      }
      if(stages!=7) final=nullptr;
    }
    if (final && cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess) {
      if (!twiddles) {
        if (cudaMalloc(&twiddles, ((1u << 23) + 1ull) * sizeof(cufftComplex)) == cudaSuccess) {
          for (auto node : nodes)
            if (node != final && cudaGraphNodeSetEnabled(exec, node, 0) != cudaSuccess)
              throw std::runtime_error("Disabling N26 FFT graph node failed");
          device_seed_n26_twiddles(reinterpret_cast<cufftComplex*>(workspace), cache_stream);
          if (cudaGraphLaunch(exec, cache_stream) != cudaSuccess ||
              cudaMemcpyAsync(twiddles, output, ((1u << 23) + 1ull) * sizeof(cufftComplex),
                              cudaMemcpyDeviceToDevice, cache_stream) != cudaSuccess ||
              cudaStreamSynchronize(cache_stream) != cudaSuccess)
            throw std::runtime_error("Generating N26 twiddle table failed");
          for (auto node : nodes)
            if (node != final && cudaGraphNodeSetEnabled(exec, node, 1) != cudaSuccess)
              throw std::runtime_error("Restoring N26 FFT graph node failed");
        }
      }
      if (!twiddles || cudaGraphNodeSetEnabled(exec, final, 0) != cudaSuccess) {
        cudaGraphExecDestroy(exec);
        exec = nullptr;
      }
    }
    cudaGraphDestroy(graph);
    return exec;
  }

public:
  bool execute_fused_power(float* input, cufftComplex* output, float* power,
                           float mean, float sigma)
  {
    if (std::getenv("PS_NO_FUSE") || !fusion_available || !cache_stream)
      return false;
    const auto key = std::make_pair(input, output);
    auto found = fused_graphs.find(key);
    if (found == fused_graphs.end()) {
      int version = 0;
      if (cufftGetVersion(&version) != CUFFT_SUCCESS || version != 10900)
        return fusion_available = false;
      auto graph = capture_packed_transform(input, output);
      if (!graph) {
        cudaGetLastError();
        return fusion_available = false;
      }
      found = fused_graphs.emplace(key, graph).first;
    }
    if (cudaGraphLaunch(found->second, cache_stream) != cudaSuccess)
      throw std::runtime_error("Launching N26 FFT graph failed");
    device_form_fused_n26(reinterpret_cast<const cufftComplex*>(workspace), twiddles,
                          power, mean, sigma, nullptr);
    return true;
  }

private:
#endif

  void enable_workspace_cache(size_t work_size, const cudaDeviceProp& properties)
  {
    constexpr size_t cache_bytes = 48u << 20;
    if (work_size < cache_bytes || properties.persistingL2CacheMaxSize < cache_bytes ||
        properties.accessPolicyMaxWindowSize < cache_bytes ||
        cudaDeviceGetLimit(&prior_cache_limit, cudaLimitPersistingL2CacheSize) != cudaSuccess)
      return;

    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    cudaStreamAttrValue attribute{};
    attribute.accessPolicyWindow.base_ptr = workspace;
    attribute.accessPolicyWindow.num_bytes = cache_bytes;
    attribute.accessPolicyWindow.hitRatio = 1.0f;
    attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attribute) ==
            cudaSuccess &&
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                           std::max(prior_cache_limit, size_t(properties.persistingL2CacheMaxSize))) ==
            cudaSuccess) {
      const auto status = cufftSetStream(fft_plan, stream);
      if (status == CUFFT_SUCCESS) {
        cache_stream = stream;
        return;
      }
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prior_cache_limit);
    }
    cudaStreamDestroy(stream);
    cudaGetLastError();
  }

public:
  CuFFTerR2C(unsigned int size, long long int batch=1)
    :CuFFTer()
  {
    this->size = size;
    long long n[] = {static_cast<long long>(size)};
    size_t work_size = 0;
    ErrorChecker::check_cufft_error(cufftCreate(&fft_plan));

    cudaDeviceProp properties{};
    int device;
    const bool tune_workspace = size == (1u << 25) && batch == 1 &&
        cudaGetDevice(&device) == cudaSuccess &&
        cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
        properties.major == 8 && properties.minor == 9 &&
        properties.persistingL2CacheMaxSize >= (48u << 20) &&
        properties.accessPolicyMaxWindowSize >= (48u << 20);
    if (tune_workspace)
      ErrorChecker::check_cufft_error(cufftSetAutoAllocation(fft_plan, 0));

    ErrorChecker::check_cufft_error(cufftMakePlanMany64(
        fft_plan, 1, n, nullptr, 1, 1, nullptr, 1, size, CUFFT_R2C, batch, &work_size));
    if (tune_workspace && work_size) {
      const auto error = cudaMalloc(&workspace, work_size);
      if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
      const auto status = cufftSetWorkArea(fft_plan, workspace);
      if (status != CUFFT_SUCCESS) {
        cudaFree(workspace);
        workspace = nullptr;
        ErrorChecker::check_cufft_error(status);
      }
      if(!std::getenv("PS_PERSIST")) {
        if(cudaStreamCreate(&cache_stream)!=cudaSuccess || cufftSetStream(fft_plan,cache_stream)!=CUFFT_SUCCESS)
          throw std::runtime_error("FFT stream failed");
      } else enable_workspace_cache(work_size, properties);
    }
  }

  ~CuFFTerR2C() override
  {
    if (workspace) {
      cudaDeviceSynchronize();
#ifdef PEASOUP_EXPERIMENTAL_N26_FUSION
      for (const auto& item : fused_graphs)
        cudaGraphExecDestroy(item.second);
      if (twiddles)
        cudaFree(twiddles);
#endif
      cufftDestroy(fft_plan);
      fft_plan = 0;
      if (cache_stream) {
        cudaStreamDestroy(cache_stream);
        cudaCtxResetPersistingL2Cache();
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prior_cache_limit);
      }
      cudaFree(workspace);
    }
  }

  void execute(float* tim, cufftComplex* fseries)
  {
    // The blocking stream preserves the dependencies with its producers and
    // consumers on the legacy default stream.
    ErrorChecker::check_cufft_error(cufftExecR2C(fft_plan, tim, fseries));
  }
};

class CuFFTerC2R: public CuFFTer {
public:
  CuFFTerC2R(unsigned int size, long long int batch=1)
    :CuFFTer()
  {
    this->size = size;
    //cufftResult error = cufftPlan1d(&fft_plan, size, CUFFT_C2R, batch);
    long long n[] = {static_cast<long long>(size)};
    size_t workSize;
    cufftResult error1 =  cufftCreate(&fft_plan);
    ErrorChecker::check_cufft_error(error1);

    cufftResult error2 = cufftMakePlanMany64(fft_plan, static_cast<long long int>(1), 
      n, 
      NULL, static_cast<long long int>(1), static_cast<long long int>(1), 
      NULL, static_cast<long long int>(1), static_cast<long long int>(size), 
      CUFFT_C2R, 
      static_cast<long long int>(batch), &workSize);


    ErrorChecker::check_cufft_error(error2);
  }
  
  void execute(cufftComplex* input, float* output)
  {
    cufftResult error = cufftExecC2R(fft_plan, input, (cufftReal*) output);
    ErrorChecker::check_cufft_error(error);
  }
};
