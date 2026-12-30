#include <api25.hpp>
#pragma once
#include <iostream>
#include "data_types/candidates.hpp"
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include <thrust/device_vector.h>
#include "utils/utils.hpp"
#include <cmath>
#include <iterator>
#include <cstring>
#include <algorithm>

class PeakFinder {
private:
  float threshold; //Sigma threshold
  float min_freq;
  float max_freq;
  int min_gap; //The minimum gap between adjacent peaks such that the are considered unique
  unsigned int max_cands; //This value is hardcoded (could cause segfault)
  std::vector<int> idxs;
  std::vector<float> snrs;
  std::vector<int> peakidxs;
  std::vector<float> peaksnrs;
  std::vector<float> peakfreqs;
  unsigned int dense_capacity;
  thrust::device_vector<int> d_idxs;
  thrust::device_vector<float> d_snrs;
  cached_allocator allocator;

  // Large enough for sparse outputs, with a dense fallback for any overflow.
  static constexpr unsigned sparse_capacity = 4096;
  thrust::device_vector<HarmonicPeak> device_peaks;
  thrust::device_vector<unsigned> device_counts;
  std::vector<HarmonicPeak> host_peaks;
  static constexpr unsigned readback_capacity = 32;
  struct SparseReadback {
    unsigned counts[HarmonicPeakRanges::count];
    HarmonicPeak peaks[HarmonicPeakRanges::count][readback_capacity];
  };
  SparseReadback* readback = nullptr;
  cudaGraphExec_t readback_graph = nullptr;
  const float* graph_spectrum = nullptr;
  HarmonicPeakRanges graph_ranges{};
  bool graph_available = true;


  static void check_readback(cudaError_t status)
  {
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

  cudaStream_t cache_stream = nullptr;
  size_t previous_cache_limit = 0;

  void enable_spectrum_cache(DevicePowerSpectrum<float>& spectrum)
  {
    if (ErrorChecker::defer_barriers() && spectrum.get_nbins()==(1u<<20)+1) {
      // A blocking stream preserves order with default-stream producers.
      check_readback(cudaStreamCreate(&cache_stream));
      return;
    }
    if (spectrum.get_nbins() != (1u << 25) + 1)
      return;

    int device;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
        prop.major != 8 || prop.minor != 9 || prop.persistingL2CacheMaxSize <= 0 ||
        cudaDeviceGetLimit(&previous_cache_limit, cudaLimitPersistingL2CacheSize) != cudaSuccess)
      return;

    // A blocking stream observes the spectrum produced on the legacy default
    // stream. Only the harmonic kernel gets the cache hint.
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    const size_t window_bytes = std::min(prop.persistingL2CacheMaxSize,
                                          prop.accessPolicyMaxWindowSize);
    cudaStreamAttrValue attribute{};
    attribute.accessPolicyWindow.base_ptr = spectrum.get_data();
    attribute.accessPolicyWindow.num_bytes = window_bytes;
    attribute.accessPolicyWindow.hitRatio = 1.0f;
    attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attribute.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attribute) ==
            cudaSuccess &&
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                           std::max(previous_cache_limit, window_bytes)) == cudaSuccess) {
      cache_stream = stream;
    } else {
      cudaStreamDestroy(stream);
      cudaGetLastError();
    }
  }

  HarmonicPeakRanges::Range search_range(int size, double bin_width, int fold) const
  {
    const float nyquist = bin_width * size;
    const int orig_size = 2.0 * (size - 1.0);
    const int max_bin = (int)((max_freq / bin_width) * pow(2.0, fold));
    const int start_bin = (int)(orig_size * (min_freq / nyquist) * pow(2.0, fold));
    return {start_bin, std::min(size, max_bin)};
  }

  void resize_host_buffers(unsigned count)
  {
    idxs.resize(count);
    snrs.resize(count);
    peakidxs.resize(count);
    peaksnrs.resize(count);
    peakfreqs.resize(count);
  }

  void append_peaks(int count, int size, double bin_width, int fold,
                    SpectrumCandidates& cands)
  {
    if (count == 0)
      return;
    const int npeaks = identify_unique_peaks(count);
    const float nyquist = bin_width * size;
    const float factor = 1.0 / size * nyquist / pow(2.0, (float)fold);
    for (int i = 0; i < npeaks; ++i)
      peakfreqs[i] = peakidxs[i] * factor;
    cands.append(peaksnrs.data(), peakfreqs.data(), fold, npeaks);
  }

  int identify_unique_peaks(unsigned int count)
  {
    int ii;
    float cpeak;
    int cpeakidx;
    int lastidx= -1 * min_gap;
    int npeaks=0;
    ii=0;

    while (ii<count){
      cpeak=snrs[ii];
      cpeakidx=idxs[ii];
      lastidx=idxs[ii];
      ii++;

      while (ii<count && (idxs[ii]-lastidx) < min_gap){
        if (snrs[ii]>cpeak)
	  {                                                                                
	    cpeak=snrs[ii];
	    cpeakidx=idxs[ii];
	    lastidx=idxs[ii];
	  }
        ii++;
      }
      peakidxs[npeaks]=cpeakidx;
      peaksnrs[npeaks]=cpeak;
      npeaks++;
    }
    return npeaks;
  }

public:
  Ranges25 ranges25(int size,double width) {
    Ranges25 r{};
    for(int fold=0;fold<5;++fold) {
      auto bounds=search_range(size,width,fold);
      r.begin[fold]=bounds.begin;r.end[fold]=bounds.end;
    }
    r.threshold=threshold;
    return r;
  }
  void unpack25(SpectrumCandidates& cands, const std::vector<Peak25>& records,
                size_t& cursor,unsigned trial,int size,double width) {
    for(int fold=0;fold<5;fold++) {
      size_t first=cursor;
      while(cursor<records.size() && records[cursor].trial==trial && records[cursor].fold==fold) ++cursor;
      unsigned count=cursor-first;
      if(!count)continue;
      if(count>idxs.size())resize_host_buffers(count);
      for(unsigned i=0;i<count;i++) {
        idxs[i]=records[first+i].bin;snrs[i]=records[first+i].power;
      }
      append_peaks(count,size,width,fold,cands);
    }
  }
  PeakFinder(float threshold, float min_freq, float max_freq, unsigned int size, int min_gap=30)
    :threshold(threshold), min_freq(min_freq), 
     max_freq(max_freq),min_gap(min_gap),max_cands(100000), dense_capacity(size)
  {
    resize_host_buffers(max_cands);
  }

  PeakFinder(const PeakFinder&) = delete;
  PeakFinder& operator=(const PeakFinder&) = delete;

  ~PeakFinder()
  {
    if (readback_graph) cudaGraphExecDestroy(readback_graph);
    if (readback) cudaFreeHost(readback);
    if (cache_stream) {
      cudaStreamDestroy(cache_stream);
      if (dense_capacity==(1u<<21)) return;
      cudaCtxResetPersistingL2Cache();
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, previous_cache_limit);
    }
  }

  void find_candidates(HarmonicSums<float>& sums, SpectrumCandidates& cands){
    for (int ii=0;ii<sums.size();ii++)
      find_candidates(*sums[ii],cands);
  }

  // A sparse result is replayed in the same bin order as Thrust copy_if.
  // If any fold overflows, defer all candidate updates to the dense path.
  bool find_fused_harmonic_candidates(DevicePowerSpectrum<float>& spectrum,
                                     SpectrumCandidates& cands, bool single=false)
  {
    const int size = spectrum.get_nbins();
    const double bin_width = spectrum.get_bin_width();
    HarmonicPeakRanges ranges;
    for (int fold = 0; fold < HarmonicPeakRanges::count; ++fold) {
      auto range = search_range(size, bin_width, fold);
      if (range.begin < 0 || range.end < range.begin)
        return false;
      ranges.bins[fold] = range;
    }
    if (device_counts.empty()) {
      device_counts.resize(HarmonicPeakRanges::count);
      device_peaks.resize(HarmonicPeakRanges::count * sparse_capacity);
      host_peaks.resize(sparse_capacity);
      enable_spectrum_cache(spectrum);
      check_readback(cudaMallocHost(&readback, sizeof(*readback)));
    }
    auto* peaks = thrust::raw_pointer_cast(device_peaks.data());
    auto* counts = thrust::raw_pointer_cast(device_counts.data());
    const auto launch_and_readback = [&] {
      device_find_harmonic_peaks(spectrum.get_data(), size, ranges, threshold,
                                 peaks, counts, sparse_capacity, cache_stream, single);

      check_readback(cudaMemcpyAsync(readback->counts, counts, sizeof(readback->counts),
                                     cudaMemcpyDeviceToHost, cache_stream));
      check_readback(cudaMemcpy2DAsync(readback->peaks, sizeof(readback->peaks[0]),
                                       peaks, sparse_capacity * sizeof(HarmonicPeak),
                                       sizeof(readback->peaks[0]), HarmonicPeakRanges::count,
                                       cudaMemcpyDeviceToHost, cache_stream));
    };
    if (readback_graph &&
        (graph_spectrum != spectrum.get_data() ||
         std::memcmp(&ranges, &graph_ranges, sizeof(ranges)) != 0)) {
      check_readback(cudaGraphExecDestroy(readback_graph));
      readback_graph = nullptr;
    }
    if (!readback_graph && cache_stream && graph_available) {
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(cache_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        try {
          launch_and_readback();
        } catch (const std::runtime_error&) {
          graph_available = false;
        }
        if (cudaStreamEndCapture(cache_stream, &graph) != cudaSuccess)
          graph_available = false;
        if (graph_available && graph &&
            cudaGraphInstantiateWithFlags(&readback_graph, graph, 0) != cudaSuccess)
          graph_available = false;
        if (graph)
          check_readback(cudaGraphDestroy(graph));
      } else {
        graph_available = false;
      }
      if (readback_graph) {
        graph_spectrum = spectrum.get_data();
        graph_ranges = ranges;
      } else {
        graph_available = false;
        cudaGetLastError();
      }
    }
    if (readback_graph)
      check_readback(cudaGraphLaunch(readback_graph, cache_stream));
    else
      launch_and_readback();
    check_readback(cudaStreamSynchronize(cache_stream));
    const auto& host_counts = readback->counts;
    const auto largest = *std::max_element(std::begin(host_counts), std::end(host_counts));
    if (largest > sparse_capacity) {
      if (largest > idxs.size())
        resize_host_buffers(largest);
      return false;
    }
    for (int fold = 0; fold < HarmonicPeakRanges::count; ++fold) {
      const auto count = host_counts[fold];
      if (!count)
        continue;
      auto* collected = readback->peaks[fold];
      if (count > readback_capacity) {
        collected = host_peaks.data();
        check_readback(cudaMemcpy(collected, peaks + fold * sparse_capacity,
                                  count * sizeof(HarmonicPeak), cudaMemcpyDeviceToHost));
      }
      std::sort(collected, collected + count,
                [](const HarmonicPeak& a, const HarmonicPeak& b) { return a.bin < b.bin; });
      for (unsigned i = 0; i < count; ++i) {
        idxs[i] = collected[i].bin;
        snrs[i] = collected[i].snr;
      }
      append_peaks(count, size, bin_width, fold, cands);
    }
    return true;
  }

  void find_candidates(DevicePowerSpectrum<float>& pspec, SpectrumCandidates& cands)
  {
    const int size = pspec.get_nbins();
    const auto bin_width = pspec.get_bin_width();
    const int nh = pspec.get_nh();
    const auto range = search_range(size, bin_width, nh);
    if (d_idxs.empty()) {
      d_idxs.resize(dense_capacity);
      d_snrs.resize(dense_capacity);
    }
    const int count = device_find_peaks(range.end, range.begin, pspec.get_data(),
                                        threshold, idxs.data(), snrs.data(),
                                        d_idxs, d_snrs, allocator);
    append_peaks(count, size, bin_width, nh, cands);
  }
};
