#include <iostream>
#include "cuda.h"
#include "cufft.h"
#include <thrust/transform.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/transform_reduce.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/device_ptr.h>
#include <thrust/distance.h>
#include <thrust/copy.h>
#include <thrust/tuple.h>
#include <thrust/fill.h>
#include <kernels/defaults.h>
#include <kernels/kernels.h>
#include <utils/exceptions.hpp>
#include <utils/utils.hpp>
#include <thrust/adjacent_difference.h>
#include <math.h>
#include <thrust/system/cuda/vector.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/functional.h>
#include <map>
#include <limits>

#define SQRT2 1.4142135623730951f

__global__
void decode_single_channel_u32(float* data, size_t size)
{
  // Match libdedisp's unsigned 32-bit input and float output scaling.
  constexpr float scale = ((3.f * 1024.f) / 255.f / 16.f) / 4294967296.f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += blockDim.x * gridDim.x)
    data[i] = __uint2float_rn(__float_as_uint(data[i])) * scale;
}

void device_decode_single_channel_u32(float* data, size_t size)
{
  const auto blocks = std::min<size_t>((size + MAX_THREADS - 1) / MAX_THREADS, MAX_BLOCKS);
  decode_single_channel_u32<<<blocks, MAX_THREADS>>>(data, size);
  ErrorChecker::check_cuda_error("Error decoding single-channel data");
}

//--------------Harmonic summing----------------//

// For a signed 32-bit bin, the original dyadic multiplication and
// addition of 0.5 are exact in double. This gives the same rounded index
// with integer arithmetic, including bins near the signed 32-bit limit.
template <unsigned numerator, unsigned shift, bool narrow>
__device__ __forceinline__ unsigned harmonic_bin(unsigned bin)
{
  constexpr unsigned denominator = 1u << shift;
  if constexpr (narrow)
    return (bin * numerator + denominator / 2) >> shift;
  return (bin >> shift) * numerator
       + (((bin & (denominator - 1)) * numerator + denominator / 2) >> shift);
}

template<int fold>
__device__ __forceinline__ float scale_harmonic(float sum)
{
  if constexpr (fold == 1) return sum * rsqrt(2.0);
  if constexpr (fold == 2) return sum * 0.5;
  if constexpr (fold == 3) return sum * rsqrt(8.0);
  if constexpr (fold == 4) return sum * 0.25;
  return sum * rsqrt(32.0);
}

template <bool narrow = false, class Emit>
__device__ __forceinline__ void harmonic_sums_for_bin(const float* spectrum, int idx,
                                                      unsigned nharms, const Emit& emit)
{
  float val = spectrum[idx];

  if (nharms>0)
  {
    val += spectrum[harmonic_bin<1, 1, narrow>(idx)];
    emit.template harmonic<1>(idx, val);
  }

  if (nharms>1)
  {
    val += spectrum[harmonic_bin<3, 2, narrow>(idx)];
    val += spectrum[harmonic_bin<1, 2, narrow>(idx)];
    emit.template harmonic<2>(idx, val);
  }

  if (nharms>2)
  {
    val += spectrum[harmonic_bin<1, 3, narrow>(idx)];
    val += spectrum[harmonic_bin<3, 3, narrow>(idx)];
    val += spectrum[harmonic_bin<5, 3, narrow>(idx)];
    val += spectrum[harmonic_bin<7, 3, narrow>(idx)];
    emit.template harmonic<3>(idx, val);
  }

  if (nharms>3)
  {
    val += spectrum[harmonic_bin<1, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<3, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<5, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<7, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<9, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<11, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<13, 4, narrow>(idx)];
    val += spectrum[harmonic_bin<15, 4, narrow>(idx)];
    emit.template harmonic<4>(idx, val);
  }

  if (nharms>4)
  {
    val += spectrum[harmonic_bin<1, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<3, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<5, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<7, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<9, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<11, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<13, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<15, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<17, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<19, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<21, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<23, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<25, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<27, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<29, 5, narrow>(idx)];
    val += spectrum[harmonic_bin<31, 5, narrow>(idx)];
    emit.template harmonic<5>(idx, val);
  }
}

struct StoreHarmonicPowers {
  float** output;

  template<int fold>
  __device__ __forceinline__ void harmonic(int idx, float sum) const
  {
    output[fold - 1][idx] = scale_harmonic<fold>(sum);
  }
};

__global__
void harmonic_sum_kernel(float* input, float** output, size_t size, unsigned nharms)
{
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += blockDim.x * gridDim.x)
    harmonic_sums_for_bin(input, idx, nharms, StoreHarmonicPowers{output});
}

template<bool prescaled=false>
struct CollectHarmonicPeaks {
  const HarmonicPeakRanges& ranges;
  float threshold;
  HarmonicPeak* peaks;
  unsigned* counts;
  unsigned capacity;

  template<int fold>
  __device__ __forceinline__ void harmonic(int idx, float sum) const
  {
    const auto range = ranges.bins[fold];
    if (idx < range.begin || idx >= range.end)
      return;
    float value;
    if constexpr (fold == 0 || prescaled)
      value = sum;
    else
      value = scale_harmonic<fold>(sum);
    if (value > threshold) {
      const auto slot = atomicAdd(counts + fold, 1u);
      if (slot < capacity)
        peaks[fold * capacity + slot] = {idx, value};
    }
  }
};

template<bool narrow>
__global__
void harmonic_peaks_kernel(const float* spectrum, size_t size, HarmonicPeakRanges ranges,
                           float threshold, HarmonicPeak* peaks, unsigned* counts,
                           unsigned capacity)
{
  const CollectHarmonicPeaks<> collect{ranges, threshold, peaks, counts, capacity};
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += blockDim.x * gridDim.x) {
    collect.harmonic<0>(idx, spectrum[idx]);
    harmonic_sums_for_bin<narrow>(spectrum, idx, 4, collect);
  }
}

// Preserve the dense single-precision kernel's round-to-nearest-even
// indices and accumulation order, including float multiplication.
__global__ void sparse_single(const float* d_idata, size_t size,HarmonicPeakRanges ranges,
                    float threshold,HarmonicPeak* peaks,unsigned* counts,unsigned capacity) {
  const CollectHarmonicPeaks<true> emit{ranges,threshold,peaks,counts,capacity};
  for(int idx=blockIdx.x*blockDim.x+threadIdx.x; idx<size; idx+=blockDim.x*gridDim.x) {
    emit.harmonic<0>(idx,d_idata[idx]);
      float val = d_idata[idx];

      if (4>0)
    {
      val += d_idata[__float2int_rn(idx*0.5f)];
      emit.harmonic<1>(idx, val * 0.7071067811865475f);
    }

      if (4>1)
    {
      val += d_idata[__float2int_rn(idx * 0.75f)];
      val += d_idata[__float2int_rn(idx * 0.25f)];
      emit.harmonic<2>(idx, val * 0.5f);
    }

      if (4>2)
    {
      val += d_idata[__float2int_rn(idx * 0.125f)];
      val += d_idata[__float2int_rn(idx * 0.375f)];
      val += d_idata[__float2int_rn(idx * 0.625f)];
      val += d_idata[__float2int_rn(idx * 0.875f)];
      emit.harmonic<3>(idx, val * 0.35355339059327373f);
    }

      if (4>3)
    {
      val += d_idata[__float2int_rn(idx * 0.0625f)];
      val += d_idata[__float2int_rn(idx * 0.1875f)];
      val += d_idata[__float2int_rn(idx * 0.3125f)];
      val += d_idata[__float2int_rn(idx * 0.4375f)];
      val += d_idata[__float2int_rn(idx * 0.5625f)];
      val += d_idata[__float2int_rn(idx * 0.6875f)];
      val += d_idata[__float2int_rn(idx * 0.8125f)];
      val += d_idata[__float2int_rn(idx * 0.9375f)];
      emit.harmonic<4>(idx, val * 0.25f);
    }


  }
}

void device_find_harmonic_peaks(const float* spectrum, size_t size,
                               HarmonicPeakRanges ranges, float threshold,
                               HarmonicPeak* peaks, unsigned* counts, unsigned capacity, cudaStream_t stream, bool single)
{
  const auto reset = cudaMemsetAsync(counts, 0, sizeof(unsigned) * HarmonicPeakRanges::count, stream);
  if (reset != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(reset));
  const bool n26 = size == (1u << 25) + 1;
  const unsigned threads = 256;
  const size_t grid_limit = n26 ? 8192 : MAX_BLOCKS;
  const auto blocks = std::min<size_t>((size + threads - 1) / threads, grid_limit);
  // The highest numerator of the four folds is 15, with a rounding bias of 8.
  constexpr unsigned max_fast_bin = (std::numeric_limits<unsigned>::max() - 8u) / 15u;
  if(single)
    sparse_single<<<blocks,threads,0,stream>>>(spectrum,size,ranges,threshold,peaks,counts,capacity);
  else if (size && size - 1 <= max_fast_bin)
    harmonic_peaks_kernel<true><<<blocks, threads, 0, stream>>>(spectrum, size, ranges, threshold,
                                                     peaks, counts, capacity);
  else
    harmonic_peaks_kernel<false><<<blocks, threads, 0, stream>>>(spectrum, size, ranges, threshold,
                                                      peaks, counts, capacity);
  const auto launch = cudaGetLastError();
  if (launch != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(launch));
}

__global__
void harmonic_sum_kernel_single_precision(float *d_idata, float **d_odata,
             size_t size, unsigned nharms)

{
  for( int idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
    {
      float val = d_idata[idx];

      if (nharms>0)
    {
      val += d_idata[__float2int_rn(idx*0.5f)];
      d_odata[0][idx] = val * 0.7071067811865475f;
    }

      if (nharms>1)
    {
      val += d_idata[__float2int_rn(idx * 0.75f)];
      val += d_idata[__float2int_rn(idx * 0.25f)];
      d_odata[1][idx] = val * 0.5f;
    }

      if (nharms>2)
    {
      val += d_idata[__float2int_rn(idx * 0.125f)];
      val += d_idata[__float2int_rn(idx * 0.375f)];
      val += d_idata[__float2int_rn(idx * 0.625f)];
      val += d_idata[__float2int_rn(idx * 0.875f)];
      d_odata[2][idx] = val * 0.35355339059327373f;
    }

      if (nharms>3)
    {
      val += d_idata[__float2int_rn(idx * 0.0625f)];
      val += d_idata[__float2int_rn(idx * 0.1875f)];
      val += d_idata[__float2int_rn(idx * 0.3125f)];
      val += d_idata[__float2int_rn(idx * 0.4375f)];
      val += d_idata[__float2int_rn(idx * 0.5625f)];
      val += d_idata[__float2int_rn(idx * 0.6875f)];
      val += d_idata[__float2int_rn(idx * 0.8125f)];
      val += d_idata[__float2int_rn(idx * 0.9375f)];
      d_odata[3][idx] = val * 0.25f;
    }

      if (nharms>4)
    {
      val += d_idata[__float2int_rn(idx * 0.03125f)];
      val += d_idata[__float2int_rn(idx * 0.09375f)];
      val += d_idata[__float2int_rn(idx * 0.15625f)];
      val += d_idata[__float2int_rn(idx * 0.21875f)];
      val += d_idata[__float2int_rn(idx * 0.28125f)];
      val += d_idata[__float2int_rn(idx * 0.34375f)];
      val += d_idata[__float2int_rn(idx * 0.40625f)];
      val += d_idata[__float2int_rn(idx * 0.46875f)];
      val += d_idata[__float2int_rn(idx * 0.53125f)];
      val += d_idata[__float2int_rn(idx * 0.59375f)];
      val += d_idata[__float2int_rn(idx * 0.65625f)];
      val += d_idata[__float2int_rn(idx * 0.71875f)];
      val += d_idata[__float2int_rn(idx * 0.78125f)];
      val += d_idata[__float2int_rn(idx * 0.84375f)];
      val += d_idata[__float2int_rn(idx * 0.90625f)];
      val += d_idata[__float2int_rn(idx * 0.96875f)];
      d_odata[4][idx] = val * 0.17677669529663687f;
    }
    }
  return;
}

/*
__global__
void harmonic_sum_kernel_wshared(float *d_idata, float **d_odata,
                         size_t size, unsigned nharms)

{

  __shared__ float buffer [sizeof(float)*512];


  for( int idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
    {
      float val = d_idata[idx];

      int thread_by_fold;
      int blockdim_by_fold;

      if (nharms>0)
        {

	  thread_by_fold = threadIdx.x/2;
	  if (threadIdx.x % 2 == 0)
	    {
	      buffer[thread_by_fold] = d_idata[(int) (idx*0.5)];
	    }
	  //__syncthreads();

	  val += buffer[thread_by_fold];
          d_odata[0][idx] = val*rsqrt(2.0);
        }

      if (nharms>1)
        {
	  thread_by_fold = threadIdx.x/4;
	  blockdim_by_fold = blockDim.x/4;
	  if (threadIdx.x % 4 == 0)
            {
              buffer[thread_by_fold]                    = d_idata[(int) (idx*0.75)];
	      buffer[thread_by_fold + blockdim_by_fold] = d_idata[(int) (idx*0.25)];
            }
          //__syncthreads();
	  val += buffer[thread_by_fold];
	  val += buffer[thread_by_fold + blockdim_by_fold];
	  d_odata[1][idx] = val*0.5;
        }

      if (nharms>2)
        {
	  thread_by_fold = threadIdx.x/8;
          blockdim_by_fold = blockDim.x/8;
	  if (threadIdx.x % 8 == 0)
            {
              buffer[thread_by_fold]                     = d_idata[(int) (idx*0.125)];
              buffer[thread_by_fold+ blockdim_by_fold]   = d_idata[(int) (idx*0.375)];
	      buffer[thread_by_fold+ 2*blockdim_by_fold] = d_idata[(int) (idx*0.625)];
	      buffer[thread_by_fold+ 3*blockdim_by_fold] = d_idata[(int) (idx*0.875)];
            }
          //__syncthreads();

	  val += buffer[thread_by_fold];
	  val += buffer[thread_by_fold + blockdim_by_fold];
	  val += buffer[thread_by_fold + 2*blockdim_by_fold];
	  val += buffer[thread_by_fold + 3*blockdim_by_fold];
          d_odata[2][idx] = val*rsqrt(8.0);
        }

      if (nharms>3)
        {
	  thread_by_fold = threadIdx.x/16;
          blockdim_by_fold = blockDim.x/16;
          if (threadIdx.x % 16 == 0)
            {
              buffer[thread_by_fold]                     = d_idata[(int) (idx*0.0625)];
              buffer[thread_by_fold+ blockdim_by_fold]   = d_idata[(int) (idx*0.1875)];
              buffer[thread_by_fold+ 2*blockdim_by_fold] = d_idata[(int) (idx*0.3125)];
              buffer[thread_by_fold+ 3*blockdim_by_fold] = d_idata[(int) (idx*0.4375)];
	      buffer[thread_by_fold+ 4*blockdim_by_fold] = d_idata[(int) (idx*0.5625)];
	      buffer[thread_by_fold+ 5*blockdim_by_fold] = d_idata[(int) (idx*0.6875)];
	      buffer[thread_by_fold+ 6*blockdim_by_fold] = d_idata[(int) (idx*0.8125)];
	      buffer[thread_by_fold+ 7*blockdim_by_fold] = d_idata[(int) (idx*0.9375)];
            }
          //__syncthreads();

	  val += buffer[thread_by_fold];
	  val += buffer[thread_by_fold+ blockdim_by_fold];
	  val += buffer[thread_by_fold+ 2*blockdim_by_fold];
	  val += buffer[thread_by_fold+ 3*blockdim_by_fold];
	  val += buffer[thread_by_fold+ 4*blockdim_by_fold];
	  val += buffer[thread_by_fold+ 5*blockdim_by_fold];
	  val += buffer[thread_by_fold+ 6*blockdim_by_fold];
	  val += buffer[thread_by_fold+ 7*blockdim_by_fold];

          d_odata[3][idx] = val*0.25;
        }
    }
  return;
  }*/

void device_harmonic_sum(float* d_input_array, float** d_output_array,
			 size_t size, unsigned nharms, bool single_precision,
			 unsigned int max_blocks, unsigned int max_threads)
{
  unsigned blocks = size/max_threads + 1;
  if (blocks > max_blocks)
    blocks = max_blocks;

    if (single_precision) {
    // Use single precision kernel for harmonic sum
    harmonic_sum_kernel_single_precision<<<blocks, max_threads>>>(
        d_input_array, d_output_array, size, nharms);
    }else {
    harmonic_sum_kernel<<<blocks,max_threads>>>(d_input_array,d_output_array,size,nharms);
    }
  ErrorChecker::check_cuda_error("Error from device_harmonic_sum");
}

//------------spectrum forming--------------//


//Could be optimised with shared memory

__global__
void power_series_kernel(cufftComplex *d_idata, float* d_odata,
			 size_t size, size_t gulp_index)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_index;
  cufftComplex& x = d_idata[idx];
  if(idx<size)
    {
      float z = x.x*x.x+x.y*x.y;
      if (z==0) {
        //printf("zero at %d\n", idx);
        d_odata[idx] = 0;
      }
      else{
        d_odata[idx] = z*rsqrtf(z);
      }
    }
  return;
}

//Could be optimised with shared memory

template <bool normalise>
__global__ void bin_interbin_series_kernel(const cufftComplex* input, float* output,
                                          size_t size, size_t gulp_index,
                                          float mean, float sigma)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_index;
  if (idx >= size)
    return;
  const cufftComplex bin = input[idx];
  const cufftComplex left = idx ? input[idx - 1] : make_cuFloatComplex(0.0f, 0.0f);
  const float delta_real = bin.x - left.x;
  const float delta_imag = bin.y - left.y;
  // The original interbin kernel rounded the imaginary square before
  // fusing the real square with the addition. Keep that order explicit.
  const float amp = __fmaf_rn(bin.x, bin.x, __fmul_rn(bin.y, bin.y));
  const float interbin_amp = 0.5 * __fmaf_rn(
      delta_real, delta_real, __fmul_rn(delta_imag, delta_imag));
  float power = sqrtf(fmaxf(amp, interbin_amp));
  if (normalise)
    power = (power - mean) / sigma;
  output[idx] = power;
}

 /*
__global__ void bin_interbin_series_kernel(cufftComplex *d_idata,float* d_odata, int size)
{
  int idx = blockIdx.x * (blockDim.x-1) + threadIdx.x;

  if (idx>=size-1)
    return;

  extern __shared__ cufftComplex s[];

  //blockIdx accounts for backshift by 1 sample to keep single write coalesence

  if (idx!=0)
    s[threadIdx.x] = d_idata[idx-1];
  else
    s[threadIdx.x] = make_cuComplex(0.0,0.0);
  __syncthreads();

  if (threadIdx.x+1 == blockDim.x)
    return;

  cufftComplex x = s[threadIdx.x+1];
  cufftComplex y = s[threadIdx.x];
  float ampsq = x.x*x.x+x.y*x.y;
  float ampsq_diff = 0.5*((x.x-y.x)*(x.x-y.x) +
			  (x.y-y.y)*(x.y-y.y));
  float val = max(ampsq,ampsq_diff);
  d_odata[idx] = val*rsqrtf(val);

  return;
}
 */

void device_form_power_series(cufftComplex* d_array_in,
			      float* d_array_out,
			      size_t size, int way,
			      unsigned int max_blocks,
			      unsigned int max_threads)
{
  BlockCalculator calc(size,max_blocks,max_threads);
  for (int ii=0;ii<calc.size();ii++){
    if (way == 1)
      bin_interbin_series_kernel<false><<<calc[ii].blocks,max_threads>>>
        (d_array_in, d_array_out, size, calc[ii].data_idx, 0.0f, 0.0f);
    else
      power_series_kernel<<<calc[ii].blocks,max_threads>>>
	(d_array_in, d_array_out, size, calc[ii].data_idx);
  }
  ErrorChecker::check_cuda_error("Error from device_form_power_series");
  return;
}

void device_form_normalised_interbin_series(const cufftComplex* input, float* output,
                                           size_t size, float mean, float sigma,
                                           unsigned max_blocks, unsigned max_threads)
{
  if (size == (1u << 25) + 1 && max_threads >= 128)
    max_threads = 128;
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int i = 0; i < calc.size(); ++i)
    bin_interbin_series_kernel<true><<<calc[i].blocks, max_threads>>>(
        input, output, size, calc[i].data_idx, mean, sigma);
  ErrorChecker::check_cuda_error("Error forming normalised interbin spectrum");
}

#ifdef PEASOUP_EXPERIMENTAL_N26_FUSION
__device__ __forceinline__ cufftComplex recover_n26_bin(
    const cufftComplex* packed, const cufftComplex* twiddles, unsigned k)
{
    constexpr unsigned half = (1u<<24);
    if (!k || k==half) {
        const auto dc=packed[0];
        return {k ? dc.x-dc.y : dc.x+dc.y, k ? copysignf(0.f,dc.y) : 0.f};
    }
    const auto a=packed[k], b=packed[half-k];
    auto w=twiddles[min(k, half-k)];
    if (k > half/2)
        w.x=-w.x;
    const float x=a.x-b.x, y=a.y+b.y;
    return {0.5f*((a.x+b.x)+__fmaf_rn(y,w.x,__fmul_rn(x,w.y))),
            0.5f*((a.y-b.y)+__fmaf_rn(y,w.y,__fmul_rn(-x,w.x)))};
}

__device__ __forceinline__ float n26_normalised(cufftComplex bin,cufftComplex left,float mean,float sigma)
{
    const float dx=bin.x-left.x,dy=bin.y-left.y;
    const float amp=__fmaf_rn(bin.x,bin.x,__fmul_rn(bin.y,bin.y));
    const float adjacent=0.5*__fmaf_rn(dx,dx,__fmul_rn(dy,dy));
    return (sqrtf(fmaxf(amp,adjacent))-mean)/sigma;
}

__global__ void form_n26_pairs(const cufftComplex* packed,const cufftComplex* twiddles,
                           float* power,float mean,float sigma)
{
    constexpr unsigned half=1u<<24, quarter=1u<<23;
    for(unsigned k=blockIdx.x*blockDim.x+threadIdx.x;k<quarter;
        k+=gridDim.x*blockDim.x) {
        const auto a=packed[k],b=packed[k?half-k:0],w=twiddles[k];
        const float x=a.x-b.x,y=a.y+b.y;
        const float er=a.x+b.x,ei=a.y-b.y;
        cufftComplex low,high;
        if(k){
            const float re=__fmaf_rn(y,w.x,__fmul_rn(x,w.y));
            const float im=__fmaf_rn(y,w.y,__fmul_rn(-x,w.x));
            low={0.5f*(er+re),0.5f*(ei+im)};
            high={0.5f*(er-re),0.5f*(-ei+im)};
        }else{
            low={a.x+a.y,0.f};
            high={a.x-a.y,copysignf(0.f,a.y)};
        }
        const unsigned mask=__activemask();
        cufftComplex left{__shfl_up_sync(mask,low.x,1),__shfl_up_sync(mask,low.y,1)};
        cufftComplex right{__shfl_down_sync(mask,high.x,1),__shfl_down_sync(mask,high.y,1)};
        const unsigned lane=threadIdx.x%32;
        if(!lane)
            left=k?recover_n26_bin(packed,twiddles,k-1):make_cuFloatComplex(0.f,0.f);
        if(lane==31)
            right=recover_n26_bin(packed,twiddles,half-k-1);
        power[k]=n26_normalised(low,left,mean,sigma);
        power[half-k]=n26_normalised(high,right,mean,sigma);
        if(!k){
            const auto middle=recover_n26_bin(packed,twiddles,quarter);
            power[quarter]=n26_normalised(middle,recover_n26_bin(packed,twiddles,quarter-1),mean,sigma);
        }
    }
}

__global__ void n26_twiddle_seed(cufftComplex* workspace)
{
  for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<(1u<<24);i+=blockDim.x*gridDim.x)
    workspace[i]={0.f,1.f};
}

void device_seed_n26_twiddles(cufftComplex* workspace, cudaStream_t stream)
{
  n26_twiddle_seed<<<8192,256,0,stream>>>(workspace);
  if (cudaGetLastError() != cudaSuccess)
    throw std::runtime_error("Launching N26 twiddle initialisation failed");
}

void device_form_fused_n26(const cufftComplex* workspace,const cufftComplex* twiddles,
                          float* output,float mean,float sigma,cudaStream_t stream)
{
  form_n26_pairs<<<65535,256,0,stream>>>(workspace,twiddles,output,mean,sigma);
  if (cudaGetLastError() != cudaSuccess)
    throw std::runtime_error("Launching fused N26 power spectrum failed");
}
#endif

//-----------------time domain resampling---------------//

inline __device__ unsigned long getAcceleratedIndex(double accel_fact, double size_by_2,
						    unsigned long id){
  return __double2ull_rn(id + accel_fact*( ((id-size_by_2)*(id-size_by_2)) - (size_by_2*size_by_2)));
}


inline __device__ unsigned long getAcceleratedIndexII(double accel_fact, double size,
						      unsigned long id){
  return __double2ull_rn(id + id*accel_fact*(id-size));
}


__global__ void resample_kernel(float* input_d,
				float* output_d,
				double accel_fact,
				size_t size,
				double size_by_2,
				size_t start_idx)
{
  unsigned long idx = threadIdx.x + blockIdx.x * blockDim.x + start_idx;
  if (idx>=size)
    return;
  unsigned long idx_read = getAcceleratedIndex(accel_fact,size_by_2,idx);
  output_d[idx] = input_d[idx_read];
}


__global__ void resample_kernelII(float* input_d,
				  float* output_d,
				  double accel_fact,
				  double size)

{
  for( unsigned long idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
  {
    unsigned long out_idx = getAcceleratedIndexII(accel_fact,size,idx);
    output_d[idx] = input_d[out_idx];
  }
}

__device__ __forceinline__ unsigned resample_index_u32(unsigned idx, double factor,
                                                       double length)
{
  const double index = static_cast<double>(idx);
  return __double2uint_rn(index + index * factor * (index - length));
}

// A narrow thread index preserves the double-precision map and the
// nearest-even rounding while avoiding per-sample 64-bit conversions.
__global__ void resample_kernel_u32(const float* input, float* output,
                                    double factor, unsigned size)
{
  const double length = static_cast<double>(size);
  for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += blockDim.x * gridDim.x) {
    const unsigned source = resample_index_u32(idx, factor, length);
    output[idx] = input[source];
  }
}

namespace {
constexpr unsigned resample_group_size = 16;

struct ResampleFactors {
  double values[resample_group_size];
  double margins[resample_group_size];
};

template<unsigned count>
__global__ void resample_group_kernel(const float* input, float* output,
                                     unsigned size, ResampleFactors factors)
{
  const double length = static_cast<double>(size);
  for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += blockDim.x * gridDim.x) {
    unsigned source = resample_index_u32(idx, factors.values[0], length);
    float value = input[source];
    output[idx] = value;
    #pragma unroll
    for (unsigned trial = 1; trial < count; ++trial) {
      const unsigned next = resample_index_u32(idx, factors.values[trial], length);
      if (next != source)
        value = input[next];
      output[static_cast<size_t>(trial) * size + idx] = value;
      source = next;
    }
  }
}
__device__ __forceinline__ float4 load_four(const float* input, unsigned start, float4 previous, unsigned old_start) {
    if (start == old_start) return previous;
    const auto* aligned = reinterpret_cast<const float4*>(input);
    const auto lo = aligned[start / 4];
    const unsigned offset = start % 4;
    if (!offset) return lo;
    const auto hi = aligned[start / 4 + 1];
    if (offset == 1) return {lo.y, lo.z, lo.w, hi.x};
    if (offset == 2) return {lo.z, lo.w, hi.x, hi.y};
    return {lo.w, hi.x, hi.y, hi.z};
}

__global__ void resample_n26_tiles(const float* input, float* output, ResampleFactors factors) {
    constexpr unsigned n = 1u << 26;
    auto* dst = reinterpret_cast<float4*>(output);
    for (unsigned tile = blockIdx.x * blockDim.x + threadIdx.x; tile < n / 4;
         tile += blockDim.x * gridDim.x) {
        const unsigned first = tile * 4;
        const double index = static_cast<double>(first);
        float4 previous{};
        unsigned old_start = n;
        #pragma unroll
        for (unsigned j = 0; j < resample_group_size; ++j) {
            const double factor = factors.values[j];
            // The ideal displacement changes by at most 3*|factor|*N over
            // four points. The remaining margin covers the FP64 operations
            // and the final FMA with the integer sample index.
            const double displacement = __dmul_rn(__dmul_rn(index, factor), index - double(n));
            const int shift = __double2int_rn(displacement);
            const double margin = factors.margins[j];
            float4 values;
            if (fabs(displacement - shift) < margin) {
                const unsigned start = first + shift;
                values = load_four(input, start, previous, old_start);
                old_start = start;
                previous = values;
            } else {
                values = {input[resample_index_u32(first, factor, n)], input[resample_index_u32(first + 1, factor, n)],
                          input[resample_index_u32(first + 2, factor, n)], input[resample_index_u32(first + 3, factor, n)]};
                old_start = n;
            }
            dst[static_cast<size_t>(j) * (n / 4) + tile] = values;
        }
    }
}
}

bool device_resample_group(const float* input, float* output, unsigned size,
                           const float* accelerations, float tsamp, unsigned count)
{
  if (!size || size > std::numeric_limits<int>::max() ||
      (count != 4 && count != 16))
    return false;
  ResampleFactors factors{};
  bool tile_safe = count == resample_group_size && size == (1u << 26) &&
      ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15) == 0;
  for (unsigned trial = 0; trial < count; ++trial) {
    const double factor = (accelerations[trial] * tsamp) / (2 * 299792458.0);
    if (!(std::abs(factor) * size <= 1.0))
      return false;
    factors.values[trial] = factor;
    tile_safe = tile_safe && std::abs(factor) * size <= 1.0 / 512.0;
    factors.margins[trial] = (0.5 - 0x1p-24) - (3.0 * size) * std::abs(factor);
  }
  const unsigned threads = count == 16 ? 512 : 256;
  const unsigned blocks = std::min((size + threads - 1) / threads, unsigned(MAX_BLOCKS));
  if (tile_safe)
    resample_n26_tiles<<<blocks, threads>>>(input, output, factors);
  else if (count == 16)
    resample_group_kernel<16><<<blocks, threads>>>(input, output, size, factors);
  else
    resample_group_kernel<4><<<blocks, threads>>>(input, output, size, factors);
  ErrorChecker::check_cuda_error("Error from device_resample_group");
  return true;
}

bool device_resample_four(const float* input, float* output, unsigned size,
                          const float* accelerations, float tsamp)
{
  return device_resample_group(input, output, size, accelerations, tsamp, 4);
}

void device_resampleII(float * d_idata, float * d_odata,
                     size_t size, float a,
                     float tsamp, unsigned int max_threads,
                     unsigned int max_blocks)
{

  double accel_fact = ((a*tsamp) / (2 * 299792458.0));
  unsigned blocks = size/max_threads + 1;
  if (blocks > max_blocks)
    blocks = max_blocks;
  // If |factor| * size <= 1, this quadratic maps [0, size] to
  // [0, size]. The index and loop increment both fit in unsigned here.
  if (size <= std::numeric_limits<int>::max() && std::abs(accel_fact) * size <= 1.0)
    resample_kernel_u32<<<blocks, max_threads>>>(d_idata, d_odata, accel_fact, size);
  else
    resample_kernelII<<<blocks, max_threads>>>(d_idata, d_odata, accel_fact, size);
  ErrorChecker::check_cuda_error("Error from device_resampleII");
}

void device_resample(float * d_idata, float * d_odata,
		     size_t size, float a,
		     float tsamp, unsigned int max_threads,
		     unsigned int max_blocks)
{
  double accel_fact = ((a*tsamp) / (2 * 299792458.0));
  double size_by_2  = (double)size/2.0;
  BlockCalculator calc(size,max_blocks,max_threads);
  for (int ii=0;ii<calc.size();ii++)
    resample_kernel<<< calc[ii].blocks,max_threads >>>(d_idata, d_odata,
						       accel_fact,
						       size,
						       size_by_2,
						       calc[ii].data_idx);
  ErrorChecker::check_cuda_error("Error from device_resample");
}

//------------------Circular Orbit Search Template Bank Resampler-----------------//

__device__ unsigned long getCircular_orbit_index(unsigned long idx,
                                  double n, double a1, double phi, double zero_offset,
                                  double tsamp, double inverse_tsamp)

{

    double t = idx * tsamp;
    //double mean_anomaly = n * t + phi;
    double mean_anomaly = n * t - phi;
    double sine_mean_anomaly = sin(mean_anomaly);
    //return __double2ull_rn(idx - (a1 * sine_mean_anomaly * inverse_tsamp - zero_offset));
    return __double2ull_rn(idx + (a1 * sine_mean_anomaly * inverse_tsamp - zero_offset));

}


__global__ void resample_circular_kernel(float* input_d,
                                  float* output_d,
                                  double n, double a1, double phi, double zero_offset,
                                  double tsamp, double inverse_tsamp, 
                                  double size)

{
  for( unsigned long idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
  {
    unsigned long out_idx = getCircular_orbit_index(idx, n, a1, phi, zero_offset,
                                  tsamp, inverse_tsamp);
    if (out_idx <= size - 1){
        output_d[idx] = input_d[out_idx];
    }
    else {
        output_d[idx] = 0.0; // Zero padding if resampled data needs a bin above fft_size
    }
  }
}
// Interpolate only the delay, never the sampled amplitude.  For a
// segment of 256 samples, |f - linear(f)| <= max|f''|*256^2/8.
// Near any half-integer evaluate the original double sine instead.
__global__ void anchors_kernel(double* offsets, double n,double a1,double phi,
                              double zero,double dt,double inv,unsigned size) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>size/256) return;
  offsets[i]=a1*sin(n*((i*256u)*dt)-phi)*inv-zero;
}
__global__ void circular_linear(const float* __restrict__ input,float* __restrict__ output,
                const double* __restrict__ offsets,double n,double a1,double phi,
                double zero,double dt,double inv,unsigned size) {
  unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
  const unsigned tile=idx>>8;
  double lo=offsets[tile],hi=offsets[tile+1];
  // In a tile whose endpoints are strictly within the same rounding
  // interval, every interior sample has that shift as well.
  int nearest=__double2int_rn(lo);
  if(fabs(lo-nearest)>=0.499998 || fabs(hi-nearest)>=0.499998) {
    double shift=lo+(hi-lo)*((idx&255)*(1.0/256.0));
    nearest=__double2int_rn(shift);
    if(fabs(shift-nearest)>=0.499998) {
      unsigned long src=getCircular_orbit_index(idx,n,a1,phi,zero,dt,inv);
      output[idx]=(src<size)?input[src]:0.f;
      return;
    }
  }
  unsigned src=idx+nearest;
  output[idx]=(src<size)?input[src]:0.f;
}
struct OrbitAnchors {
  double* ptr=nullptr;
  ~OrbitAnchors() { if(ptr) cudaFree(ptr); }
};

void device_circular_orbit_resampler(float * d_idata, float * d_odata, double n, double a1, double phi, double tsamp, double inverse_tsamp,  size_t size, unsigned int max_threads, unsigned int max_blocks)
{
 
    /* At t = 0, the n * t term vanishes */
  double zero_offset = a1 * -1 * sin(phi) * inverse_tsamp;

  unsigned blocks = size/max_threads + 1;
  if (blocks > max_blocks)
    blocks = max_blocks;
  if(size==(1u<<25) && fabs(n)<=0.0003 && fabs(a1)<=3.01 &&
     fabs(phi)<6.4 && tsamp>0.00030 && tsamp<0.00031 &&
     fabs(inverse_tsamp)<3400 && !std::getenv("PS_ORIG_RESAMPLE")) {
    static thread_local OrbitAnchors table;
    if(!table.ptr && cudaMalloc(&table.ptr,(size/256+1)*sizeof(double))!=cudaSuccess)
      throw std::runtime_error("Orbit anchor allocation failed");
    anchors_kernel<<<size/65536+1,256>>>(table.ptr,n,a1,phi,zero_offset,tsamp,inverse_tsamp,size);
    circular_linear<<<size/256,256>>>(d_idata,d_odata,table.ptr,n,a1,phi,zero_offset,tsamp,inverse_tsamp,size);
  } else resample_circular_kernel<<< blocks,max_threads >>>(d_idata, d_odata, n,
  a1, phi, zero_offset, tsamp, inverse_tsamp, (double) size);
  ErrorChecker::check_cuda_error("Error from device_circular_orbit_resampler");
}

//--------------------Elliptical Orbit Search Template Bank Resampler-----------------//

__device__ unsigned long get_ell8_resampler_idx(unsigned long idx, double n, double a1, double phi, 
    double omega, double ecc, double zero_offset,
    double tsamp, double inverse_tsamp,  double c0, double c1, double c2, double c3, double c4, double c5, double c6, double c7, 
    double s1, double s2, double s3, double s4, double s5, double s6, double s7)

{

    double t = idx * tsamp;
    double mean_anomaly = n * t - phi;

    double cosE = c0 + c1 * cos(mean_anomaly) + c2 * cos(2 * mean_anomaly) + c3 * cos(3 * mean_anomaly) + c4 * cos(4 * mean_anomaly) + c5 * cos(5 * mean_anomaly) + c6 * cos(6 * mean_anomaly) + c7 * cos(7 * mean_anomaly);

    //The variable below is called sinE for brevity. It is actually sqrt(1-e**2) * sinE Power expansion
    double sinE = s1 * sin(mean_anomaly) + s2 * sin(2 * mean_anomaly) + s3 * sin(3 * mean_anomaly) + s4 * sin(4 * mean_anomaly) + s5 * sin(5 * mean_anomaly) + s6 * sin(6 * mean_anomaly) + s7 * sin(7 * mean_anomaly);
   
    double bin_offset = a1 * (sin(omega) * cosE + cos(omega) * sinE) * inverse_tsamp  - zero_offset;

 
    return __double2ull_rn(idx + bin_offset);
}

__global__ void ell8_resampler_kernel(float* input_d, float* output_d,
    double n, double a1, double phi, double omega, double ecc, double zero_offset,  
    double tsamp, double inverse_tsamp, double c0, double c1, double c2, double c3, double c4, double c5, double c6, double c7, 
    double s1, double s2, double s3, double s4, double s5, double s6, double s7, double size)


{
  for( unsigned long idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
  {

    unsigned long out_idx = get_ell8_resampler_idx(idx, n, a1, phi, omega, ecc, zero_offset,
    tsamp, inverse_tsamp, c0, c1, c2, c3, c4, c5, c6, c7, s1, s2, s3, s4, s5, s6, s7);

    if (out_idx <= size - 1){
        output_d[idx] = input_d[out_idx];
    }
   /* Zero padding if resampled data needs a bin above fft_size */
    else{
        output_d[idx] = 0.0;
    }
  }
}

/* The fn. below is an implementation of the fast ell8 5-D resampler!*/

void device_ell8_resampler(float * d_idata, float * d_odata, double n, double a1, double phi, double omega, double ecc, double tsamp, double inverse_tsamp, size_t size, unsigned int max_threads, unsigned int max_blocks)
{
    /* These values were taken from Dhurandhar et al. 2000. Original derivation can be found in 
     L. G. Taff, Celestial Mechanics (John Wiley and Sons, Inc., New York 1985), pp. 58-61.
     Here we expand the taylor series to 7th order which should cover upto ecc 0.8. If your system is more eccentric, consider
     adding higher order terms. Future versions of the software will expand the order depending on the ecc' */
   
   /* Original expression is given below. To make the code faster, we will get rid of the division terms. 
    c0 = -0.5 * ecc
    c1 = 1 - (3/8) * ecc**2 + (5/192) * ecc**4 - (7/9216) * ecc**6
    c2 = 0.5 * ecc - (1/3) * ecc**3 + (1/16) * ecc**5
    c3 = (3/8) * ecc**2 - (45/128) * ecc**4 + (567/5120) * ecc**6
    c4 = (1/3) * ecc**3 - (2/5) * ecc**5
    c5 = (125/384) * ecc**4 - (4375/9216) * ecc**6
    c6 = (27/80) * ecc**5
    c7 = (16807/46080) * ecc**6

    s1 = 1 - (5/8) * ecc**2 - (11/192) * ecc**4 - (457/9216) * ecc**6
    s2 = (1/2) * ecc - (5/12) * ecc**3 + (1/24) * ecc**5
    s3 = (3/8) * ecc**2 - (51/128) * ecc**4 + (543/5120) * ecc**6
    s4 = (1/3) * ecc**3 - (13/30) * ecc**5
    s5 = (125/384) * ecc**4 - (4625/9216) * ecc**6
    s6 = (27/80) * ecc**5
    s7 = (16807/46080) * ecc**6 */

                                          
    double c0 = -0.5 * ecc;
    double c1 = 1 - 0.375 * pow(ecc, 2) + 0.02604166666 * pow(ecc, 4) - 0.00075954861 * pow(ecc, 6);
    double c2 = 0.5 * ecc - 0.33333333 * pow(ecc, 3) + 0.0625 * pow(ecc, 5);
    double c3 = 0.375 * pow(ecc, 2) - 0.3515625 * pow(ecc, 4) + 0.1107421875 * pow(ecc, 6);
    double c4 = 0.33333333 * pow(ecc, 3) - 0.4 * pow(ecc, 5);
    double c5 = 0.32552083333 * pow(ecc, 4) - 0.47471788194 * pow(ecc, 6);
    double c6 = 0.3375 * pow(ecc, 5);
    double c7 = 0.36473524305 * pow(ecc, 6);

    double s1 = 1 - 0.625 * pow(ecc, 2) - 0.05729166666 * pow(ecc, 4) - 0.04958767361 * pow(ecc, 6);
    double s2 = 0.5 * ecc - 0.41666666666 * pow(ecc, 3) + 0.04166666666 * pow(ecc, 5);
    double s3 = 0.375 * pow(ecc, 2) - 0.3984375 * pow(ecc, 4) + 0.1060546875 * pow(ecc, 6);
    double s4 = 0.33333333 * pow(ecc, 3) - 0.43333333333 * pow(ecc, 5);
    double s5 = 0.32552083333 * pow(ecc, 4) - 0.50184461805 * pow(ecc, 6);
    double s6 = 0.3375 * pow(ecc, 5);
    double s7 = 0.36473524305 * pow(ecc, 6);

     /* At t = 0, the n * t term vanishes */
    /* cos(-phi) = cos(phi) and sin(-phi) = -sin(phi), so all sinE gets terms get multiplied by -1. */
    double cosE = c0 + c1 * cos(phi) + c2 * cos(2 * phi) + c3 * cos(3 * phi) + c4 * cos(4 * phi) + c5 * cos(5 * phi) + c6 * cos(6 * phi) + c7 * cos(7 * phi);

    //variable name is sinE for brevity. Mathematically it is sqrt(1-e**2) * sin(E).
    double sinE = s1 * -1 * sin(phi) + s2 * -1 * sin(2 * phi) + s3 * -1 * sin(3 * phi) + s4 * -1 * sin(4 * phi) + s5 * -1 * sin(5 * phi) + s6 * -1 * sin(6 * phi) + s7 * -1 * sin(7 * phi);

    double zero_offset = a1 * (cos(omega) * cosE + sin(omega) * sinE) * inverse_tsamp;
    unsigned blocks = size/max_threads + 1;
  
    if (blocks > max_blocks)
        blocks = max_blocks;
        
        ell8_resampler_kernel<<< blocks,max_threads >>>(d_idata, d_odata,
                         n, a1, phi, omega, ecc, zero_offset, tsamp, inverse_tsamp, 
                         c0, c1, c2, c3, c4, c5, c6, c7, s1, s2, s3, s4, s5, s6, s7, (double) size);

    ErrorChecker::check_cuda_error("Error from device_ell8_resampler");
}

//-----Elliptical Orbit Exact Resampler-----//

__device__ double get_bt_model_resampler_idx(unsigned long idx, double n, double a1, 
    double phi, double omega, double ecc, double tsamp, double inverse_tsamp, double zero_offset)

{

double t = idx * tsamp;
double mean_anomaly = n * t - phi;
double eccentric_anomaly = mean_anomaly + ecc * sin(mean_anomaly) * (1. + ecc * cos(mean_anomaly));

//Computing eccentric anomaly by iterating kepler's equation
// initializing to large value
double du = 1.;
while(abs(du) > 1.0e-13)
{
    du = (mean_anomaly - (eccentric_anomaly - ecc * sin(eccentric_anomaly)))/(1.0 - ecc * cos(eccentric_anomaly));
    eccentric_anomaly+= du;
}

double roemer_delay = a1  * ((cos(eccentric_anomaly) - ecc) * sin(omega) + sqrt(1 - pow(ecc,2)) * sin(eccentric_anomaly) * cos(omega)) * inverse_tsamp;

double roemer_delay_final = roemer_delay - zero_offset;

return __double2ull_rn(idx + roemer_delay_final);
}


__global__ void bt_model_resampler_kernel(float* d_idata, 
    float* d_odata,
    double n, double a1, double phi, double omega, double ecc,
    double tsamp, double inverse_tsamp, double size, double zero_offset)

{
for( unsigned long idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
{
unsigned long out_idx = get_bt_model_resampler_idx(idx, n, a1, phi, omega, ecc, tsamp, inverse_tsamp, zero_offset);

    if (out_idx < size)
{
    d_odata[idx] = d_idata[out_idx];

}
else
{
    d_odata[idx] = 0.0; // Zero padding if resampled data needs a bin above fft_size

}

}
}

void device_bt_model_resampler(float* d_idata, float* d_odata,
    double n, double a1, double phi, double omega, double ecc, 
    double tsamp, double inverse_tsamp, unsigned int size, unsigned int max_threads, unsigned int max_blocks)
{

//Calculating the zero offset
double mean_anomaly_t0 = -1 * phi;
double eccentric_anomaly_t0 = mean_anomaly_t0 + ecc * sin(mean_anomaly_t0) * (1. + ecc * cos(mean_anomaly_t0));
//Computing eccentric anomaly at t=0 by iterating kepler's equation
double du_t0 = 1.;
while(abs(du_t0) > 1.0e-8)
{
    du_t0 = (mean_anomaly_t0 - (eccentric_anomaly_t0 - ecc * sin(eccentric_anomaly_t0)))/(1.0 - ecc * cos(eccentric_anomaly_t0));
    eccentric_anomaly_t0+= du_t0;
}
//Calculating the roemer delay at t=0 and converting to bins
double zero_offset = a1  * ((cos(eccentric_anomaly_t0) - ecc) * sin(omega) + sqrt(1 - pow(ecc,2)) * sin(eccentric_anomaly_t0) * cos(omega)) * inverse_tsamp;

 unsigned blocks = size/max_threads + 1;
 if (blocks > max_blocks)
   blocks = max_blocks;

 bt_model_resampler_kernel<<< blocks,max_threads >>>(d_idata, d_odata, n, a1, phi, omega, ecc, tsamp, inverse_tsamp, (double) size, zero_offset);

 ErrorChecker::check_cuda_error("Error from device_bt_model_resampler");
}

//---Interpolator resampler---------------------//

__device__ double get_roemer_delay_bt_model_elliptical(unsigned long idx, double n, double a1, 
    double phi, double omega, double ecc, double tsamp)

{

double t = idx * tsamp;
double mean_anomaly = n * t - phi;
double eccentric_anomaly = mean_anomaly + ecc * sin(mean_anomaly) * (1. + ecc * cos(mean_anomaly));

//Computing eccentric anomaly by iterating kepler's equation
// initializing to large value
double du = 1.;
while(abs(du) > 1.0e-13)
{
    du = (mean_anomaly - (eccentric_anomaly - ecc * sin(eccentric_anomaly)))/(1.0 - ecc * cos(eccentric_anomaly));
    eccentric_anomaly+= du;
}

double roemer_delay = a1  * ((cos(eccentric_anomaly) - ecc) * sin(omega) + sqrt(1 - pow(ecc,2)) * sin(eccentric_anomaly) * cos(omega));

return roemer_delay;
}

__global__ void subtract_roemer_delay_bt_model_elliptical_kernel(double* d_t_binary_grid_ptr, double* d_t_telescope_nonuniform_ptr,
    double n, double a1, double phi, double omega, double ecc,
    double tsamp, double size)

{
for( unsigned long idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
{
    double roemer_delay = get_roemer_delay_bt_model_elliptical(idx, n, a1, phi, omega, ecc, tsamp);
    //Subtracting the roemer delay from the binary grid time to get the telescope non-uniform time
    d_t_telescope_nonuniform_ptr[idx] = d_t_binary_grid_ptr[idx] - roemer_delay; 


}
}

void device_subtract_roemer_delay_elliptical_bt_model(double* d_t_binary_grid_ptr, double* d_t_telescope_nonuniform_ptr,
    double n, double a1, double phi, double omega, double ecc, 
    double tsamp, unsigned int size, unsigned int max_threads, unsigned int max_blocks)
{

 unsigned blocks = size/max_threads + 1;
 if (blocks > max_blocks)
   blocks = max_blocks;

   subtract_roemer_delay_bt_model_elliptical_kernel<<< blocks,max_threads >>>(d_t_binary_grid_ptr, d_t_telescope_nonuniform_ptr, n,
 a1, phi, omega, ecc, tsamp, (double) size);

 ErrorChecker::check_cuda_error("Error from device_subtract_roemer_delay_elliptical_bt_model");
}


__device__ double get_roemer_delay_circular(unsigned long idx,
    double n, double a1, double phi, double tsamp)

{

double t = idx * tsamp;
double mean_anomaly = n * t - phi;
double sine_mean_anomaly = sin(mean_anomaly);
double roemer_delay = a1 * sine_mean_anomaly;
return roemer_delay;
}


__global__ void subtract_roemer_delay_circular_kernel(double* d_t_binary_grid_ptr, double* d_t_telescope_nonuniform_ptr,
    double n, double a1, double phi, double tsamp, double size)

{
for( unsigned long idx = blockIdx.x*blockDim.x + threadIdx.x ; idx < size ; idx += blockDim.x*gridDim.x )
{
    double roemer_delay = get_roemer_delay_circular(idx, n, a1, phi, tsamp);
    //Subtracting the roemer delay from the binary grid time to get the telescope non-uniform time
    d_t_telescope_nonuniform_ptr[idx] = d_t_binary_grid_ptr[idx] - roemer_delay; 


}
}

void device_subtract_roemer_delay_circular(double* d_t_binary_grid_ptr, double* d_t_telescope_nonuniform_ptr,
    double n, double a1, double phi, double tsamp, unsigned int size, unsigned int max_threads, unsigned int max_blocks)
{

 unsigned blocks = size/max_threads + 1;
 if (blocks > max_blocks)
   blocks = max_blocks;

   subtract_roemer_delay_circular_kernel<<< blocks,max_threads >>>(d_t_binary_grid_ptr, d_t_telescope_nonuniform_ptr, n,
 a1, phi, tsamp, (double) size);

 ErrorChecker::check_cuda_error("Error from device_subtract_roemer_delay_circular");
}


//------------ 1D LERP RESAMPLER----------------//

/* 1. Lerp Algorithm equivalent to np.interp and scipy.interpolate.interp1d in python

Definitions:
xp --> xarray of data --> device_roemer_delay_removed_timeseries
yp --> yarray of data --> input_d
x ----> xarray where we want to evaulate the interpolated values ---> output_samples_array. For our case size == x_len == size
y ----> yarray we want to calculate ---> output_d
size ---> len(xp) == len(yp)
x_size ---> len(x) 

Assume xp is sorted in ascending order.
1. For each value of x, find the segment/interval in xp that contains x. Use a binary search algorithm. Scales as O(logn)
2. Use equation y=mx+b to calculate interpolated value based on the segment chosen from step 1.
*/


__device__ void bsearch_range(double *a, double key, unsigned long len_a, unsigned long *idx){
    unsigned long lower = 0;
    unsigned long upper = len_a;
    unsigned long midpt;
    while (lower < upper){
  
      // '>>1' is the right bitshift operator which is equivalent to dividing by 2 for unsigned numbers.
  
      midpt = (lower + upper)>>1;
      if (a[midpt] < key) lower = midpt +1;
      else upper = midpt;
      }
    *idx = lower;
    return;
    }

__global__ void resample_using_1D_lerp_kernel(double *d_t_telescope_nonuniform_ptr, float  *input_d, unsigned long size, double *d_t_binary_target_ptr, float *output_d){
  
    for (unsigned long i = threadIdx.x+blockDim.x*blockIdx.x; i < size; i+=gridDim.x*blockDim.x){
    
      double target_val = d_t_binary_target_ptr[i];
      if ((target_val > d_t_telescope_nonuniform_ptr[0]) && (target_val <= d_t_telescope_nonuniform_ptr[size - 1])){
        unsigned long idx;
        bsearch_range(d_t_telescope_nonuniform_ptr, target_val, size, &idx);
        double xlv = d_t_telescope_nonuniform_ptr[idx - 1];
        double xrv = d_t_telescope_nonuniform_ptr[idx];
        double ylv = input_d[idx - 1];
        double yrv = input_d[idx];

       // y  =      m                *   x       + b
       output_d[i] = ((yrv-ylv)/(xrv-xlv)) * (target_val-xlv) + ylv;
      }
         

    }

  }


void device_resample_using_1D_lerp(double *d_t_telescope_nonuniform_ptr, float  *input_d, 
    unsigned long size, double *d_t_binary_target_ptr, float *output_d,
    unsigned int max_threads, unsigned int max_blocks)
{

unsigned blocks = size/max_threads + 1;
if (blocks > max_blocks)
  blocks = max_blocks;
resample_using_1D_lerp_kernel<<< blocks,max_threads >>>(d_t_telescope_nonuniform_ptr, input_d, size, d_t_binary_target_ptr, output_d);

ErrorChecker::check_cuda_error("Error from device_resample_using_1D_lerp");
}
//------------------peak finding-----------------//
//defined here as (although Thrust based) requires CUDA functors

struct greater_than_threshold : thrust::unary_function<thrust::tuple<int,float>,bool>
{
  float threshold;
  __device__ bool operator()(thrust::tuple<int,float> t) { return thrust::get<1>(t) > threshold; }
  greater_than_threshold(float thresh):threshold(thresh){}
};

int device_find_peaks(int n, int start_index, float * d_dat,
		      float thresh, int * indexes, float * snrs,
		      thrust::device_vector<int>& d_index,
		      thrust::device_vector<float>& d_snrs,
		      cached_allocator& policy)
{

  using thrust::tuple;
  using thrust::counting_iterator;
  using thrust::zip_iterator;
  // Wrap the device pointer to let Thrust know
  thrust::device_ptr<float> dptr_dat(d_dat + start_index);
  typedef thrust::device_vector<float>::iterator snr_iterator;
  typedef thrust::device_vector<int>::iterator indices_iterator;
  thrust::counting_iterator<int> iter(start_index);
  zip_iterator<tuple<counting_iterator<int>,thrust::device_ptr<float> > > zipped_iter = make_zip_iterator(make_tuple(iter,dptr_dat));
  zip_iterator<tuple<indices_iterator,snr_iterator> > zipped_out_iter = make_zip_iterator(make_tuple(d_index.begin(),d_snrs.begin()));

  //apply execution policy to get some speed up
  int num_copied = thrust::copy_if(thrust::cuda::par(policy), zipped_iter, zipped_iter+n-start_index,
				   zipped_out_iter,greater_than_threshold(thresh)) - zipped_out_iter;
  thrust::copy(d_index.begin(),d_index.begin()+num_copied,indexes);
  thrust::copy(d_snrs.begin(),d_snrs.begin()+num_copied,snrs);
  ErrorChecker::check_cuda_error("Error from device_find_peaks;");
  return(num_copied);
}

//------------------rednoise----------------//

template<typename T>
struct square {
    __host__ __device__ inline
    T operator()(const T& x) { return x*x; }
};

template<typename T>
float GPU_rms(T* d_collection,int nsamps, int min_bin)
{
  T rms_sum;
  float rms;

  using thrust::device_ptr;
  static thread_local cached_allocator scratch;
  rms_sum = thrust::transform_reduce(thrust::cuda::par(scratch),device_ptr<T>(d_collection)+min_bin,
				     device_ptr<T>(d_collection)+nsamps,
				     square<T>(),T(0),thrust::plus<T>());
  rms = sqrt(float(rms_sum)/float(nsamps-min_bin));
  return rms;
}

template<typename T>
float GPU_mean(T* d_collection,int nsamps, int min_bin)
{
  float mean;
  T m_sum;

  using thrust::device_ptr;
  static thread_local cached_allocator scratch;
  m_sum = thrust::reduce(thrust::cuda::par(scratch),device_ptr<T>(d_collection)+min_bin,
			 device_ptr<T>(d_collection)+nsamps);

  if (!ErrorChecker::defer_barriers()) cudaDeviceSynchronize();
  mean = float(m_sum)/float(nsamps-min_bin);

  return mean;
}

template<typename T>
void GPU_remove_baseline(T* d_collection, int nsamps){
  float mean  = 0.0;

  int count = 0;
  do{
    mean = GPU_mean(d_collection, nsamps, 0);

    thrust::for_each(thrust::device_ptr<T>(d_collection),
        thrust::device_ptr<T>(d_collection)+nsamps,thrust::placeholders::_1 -= mean);


    if(count++ > 100) break;

  }while(abs(mean) > 5e-7 * nsamps);

}


template<typename T>
void GPU_fill(T* start, T* end, T value){
  thrust::device_ptr<T> ar_start(start);
  thrust::device_ptr<T> ar_end(end);
  thrust::fill(ar_start,ar_end,value);
  ErrorChecker::check_cuda_error("Error in GPU_fill");
}

template void GPU_fill<float>(float*, float*, float);
template float GPU_rms<float>(float*,int,int);
template float GPU_mean<float>(float*,int,int);

template void GPU_remove_baseline<float>(float*,int);

__global__
void normalisation_kernel(float*d_powers, float mean, float sigma,
			  size_t size, size_t gulp_idx)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_idx;
  if (idx>=size)
    return;
  float val = d_powers[idx];
  val-=mean;
  val/=sigma;
  d_powers[idx] = val;
}

void device_normalise(float* d_powers,
		      float mean,
		      float sigma,
		      unsigned int size,
		      unsigned int max_blocks,
		      unsigned int max_threads)
{
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++)
    normalisation_kernel<<<calc[ii].blocks,max_threads>>>(d_powers,mean,sigma,size,
							  calc[ii].data_idx);
  ErrorChecker::check_cuda_error("Error from device_normalise");
}


//old normalisation routine used after a different
//rednoise algorithm was applied
void device_normalise_spectrum(int nsamp,
			       float* d_power_spectrum,
			       float* d_normalised_power_spectrum,
			       int min_bin,
			       float * sigma)
{
  float mean;
  float rms;
  float meansquares;

  if (*sigma==0.0) {
    mean = GPU_mean(d_power_spectrum,nsamp,min_bin);
    rms = GPU_rms(d_power_spectrum,nsamp,min_bin);
    meansquares = rms*rms;
    *sigma = sqrt(meansquares - (mean*mean));
  }

  thrust::transform(thrust::device_ptr<float>(d_power_spectrum),
                    thrust::device_ptr<float>(d_power_spectrum)+nsamp,
                    thrust::make_constant_iterator(*sigma),
                    thrust::device_ptr<float>(d_normalised_power_spectrum),
                    thrust::divides<float>());
  ErrorChecker::check_cuda_error("Error from device_normalise_spectrum");
}


//--------------Time series folder----------------//
/*
__global__
void fold_filterbank_kernel(float* input, float* output, unsigned* count,
			    unsigned nchans, float tsamp_by_period,
			    double accel_fact, unsigned nbins,
			    float nrots_per_subint, unsigned nsamps,
			    unsigned offset)
{
  extern __shared__ peasoup_fold_plan plan [];

  unsigned first_samp;
  unsigned samp;
  float rotation;
  float int_part;
  float frac_part;
  unsigned in_idx_partial,in_idx;
  unsigned out_idx_partial,out_idx;

  //Start in time domain and calculate output
  //phasebin an subint for each sample in the block

  first_samp = blockIdx.x*blockDim.x + offset;
  samp = first_samp + threadIdx.x;
  rotation = (samp + samp*accel_fact*(samp-nsamps))*tsamp_by_period;
  frac_part = modf(rotation,&int_part);
  plan[threadIdx.x].subint = __float2uint_rd(rotation/nrots_per_subint);
  plan[threadIdx.x].phasebin = __float2uint_rd(frac_part*nbins);

  //Sync and move to channel domain to preserve
  //memory bandwidth

  __sync_threads();

  for (jj=0; jj<blockDim.x; jj++)
    {
      in_idx_partial = (jj+first_samp)*nchans;

      //These are shared memory broadcasts
      out_idx_partial = nbins*nchans*plan[jj].subint + nchan*plan[jj].bin;

      for (ii=threadIdx.x; ii<nchans; ii+=blockDim.x)
	{
	  in_idx = in_idx_partial+ii;
	  out_idx = out_idx_partial+ii;
	  output[out_idx] += input[in_idx];
	  count[out_idx]++;
	}
    }
}


int device_fold_filterbank(float* input, float* output, unsigned* count,
			   float tsamp, float period, float acceleration,
			   unsigned nsubints, unsigned nbins, unsigned nchans,
			   unsigned total_nsamps, unsigned nsamps, unsigned offset,
			   unsigned max_blocks, unsigned max_threads)
{

  float tobs = total_nsamps*tsamp;
  float nrots = tobs/period;
  float nrots_per_subint = nrots/nsubints;
  float tsamp_by_period = tsamp_by_period;
  double accel_fact = ((acceleration * tsamp) / (2 * 299792458.0));
  unsigned mem_size_bytes = nsamps*sizeof(peasoup_fold_plan);
  fold_filterbank_kernel<<<max_blocks,max_threads,mem_size_bytes>>>
    (input, output, count, nchans, tsamp_by_period, accel_fact, nbins,
     nrots_per_subint, nsamps, offset);

     }*/


__global__
void fold_time_series_kernel(float* input, float* output,
			     size_t nsubints,
			     size_t nbins, size_t nsamps_per_subint,
			     double tsamp_by_period)
{
  extern __shared__ float block [];
  float* soutput = (float*) &block[0];
  int* count = (int*) &block[nbins];

  //one block per subint
  size_t data_idx = nsamps_per_subint*blockIdx.x + threadIdx.x;
  size_t ii,jj;
  int idx;

  if (threadIdx.x>nbins)
    return;

  //zero output shared memory
  for (ii=threadIdx.x; ii<nbins; ii+=blockDim.x){
    soutput[ii] = 0;
    count[ii] = 1;
  }
  //read all data for a subint
  double int_part,float_part;

  for (jj = data_idx; jj < (data_idx + nsamps_per_subint); jj += blockDim.x)
    {
      float_part = modf(jj*tsamp_by_period,&int_part);
      idx = __double2int_rd(float_part * nbins);
      atomicAdd(&soutput[idx], input[jj]);
      atomicAdd(&count[idx], 1);
    }

  for (ii=threadIdx.x; ii<nbins; ii+=blockDim.x)
    output[blockIdx.x * nbins + ii] = soutput[ii]/count[ii];
}

void device_fold_timeseries(float* input, float* output,
			    size_t nsamps, size_t nsubints,
			    double period, double tsamp, int nbins,
			    size_t max_blocks, size_t max_threads)
{
  size_t nsamps_per_subint = nsamps/nsubints;
  double tsamp_by_period = tsamp/period;

  if (nbins*sizeof(float)*2>16384){
    ErrorChecker::throw_error("device_fold_timeseries: nbins must be less than 2048");
    return;
  }

  fold_time_series_kernel<<<nsubints,nbins,2*nbins*nsubints*sizeof(float)>>>
    (input,output,nsubints,nbins,nsamps_per_subint,tsamp_by_period);
  ErrorChecker::check_cuda_error("Error from device_fold_timeseries.");
}

//--------------FoldOptimiser------------//

__device__ inline cuComplex cuCexpf(cuComplex z)
{
  cuComplex res;
  float t = expf(z.x);
  sincosf(z.y, &res.y, &res.x);
  res.x *= t;
  res.y *= t;
  return res;
}

__global__
void shift_array_generator_kernel(cuComplex* shift_ar, unsigned int shift_ar_size,
				  unsigned int nbins, unsigned int nints,
				  unsigned int nshift, float* shifts,
				  float two_pi)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= shift_ar_size)
    return;
  float subint = idx/nbins%nints;
  unsigned int shift_idx = idx/(nbins*nints);
  unsigned int bin = idx%nbins;
  float shift = subint/nints * shifts[shift_idx];
  float ramp = bin*two_pi/nbins;
  if (bin>nbins/2)
    ramp-=two_pi;
  cuComplex tmp1 = make_cuComplex(0.0,-1*ramp*shift);
  cuComplex tmp2 = cuCexpf(tmp1);
  shift_ar[idx] = tmp2;
}

__global__
void template_generator_kernel(cuComplex* templates, unsigned int nbins, unsigned int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  unsigned int bin = idx%nbins;
  unsigned int template_idx = idx/nbins;
  float val = (bin<=template_idx);
  templates[idx] = make_cuComplex(val,0.0);
}

__global__
void multiply_by_shift_kernel(cuComplex* input, cuComplex* output,
			      cuComplex* shift_array, unsigned int nbins_by_nints,
			      unsigned int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  unsigned int in_idx = idx%(nbins_by_nints);
  output[idx] = cuCmulf(input[in_idx],shift_array[idx]);
}

__global__
void collapse_subints_kernel(cuComplex* input, cuComplex* output,
			     unsigned int nbins, unsigned int nints,
			     unsigned int nbins_by_nints, unsigned int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  unsigned int bin = idx%nbins;
  unsigned int fold = idx/nbins;
  unsigned int in_idx = (fold*nbins_by_nints)+bin;
  cuComplex val =  make_cuComplex(0.0,0.0);
  for (int ii=0;ii<nints;ii++)
    val = cuCaddf(val,input[in_idx+ii*nbins]);
  output[idx] = val;
}

__global__
void multiply_by_template_kernel(cuComplex* input, cuComplex* output,
				 cuComplex* templates, unsigned int nbins,
				 unsigned int nshifts, unsigned int nbins_by_nshifts,
				 unsigned int size, unsigned int step)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  unsigned int template_idx = idx/nbins_by_nshifts;
  unsigned int bin = idx%nbins;
  unsigned int shift = idx%nbins_by_nshifts;
  float width = (template_idx+1.0);
  cuComplex normalisation_factor = make_cuComplex(sqrtf(width),0.0);
  if (bin==0)
    output[idx] = make_cuComplex(0.0,0.0);
  else
    output[idx] = cuCdivf(cuCmulf(input[shift],templates[template_idx*nbins+bin]),normalisation_factor);
}

__global__
void cuCabsf_kernel(cuComplex* input, float* output, unsigned int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  output[idx] = cuCabsf(input[idx]);
}

__global__
void real_to_complex_kernel(float* input, cuComplex* output, unsigned int size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  output[idx] = make_cuComplex(input[idx],0.0);
}

unsigned int device_argmax(float* input, unsigned int size)
{
  thrust::device_ptr<float> ptr(input);
  thrust::device_ptr<float> max_elem = thrust::max_element(ptr,ptr+size);
  ErrorChecker::check_cuda_error("Error from thrust::max_element in device_argmax");
  return thrust::distance(ptr,max_elem);
}

void device_real_to_complex(float* input, cuComplex* output, unsigned int size,
			    unsigned int max_blocks, unsigned int max_threads)
{
  BlockCalculator calc(size,max_blocks,max_threads);
  for (int ii=0;ii<calc.size();ii++)
    real_to_complex_kernel<<<calc[ii].blocks,max_threads>>>(input,output,size);
  ErrorChecker::check_cuda_error("Error from device_real_to_complex");
  return;
}


void device_get_absolute_value(cuComplex* input, float* output, unsigned int size,
			       unsigned int max_blocks, unsigned int max_threads)
{
  BlockCalculator calc(size,max_blocks,max_threads);
  for (int ii=0;ii<calc.size();ii++)
    cuCabsf_kernel<<<calc[ii].blocks,max_threads>>>(input,output,size);
  ErrorChecker::check_cuda_error("Error from device_get_absolute_value");
  return;
}

void device_generate_shift_array(cuComplex* shifted_ar,
                                 unsigned int shifted_ar_size,
                                 unsigned int nbins, unsigned int nints,
                                 unsigned int nshift, float* shifts,
                                 unsigned int max_blocks, unsigned int max_threads)
{
  float two_pi = 2*3.14159265359;
  BlockCalculator calc(shifted_ar_size,max_blocks,max_threads);
  for (int ii=0;ii<calc.size();ii++)
    shift_array_generator_kernel<<<calc[ii].blocks,max_threads>>>(shifted_ar, shifted_ar_size, nbins,
								  nints, nshift, shifts, two_pi);
  ErrorChecker::check_cuda_error("Error from device_generate_shift_array");
  return;
}

void device_generate_template_array(cuComplex* templates, unsigned int nbins,
				    unsigned int size, unsigned int max_blocks,
				    unsigned int max_threads)
{
  BlockCalculator calc(size,max_blocks,max_threads);
  for (int ii=0;ii<calc.size();ii++){
    template_generator_kernel<<<calc[ii].blocks,max_threads>>>(templates, nbins, size);
  }
  ErrorChecker::check_cuda_error("Error from device_generate_template_array");
  return;
}

void device_multiply_by_shift(cuComplex* input, cuComplex* output,
                              cuComplex* shift_array, unsigned int size,
			      unsigned int nbins_by_nints,
			      unsigned int max_blocks, unsigned int max_threads)
{
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++){
    multiply_by_shift_kernel<<<calc[ii].blocks,max_threads>>>(input,output,shift_array,
							      nbins_by_nints,size);
  }
  ErrorChecker::check_cuda_error("Error from device_multiply_by_shift");
  return;
}

void device_collapse_subints(cuComplex* input, cuComplex* output,
			     unsigned int nbins, unsigned int nints,
			     unsigned int size, unsigned int max_blocks,
			     unsigned int max_threads)
{
  unsigned int nbins_by_nints = nbins*nints;
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++){
    collapse_subints_kernel<<<calc[ii].blocks,max_threads>>>(input,output,nbins,
							     nints,nbins_by_nints,size);
  }
  ErrorChecker::check_cuda_error("Error from device_collapse_subints");
  return;
}

void device_multiply_by_templates(cuComplex* input, cuComplex* output,
				  cuComplex* templates, unsigned int nbins,
				  unsigned int nshifts,
				  unsigned int size, unsigned int step,
				  unsigned int max_blocks, unsigned int max_threads)
{
  unsigned int nbins_by_nshifts = nbins*nshifts;
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++){
    multiply_by_template_kernel<<<calc[ii].blocks,max_threads>>>(input,output,templates,
								 nbins,nshifts,nbins_by_nshifts,
								 size,step);
  }
  ErrorChecker::check_cuda_error("Error from device_multiply_by_templates");
  return;
}

//--------------Rednoise stuff--------------//

//Ben Barsdells median scrunching algorithm from Heimdall
/*
  Note: The implementations of median3-5 here can be derived from
          'sorting networks'.
*/

inline __host__ __device__
float median3(float a, float b, float c) {
	return a < b ? b < c ? b
	                      : a < c ? c : a
	             : a < c ? a
	                     : b < c ? c : b;
}
inline __host__ __device__
float median4(float a, float b, float c, float d) {
	return a < c ? b < d ? a < b ? c < d ? 0.5f*(b+c) : 0.5f*(b+d)
	                             : c < d ? 0.5f*(a+c) : 0.5f*(a+d)
	                     : a < d ? c < b ? 0.5f*(d+c) : 0.5f*(b+d)
	                             : c < b ? 0.5f*(a+c) : 0.5f*(a+b)
	             : b < d ? c < b ? a < d ? 0.5f*(b+a) : 0.5f*(b+d)
	                             : a < d ? 0.5f*(a+c) : 0.5f*(c+d)
	                     : c < d ? a < b ? 0.5f*(d+a) : 0.5f*(b+d)
	                             : a < b ? 0.5f*(a+c) : 0.5f*(c+b);
}
inline __host__ __device__
float median5(float a, float b, float c, float d, float e) {
	// Note: This wicked code is by 'DRBlaise' and was found here:
	//         http://stackoverflow.com/a/2117018
	return b < a ? d < c ? b < d ? a < e ? a < d ? e < d ? e : d
                                                 : c < a ? c : a
                                         : e < d ? a < d ? a : d
                                                 : c < e ? c : e
                                 : c < e ? b < c ? a < c ? a : c
                                                 : e < b ? e : b
                                         : b < e ? a < e ? a : e
                                                 : c < b ? c : b
                         : b < c ? a < e ? a < c ? e < c ? e : c
                                                 : d < a ? d : a
                                         : e < c ? a < c ? a : c
                                                 : d < e ? d : e
                                 : d < e ? b < d ? a < d ? a : d
                                                 : e < b ? e : b
                                         : b < e ? a < e ? a : e
                                                 : d < b ? d : b
	         : d < c ? a < d ? b < e ? b < d ? e < d ? e : d
                                                 : c < b ? c : b
                                         : e < d ? b < d ? b : d
                                                 : c < e ? c : e
                                 : c < e ? a < c ? b < c ? b : c
                                                 : e < a ? e : a
                                         : a < e ? b < e ? b : e
                                                 : c < a ? c : a
                         : a < c ? b < e ? b < c ? e < c ? e : c
                                                 : d < b ? d : b
                                         : e < c ? b < c ? b : c
                                                 : d < e ? d : e
                                 : d < e ? a < d ? b < d ? b : d
                                                 : e < a ? e : a
                                         : a < e ? b < e ? b : e
	                                         : d < a ? d : a;
}

struct median_scrunch5_kernel
	: public thrust::unary_function<hd_float,hd_float> {
	const hd_float* in;
	median_scrunch5_kernel(const hd_float* in_)
		: in(in_) {}
	inline __host__ __device__
	hd_float operator()(unsigned int i) const {
		hd_float a = in[5*i+0];
		hd_float b = in[5*i+1];
		hd_float c = in[5*i+2];
		hd_float d = in[5*i+3];
		hd_float e = in[5*i+4];
		return median5(a, b, c, d, e);
	}
};

hd_error median_scrunch5(const hd_float* d_in,
                         hd_size         count,
                         hd_float*       d_out)
{
	thrust::device_ptr<const hd_float> d_in_begin(d_in);
	thrust::device_ptr<hd_float>       d_out_begin(d_out);

	if( count == 1 ) {
		*d_out_begin = d_in_begin[0];
	}
	else if( count == 2 ) {
		*d_out_begin = 0.5f*(d_in_begin[0] + d_in_begin[1]);
	}
	else if( count == 3 ) {
		*d_out_begin = median3(d_in_begin[0],
		                       d_in_begin[1],
		                       d_in_begin[2]);
	}
	else if( count == 4 ) {
		*d_out_begin = median4(d_in_begin[0],
		                       d_in_begin[1],
		                       d_in_begin[2],
		                       d_in_begin[3]);
	}
	else {
		// Note: Truncating here is necessary
		hd_size out_count = count / 5;
		using thrust::make_counting_iterator;
		thrust::transform(make_counting_iterator<unsigned int>(0),
		                  make_counting_iterator<unsigned int>(out_count),
		                  d_out_begin,
		                  median_scrunch5_kernel(d_in));
	}
	return HD_NO_ERROR;
}

struct linear_stretch_functor
	: public thrust::unary_function<hd_float,hd_float> {
	const hd_float* in;
	hd_float        step;
	linear_stretch_functor(const hd_float* in_,
	                       hd_size in_count, hd_size out_count)
		: in(in_), step(hd_float(in_count-1)/(out_count-1)) {}
	inline __host__ __device__
	hd_float operator()(unsigned int i) const {
		hd_float     x = i * step;
		unsigned int j = x;
		return in[j] + ((x-j > 1e-5f) ? (x-j)*(in[j+1]-in[j]) : 0.f);
	}
};

hd_error linear_stretch(const hd_float* d_in,
                        hd_size         in_count,
                        hd_float*       d_out,
                        hd_size         out_count)
{
	using thrust::make_counting_iterator;
	thrust::device_ptr<hd_float> d_out_begin(d_out);

	thrust::transform(make_counting_iterator<unsigned int>(0),
	                  make_counting_iterator<unsigned int>(out_count),
	                  d_out_begin,
	                  linear_stretch_functor(d_in, in_count, out_count));
	return HD_NO_ERROR;
}

__global__
void divide_c_by_f_kernel(cuComplex* c, float* f, unsigned int size, unsigned int gulp_idx)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_idx;
  if (idx>=size)
    return;
  if (idx<5)
    c[idx] = make_cuComplex(0.0,0.0);
  else
    c[idx] = cuCdivf(c[idx],make_cuComplex(f[idx],0.0));
}

void device_divide_c_by_f(cuComplex* c, float* f, unsigned int size,
			    unsigned int max_blocks, unsigned int max_threads)
{
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++){
    divide_c_by_f_kernel<<<calc[ii].blocks,max_threads>>>(c,f,size,ii*max_threads*max_blocks);
  }
  ErrorChecker::check_cuda_error();
  return;
}

__global__
void zap_birdies_kernel(cuComplex* fseries, float* birdies, float* widths,
			float bin_width, unsigned int size,
			unsigned int fseries_size)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx>=size)
    return;
  int ii;
  float freq = birdies[idx];
  float width = widths[idx];
  int low_bin = __float2int_rd((freq-width)/bin_width);
  int high_bin = __float2int_ru((freq+width)/bin_width);

  if (low_bin<0)
    low_bin = 0;
  if (low_bin>=fseries_size)
    return;
  if (high_bin>=fseries_size)
    high_bin = fseries_size-1;
  for (ii=low_bin;ii<high_bin;ii++)
    fseries[ii] = make_cuComplex(1.0,0.0);
}

void device_zap_birdies(cuComplex* fseries, float* d_birdies, float* d_widths, float bin_width,
			unsigned int birdies_size, unsigned int fseries_size,
			unsigned int max_blocks, unsigned int max_threads)
{
  BlockCalculator calc(birdies_size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++)
    zap_birdies_kernel<<<calc[ii].blocks,max_threads>>>(fseries,d_birdies,d_widths,bin_width,birdies_size,fseries_size);
  ErrorChecker::check_cuda_error("Error from device_zap_birdies");
  return;
}

//--------------coincidence matching--------------//

__global__
void coincidence_kernel(float** arrays, float* out_array,
			int narrays, size_t size,
			float thresh, int beam_thresh)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int count = 0;
  for (int ii=0;ii<narrays;ii++)
    if (arrays[ii][idx]>thresh)
      count++;
  out_array[idx] = (count<beam_thresh);
}

void device_coincidencer(float** arrays, float* out_array,
			 int narrays, size_t size,
			 float thresh, int beam_thresh,
			 unsigned int max_blocks,
			 unsigned int max_threads)
{

  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++)
    coincidence_kernel<<<calc[ii].blocks,max_threads>>>
      (arrays,out_array,narrays,size,thresh,beam_thresh);
  ErrorChecker::check_cuda_error("Error from device_coincidencer");
  return;

}

//--------Correlation tools--------//

__global__ void conjugate_kernel(cufftComplex* x, unsigned int size,
				 unsigned int gulp_idx){
  int idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_idx;
  if (idx<size)
    x[idx].y *= -1.0;
}

void device_conjugate(cufftComplex* x, unsigned int size,
		      unsigned int max_blocks,
		      unsigned int max_threads)
{
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++)
    conjugate_kernel<<<calc[ii].blocks,max_threads>>>(x,size,calc[ii].data_idx);
  ErrorChecker::check_cuda_error("Error from device_conjugate");
  return;
}

__global__ void cuCmulf_inplace_kernel(cufftComplex* x, cufftComplex* y,
						unsigned int size, unsigned int gulp_idx){
  int idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_idx;
  if (idx<size)
    y[idx] = cuCmulf(x[idx],y[idx]);
}

void device_cuCmulf_inplace(cufftComplex* x, cufftComplex* y,
			    unsigned int size,
			    unsigned int max_blocks,
			    unsigned int max_threads)
{
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++)
    cuCmulf_inplace_kernel<<<calc[ii].blocks,max_threads>>>(x,y,size,calc[ii].data_idx);
  ErrorChecker::check_cuda_error("Error from device_cuCmulf_inplace");
  return;
}

//--------type converter--------//
//This is to get around the stupid thrust copy issue

template <class X,class Y> __global__
void conversion_kernel(X* x, Y* y, unsigned int size,
                       unsigned int gulp_idx)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x + gulp_idx;
  if (idx<size)
    y[idx] = static_cast<Y>(x[idx]);
  return;
}

template __global__ void conversion_kernel<char,float>(char*,float*,unsigned int,unsigned int);
template __global__ void conversion_kernel<unsigned char,float>(unsigned char*,float*,unsigned int,unsigned int);

template <class X,class Y>
void device_conversion(X* x, Y* y, unsigned int size,
                       unsigned int max_blocks,
                       unsigned int max_threads)
{
  BlockCalculator calc(size, max_blocks, max_threads);
  for (int ii=0;ii<calc.size();ii++)
    conversion_kernel<X,Y> <<<calc[ii].blocks,max_threads>>>(x,y,size,calc[ii].data_idx);
  ErrorChecker::check_cuda_error("Error from device_conversion");
  return;
}

template void device_conversion<char,float>(char*, float*, unsigned int, unsigned int, unsigned int);
template void device_conversion<unsigned char,float>(unsigned char*, float*, unsigned int, unsigned int, unsigned int);
template void device_conversion<unsigned int,float>(unsigned int*, float*, unsigned int, unsigned int, unsigned int);
template void device_conversion<unsigned char, double>(unsigned char*, double*, unsigned int, unsigned int, unsigned int);
template void device_conversion<float, float>(float*, float*, unsigned int, unsigned int, unsigned int);





// Same median tree and interpolation function as the generic path.
// Select the final median scale per bin; no full-size intermediate copies.
__global__ void n21_medians(median_scrunch5_kernel med,float* out,unsigned count) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count) out[i]=med(i);
}
__global__ void n21_whiten_kernel(cuComplex* c,unsigned size,unsigned p5,unsigned p25,
    linear_stretch_functor m5,linear_stretch_functor m25,linear_stretch_functor m125) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=size) return;
  if(i<5) { c[i]=make_cuComplex(0.f,0.f);return; }
  float m=i<p5 ? m5(i) : (i<p25 ? m25(i) : m125(i));
  c[i]=cuCdivf(c[i],make_cuComplex(m,0.f));
}
void n21_whiten(float* power,cuComplex* c,unsigned size,unsigned p5,unsigned p25,
                float* m5,float* m25,float* m125) {
  n21_medians<<<(size/5+255)/256,256>>>(median_scrunch5_kernel(power),m5,size/5);
  n21_medians<<<(size/25+255)/256,256>>>(median_scrunch5_kernel(m5),m25,size/25);
  n21_medians<<<(size/125+255)/256,256>>>(median_scrunch5_kernel(m25),m125,size/125);
  n21_whiten_kernel<<<(size+255)/256,256>>>(c,size,p5,p25,
    linear_stretch_functor(m5,size/5,size),linear_stretch_functor(m25,size/25,size),
    linear_stretch_functor(m125,size/125,size));
  ErrorChecker::check_cuda_error("N21 red noise");
}

// Make an exact integer step function for each 256-sample tile. The
// frequency bounds keep the delay range below 0.23 samples per tile.
struct OrbitSet {double n[8],a[8],p[8],z[8];};
__global__ void steps_kernel(int2* table,OrbitSet q,double dt,double inv) {
 unsigned tile=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
 unsigned base=tile*256;
 double n=q.n[j],a=q.a[j],p=q.p[j],z=q.z[j];
 double x=a*sin(n*(base*dt)-p)*inv-z;
 double y=a*sin(n*((base+256)*dt)-p)*inv-z;
 int u=__double2int_rn(x),v=__double2int_rn(y);
 int jump=256;
 if(fabs(x-u)>=0.499998 || fabs(y-v)>=0.499998) jump=-1;
 else if(u!=v) {
   double crossing=256.0*((u+v)*0.5-x)/(y-x);
   int pos=__double2int_ru(crossing);
   double dist=fmin(pos-crossing,crossing-(pos-1));
   if(dist*fabs(y-x)<=0.000512) jump=-1;
   else jump=pos;
 }
 table[tile*gridDim.y+j]=make_int2(u,jump<0 ? -1024 : (v<u ? -jump:jump));
}
__global__ void apply_steps(const float* __restrict__ input,float* __restrict__ output,
           const int2* __restrict__ table,OrbitSet q,double dt,double inv,unsigned count) {
 const unsigned size=1u<<25;
 unsigned j=blockIdx.x%count,tile=blockIdx.x/count;
 unsigned idx=tile*256+threadIdx.x;
 int2 step=table[blockIdx.x];
 unsigned src;
 if(step.y==-1024)
    src=getCircular_orbit_index(idx,q.n[j],q.a[j],q.p[j],q.z[j],dt,inv);
 else
    src=idx+step.x+(threadIdx.x>=abs(step.y)?(step.y<0?-1:1):0);
 output[j*size+idx]=src<size?input[src]:0.f;
}
bool grouped_orbits(const float* input,float* output,unsigned size,const double* n,
 const double* a,const double* p,double dt,double inv,unsigned count) {
 if(size!=(1u<<25) || !count || count>8 || !(dt>0.00030 && dt<0.00031 && fabs(inv)<3400)) return false;
 OrbitSet q{};
 for(unsigned i=0;i<count;i++){
   if(!(fabs(n[i])<=0.0003 && fabs(a[i])<=3.01 && fabs(p[i])<6.4)) return false;
   q.n[i]=n[i];q.a[i]=a[i];q.p[i]=p[i];q.z[i]=-a[i]*sin(p[i])*inv;
 }
 static thread_local OrbitAnchors scratch;
 if(!scratch.ptr && cudaMalloc(&scratch.ptr,8*(size/256)*sizeof(int2))!=cudaSuccess)
    throw std::runtime_error("Orbit steps allocation failed");
 auto table=reinterpret_cast<int2*>(scratch.ptr);
 steps_kernel<<<dim3(size/65536,count),256>>>(table,q,dt,inv);
 apply_steps<<<size/256*count,256>>>(input,output,table,q,dt,inv,count);
 ErrorChecker::check_cuda_error("Grouped orbit resampling");
 return true;
}
