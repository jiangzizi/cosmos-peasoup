// Exhaustive checks of the screened path, built from the release source.
// Run without arguments. No observation file or template bank is required.
#include "../src/fft25.cu"

namespace {
using namespace fft25;
using Count = unsigned long long;
constexpr unsigned bins = M + 1u;
static_assert(sizeof(unsigned) == 4 && sizeof(float) == 4 && M == (1 << 24));

// The original upper bound conversion, including the pinned CUDA intrinsic's
// behaviour on NaNs. Each thread covers 256 words sharing the low 24 bits.
__global__ void check_bytes(Count *bad) {
  const unsigned lo = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned failed = 0;
#pragma unroll 8
  for (unsigned hi = 0; hi < 256; ++hi) {
    const float v = __uint_as_float(lo | (hi << 24));
    const unsigned char ref = v <= -1.75f ? 0 :
        (v >= 62.f ? 255 : __float2int_ru(v * 4.f) + 7);
    failed += upper_byte(v) != ref;
  }
  if (failed)
    atomicAdd(bad, Count(failed));
}

// read_bound returns one byte, not an address. Give it four byte planes
// representing each unique bin number, including the high byte of bin 2^24.
// This exercises the actual production gather without duplicating its logic.
__global__ void mark_bins(unsigned char *q) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= bins) return;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    q[j * bins + i] = static_cast<unsigned char>(i >> (8 * j));
}

template<int K>
__device__ __forceinline__ unsigned check_one(const unsigned char *q,
                                              unsigned i, float x) {
  unsigned got = 0;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    got |= unsigned(read_bound<K>(q + j * bins, i, x)) << (8 * j);
  // The old get25/gather_upper address, rounding the FP32 product first.
  const int expected = __float2int_rn(__fmul_rn(x, K * 0.0625f));
  return got != unsigned(expected);
}

__global__ void check_gathers(const unsigned char *q, Count *bad) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= bins) return;
  const float x = float(i);
  unsigned failed = 0;
#define CHECK_BIN(k) failed += check_one<k>(q, i, x)
  CHECK_BIN(1);  CHECK_BIN(2);  CHECK_BIN(3);  CHECK_BIN(4);
  CHECK_BIN(5);  CHECK_BIN(6);  CHECK_BIN(7);  CHECK_BIN(8);
  CHECK_BIN(9);  CHECK_BIN(10); CHECK_BIN(11); CHECK_BIN(12);
  CHECK_BIN(13); CHECK_BIN(14); CHECK_BIN(15); CHECK_BIN(16);
#undef CHECK_BIN
  if (failed)
    atomicAdd(bad, Count(failed));
}
} // namespace

int main() {
  Count *bad = fft25::alloc<Count>(2);
  unsigned char *q = fft25::alloc<unsigned char>(4u * bins);
  CK(cudaMemset(bad, 0, 2 * sizeof(Count)));
  check_bytes<<<fft25::M / 256, 256>>>(bad);
  CK(cudaGetLastError());
  mark_bins<<<(bins + 255) / 256, 256>>>(q);
  CK(cudaGetLastError());
  check_gathers<<<(bins + 255) / 256, 256>>>(q, bad + 1);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  const auto v = fft25::copy(bad, 2);
  CK(cudaFree(q));
  CK(cudaFree(bad));
  std::printf("upper_cases=%llu upper_mismatches=%llu "
              "gather_indices=%llu gather_mismatches=%llu\n",
              1ULL << 32, v[0], 16ULL * bins, v[1]);
  return (v[0] || v[1]) ? 1 : 0;
}
