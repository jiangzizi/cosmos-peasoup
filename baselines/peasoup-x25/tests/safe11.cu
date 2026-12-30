// Single precision real FFT and circular-orbit search for the 2^25
// configuration. This translation unit intentionally uses the same FP32
// operation order as the pinned CUDA 11.8 reference, including its real-FFT
// postprocessing.
#include <algorithm>
#include <api25.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
namespace fft25 {
using F = float2;
constexpr int M = 1 << 24, N = M * 2, L = 4096;
#define CK(x)                                                                  \
  do {                                                                         \
    auto e = (x);                                                              \
    if (int(e) != 0) {                                                         \
      fprintf(stderr, "%s at %s:%d code %d\n", #x, __FILE__, __LINE__,         \
              (int)e);                                                         \
      throw std::runtime_error("FFT25 GPU operation failed");                  \
    }                                                                          \
  } while (0)
template <class T> T *alloc(size_t n) {
  T *p;
  CK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T> std::vector<T> copy(const T *p, size_t n) {
  std::vector<T> v(n);
  CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
#define DEV __device__ __forceinline__
DEV F sum(F x, F y) { return {x.x + y.x, x.y + y.y}; }
DEV F diff(F x, F y) { return {x.x - y.x, x.y - y.y}; }
DEV F mul(F a, F b) {
  return {__fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)),
          __fmaf_rn(a.x, b.y, __fmul_rn(a.y, b.x))};
}
template <int K> DEV F times16(F z) {
  constexpr float a = 0.9238795325112867f, b = .3826834323650898f,
                  c = .7071067811865475f;
  if constexpr (K == 0)
    return z;
  if constexpr (K == 4)
    return {z.y, -z.x};
  if constexpr (K == 1)
    return mul(z, F{a, -b});
  if constexpr (K == 2)
    return mul(z, F{c, -c});
  if constexpr (K == 3)
    return mul(z, F{b, -a});
  if constexpr (K == 5)
    return mul(z, F{-b, -a});
  if constexpr (K == 6)
    return mul(z, F{-c, -c});
  if constexpr (K == 7)
    return mul(z, F{-a, -b});
}
template <int K> DEV void bf(F &a, F &b) {
  F t = times16<K>(b), x = a;
  a = sum(x, t);
  b = diff(x, t);
}
DEV void fft4(F &a, F &b, F &c, F &d) {
  bf<0>(a, c);
  bf<0>(b, d);
  bf<0>(a, b);
  bf<4>(c, d);
  F t = b;
  b = c;
  c = t;
}
DEV void fft8(F &a, F &b, F &c, F &d, F &e, F &f, F &g, F &h) {
  fft4(a, c, e, g);
  fft4(b, d, f, h);
  bf<0>(a, b);
  bf<2>(c, d);
  bf<4>(e, f);
  bf<6>(g, h);
  F t = b;
  b = c;
  c = e;
  e = t;
  t = d;
  d = g;
  g = f;
  f = t;
}
DEV void fft16(F (&a)[16]) {
  fft8(a[0], a[2], a[4], a[6], a[8], a[10], a[12], a[14]);
  fft8(a[1], a[3], a[5], a[7], a[9], a[11], a[13], a[15]);
  bf<0>(a[0], a[1]);
  bf<1>(a[2], a[3]);
  bf<2>(a[4], a[5]);
  bf<3>(a[6], a[7]);
  bf<4>(a[8], a[9]);
  bf<5>(a[10], a[11]);
  bf<6>(a[12], a[13]);
  bf<7>(a[14], a[15]);
  F t[16];
#pragma unroll
  for (int i = 0; i < 16; i++)
    t[(i >> 1) + 8 * (i & 1)] = a[i];
#pragma unroll
  for (int i = 0; i < 16; i++)
    a[i] = t[i];
}
// The first, second and real-transform output stages in the CUDA 11.8
// plan serve as numerical references. Extract the phase factors on impulses
// once per worker; no observation data are used during this calibration.
struct Ref {
  F *x = alloc<F>(M + 4), *a = alloc<F>(M + 4), *b = alloc<F>(M + 4);
  cudaStream_t stream;
  cudaGraphExec_t exec;
  cudaGraphNode_t nodes[3]{};
  cudaGraph_t graph;
  cufftHandle p;
  Ref() {
    size_t bytes;
    long long n = N;
    CK(cufftCreate(&p));
    CK(cufftSetAutoAllocation(p, 0));
    CK(cufftMakePlanMany64(p, 1, &n, nullptr, 1, 1, nullptr, 1, N, CUFFT_R2C, 1,
                           &bytes));
    if (bytes > (M + 4) * sizeof(F))
      throw std::runtime_error("Unexpected FFT workspace size");
    CK(cufftSetWorkArea(p, b));
    CK(cudaStreamCreate(&stream));
    CK(cufftSetStream(p, stream));
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CK(cufftExecR2C(p, (float *)x, a));
    CK(cudaStreamEndCapture(stream, &graph));
    size_t count = 0;
    CK(cudaGraphGetNodes(graph, nullptr, &count));
    if (count != 3)
      throw std::runtime_error("Unexpected FFT graph");
    cudaGraphNode_t tmp[3];
    CK(cudaGraphGetNodes(graph, tmp, &count));
    for (auto t : tmp) {
      CUDA_KERNEL_NODE_PARAMS k{};
      CK(cuGraphKernelNodeGetParams((CUgraphNode)t, &k));
      if (!k.kernelParams || !k.kernelParams[0])
        throw std::runtime_error("Unsupported cuFFT plan");
      F *u[2];
      std::memcpy(u, k.kernelParams[0], sizeof(u));
      int id = u[0] == x ? 0 : u[0] == a ? 1 : u[0] == b ? 2 : -1;
      if (id < 0 || u[1] != (id == 1 ? b : a))
        throw std::runtime_error("Unrecognized FFT stage");
      if (nodes[id] || (id == 2 ? k.gridDimX != 32769 || k.blockDimX != 256
                                : k.gridDimX != 2048 || k.blockDimX != 2 ||
                                      k.blockDimY != 256))
        throw std::runtime_error("Unsupported FFT geometry");
      nodes[id] = t;
      printf("stage %d grid %d,%d,%d block %d,%d,%d smem %d\n", id, k.gridDimX,
             k.gridDimY, k.gridDimZ, k.blockDimX, k.blockDimY, k.blockDimZ,
             k.sharedMemBytes);
    }
    CK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  }
  void mode(unsigned mask) {
    for (int i = 0; i < 3; i++)
      CK(cudaGraphNodeSetEnabled(exec, nodes[i], (mask >> i) & 1));
  }
  void launch() { CK(cudaGraphLaunch(exec, stream)); }
  void run(int mask) {
    mode(mask);
    launch();
    CK(cudaStreamSynchronize(stream));
  }
};
__global__ void seedlocal(F *x) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  x[i] = F{float((i % L) == (i / L)), 0};
}
__global__ void getlocal(F *tw, const F *input) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4096) {
    tw[i] = input[(i / 256) * L + (i % 256)];
    tw[4352 + (i % 256) * 16 + i / 256] = tw[i];
  }
  if (i < 256) {
    tw[i + 4096] = input[(i / 16) * 16 * L + (i % 16)];
    tw[4352 + 4096 + (i % 16) * 16 + i / 16] = tw[i + 4096];
  }
}
__global__ void seedlarge(F *x) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  x[i] = F{float(i < L), 0};
}
__global__ void seedpost(F *x) {
  x[blockIdx.x * blockDim.x + threadIdx.x] = F{0, 1};
}
struct Factors {
  F *tw = alloc<F>(8704);
  F *post = alloc<F>(M / 2 + 1);
  F *large = alloc<F>(M);
  Factors(Ref &r) {
    seedlocal<<<M / 256, 256>>>(r.a);
    r.run(2);
    getlocal<<<16, 256>>>(tw, r.b);
    seedlarge<<<M / 256, 256>>>(r.x);
    r.run(1);
    CK(cudaMemcpy(large, r.a, 8 * M, cudaMemcpyDeviceToDevice));
    seedpost<<<M / 256, 256>>>(r.b);
    r.run(4);
    CK(cudaMemcpy(post, r.a, 8 * (M / 2 + 1), cudaMemcpyDeviceToDevice));
  }
};

DEV F step(F a, F s) {
  return {__fmaf_rn(-a.y, s.y, __fmaf_rn(a.x, s.x, a.x)),
          __fmaf_rn(a.x, s.y, __fmaf_rn(a.y, s.x, a.y))};
}
__global__ void init_step(const F *t, F *seeds, F *steps, int *err) {
  int j = blockIdx.x;
  float angle = float(-2 * M_PI / 65536) * j;
  float sn = sinf(angle / 2);
  float base = -2 * sn * sn;
  float h = t[j + L * 256].y;
  // A factor seed table is taken from a unit impulse. Recover the per-column
  // angular increment with the same single-precision arithmetic as the
  // reference.
  __shared__ int winner;
  if (threadIdx.x == 0)
    winner = 0x7fffffff;
  __syncthreads();
  int id = threadIdx.x;
  int off = (id % 33 - 16);
  int so = (id / 33 - 2);
  bool ok = id < 165;
  F f{__uint_as_float(__float_as_uint(base) + off),
      __uint_as_float(__float_as_uint(h) + so)};
  for (unsigned i = 0; i < 3840 && ok; ++i) {
    F a = t[i * L + j], b = t[(i + 256) * L + j], c = step(a, f);
    ok = b.x == c.x && b.y == c.y;
  }
  if (ok)
    atomicMin(&winner, (abs(so) * 64 + abs(off)) * 256 + id);
  __syncthreads();
  if (id == 0 && winner == 0x7fffffff)
    atomicAdd(err, 1);
  if ((winner & 255) == id)
    steps[j] = f;
  if (id < 256)
    seeds[j * 256 + id] = t[id * L + j];
}
__global__ void check_step(const F *t, const F *seeds, const F *steps,
                           int *err) {
  int j = blockIdx.x, i = threadIdx.x;
  auto a = seeds[j * 256 + i];
  for (int z = 0; z < 16; z++) {
    auto b = t[(i + z * 256) * L + j];
    if (a.x != b.x || a.y != b.y)
      atomicAdd(err, 1);
    a = step(a, steps[j]);
  }
}

DEV F fastangle(unsigned j) {
  if (!j)
    return F{1.f, 0.f};
  if (j == M / 2)
    return F{-cosf(float(M_PI / 2)), -1.f};
  F z;
  float a = j * (-2.f * float(M_PI) / N);
  sincosf(a, &z.y, &z.x);
  return z;
}
__global__ void init_codes(const F *post, unsigned char *codes, int *err) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > M / 2)
    return;
  F w = fastangle(i);
  int x = __float_as_int(post[i].x) - __float_as_int(w.x);
  int y = __float_as_int(post[i].y) - __float_as_int(w.y);
  if (x < -8 || x > 7 || y < -8 || y > 7) {
    printf("err %d %08x %08x\n", i, __float_as_uint(post[i].x),
           __float_as_uint(post[i].y));
    atomicAdd(err, 1);
  }
  codes[i] = (x + 8) + 16 * (y + 8);
}
struct Codes {
  unsigned char *ptr = alloc<unsigned char>(M / 2 + 1);
  Codes(const F *post) {
    auto err = alloc<int>(1);
    CK(cudaMemset(err, 0, 4));
    init_codes<<<M / 512 + 1, 256>>>(post, ptr, err);
    int n = copy(err, 1)[0];
    if (n) {
      throw std::runtime_error("Twiddle correction overflow");
    }
    cudaFree(err);
  }
};
DEV F code_tw(const F *table, unsigned k) {
  unsigned j = min(k, M - k),
           b = reinterpret_cast<const unsigned char *>(table)[j];
  F w = fastangle(j);
  w.x = __int_as_float(__float_as_int(w.x) + int(b & 15) - 8);
  w.y = __int_as_float(__float_as_int(w.y) + int(b >> 4) - 8);
  if (k > M / 2)
    w.x = -w.x;
  return w;
}
// Each block of 1024 points is represented by a starting integer delay
// and a signed index of the first change. For the guarded parameter range,
// |second derivative| <= 3.01 * 0.0003^2 * 0.00031. The deviation from a
// chord is below 1.11e-5 samples; a 2e-5 guard triggers full evaluation.
// More than one change in a tile causes a fallback for the entire DM.
constexpr int SK = 1 << 17;
struct Layout {
  F *tw, *seed, *inc, *twiddle;
  int *steps;
};
struct Orb {
  double n, a, p, z;
};
constexpr int PAD = 32768;
// Group neighboring delay trajectories. All templates are evaluated and
// results are restored to input order before any candidate distillation.
inline std::vector<unsigned> reorder25(const std::vector<Orb> &o, double dt,
                                       int group) {
  std::vector<unsigned> idx(o.size());
  std::iota(idx.begin(), idx.end(), 0);
  if (group <= 1)
    return idx;
  std::vector<std::array<float, 5>> shape(o.size());
  for (unsigned i = 0; i < o.size(); ++i)
    for (int t = 0; t < 5; t++)
      shape[i][t] =
          o[i].a * sin(o[i].n * ((t + 1) * dt * N / 5) - o[i].p) / dt - o[i].z;
  auto split = [&](auto &self, unsigned a, unsigned b) -> void {
    if (b - a <= group)
      return;
    double max_var = -1;
    int axis = 0;
    for (int t = 0; t < 5; t++) {
      double x = 0, s = 0;
      for (int i = a; i < b; ++i) {
        double f = shape[idx[i]][t];
        x += f;
        s += f * f;
      }
      double v = s - x * x / (b - a);
      if (v > max_var) {
        max_var = v;
        axis = t;
      }
    }
    unsigned m = a + std::max(1, int((b - a) / group / 2)) * group;
    std::nth_element(idx.begin() + a, idx.begin() + m, idx.begin() + b,
                     [&](unsigned u, unsigned v) {
                       return shape[u][axis] < shape[v][axis];
                     });
    self(self, a, m);
    self(self, m, b);
  };
  split(split, 0, idx.size());
  return idx;
}
// For j in [1,1024], encode increasing jumps as 65536-j and
// decreasing jumps as j-1. The high word of d +/- q gives the
// exact delay before and after the transition with one integer carry.
DEV int carry_delay(int d) {
  int jump = short(d);
  return (d & ~65535) | (jump < 0 ? -jump - 1 : 65536 - jump);
}
DEV unsigned quartet(unsigned i) {
  return (i & ~4095u) | ((i & 255) << 4) | ((i >> 8) & 15);
}
DEV int2 carry_pair(int d, int i) {
  int direction = (d & 32768) ? 1 : -1;
  int p = d + direction * (i & 1023);
  return {i + (p >> 16), i + 1 + ((p + direction) >> 16)};
}
__global__ void stage_delays(int *dest, int *rare, const Orb *orb, double dt,
                             double inv) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int group = blockIdx.y;
  auto o = orb[group];
  double n = o.n, a = o.a, p = o.p, z = o.z;
  int base = i * 1024;
  double x = a * sin(n * (base * dt) - p) * inv - z;
  double y = a * sin(n * ((base + 1024) * dt) - p) * inv - z;
  int u = __double2int_rn(x), v = __double2int_rn(y);
  int jump = 1024;
  if (fabs(x - u) >= 0.49998 || fabs(y - v) >= 0.49998)
    jump = -1;
  else if (u != v) {
    double crossing = 1024.0 * ((u + v) * 0.5 - x) / (y - x);
    int pos = __double2int_ru(crossing);
    double dist = fmin(pos - crossing, crossing - (pos - 1));
    if (dist * fabs(y - x) <= 0.02048)
      jump = -1;
    else
      jump = pos;
  }
  if (jump < 0)
    rare[1 + atomicAdd(rare, 1)] = group * (SK / 4) + i;
  int st = (int(unsigned(u) << 16) | ((v < u ? -jump : jump) & 65535));
  __shared__ int tile[32][9];
  int sx = threadIdx.x % 8, sy = threadIdx.x / 8;
  tile[sy][sx] = st;
  __syncthreads();
  int row = threadIdx.x % 32, c = threadIdx.x / 32;
  dest[quartet(group * (SK / 4) + c * L + blockIdx.x * 32 + row)] =
      carry_delay(tile[row][c]);
}
// Each ambiguous tile is evaluated with the exact original sine, all
// 1024 samples in parallel. Reject tiles with more than one transition.
__global__ void fix_delays(int *dest, int *rare, const Orb *orb, double dt,
                           double inv, int *invalid, bool grouped) {
  __shared__ int change[1025];
  for (int b = blockIdx.x; b < rare[0]; b += gridDim.x) {
    int id = rare[1 + b], g = id / (SK / 4), i = id % (SK / 4);
    Orb q = orb[g];
    int lane = threadIdx.x;
    int j = i * 1024 + lane;
    int v =
        __double2int_rn(j + (q.a * sin(q.n * (j * dt) - q.p) * inv - q.z)) - j;
    change[lane] = v;
    if (!lane)
      change[1024] = 1024;
    __syncthreads();
    if (lane && v != change[lane - 1])
      atomicMin(change + 1024, lane);
    __syncthreads();
    int pos = change[1024];
    if (v != (lane < pos ? change[0] : change[1023]) ||
        abs(change[1023] - change[0]) > 1)
      atomicExch(invalid + (grouped ? g / 8 : 0), 1);
    if (!lane)
      dest[quartet(g * (SK / 4) + (i % 8) * L + i / 8)] = carry_delay(
          int(unsigned(v) << 16) | ((change[1023] < v ? -pos : pos) & 65535));
    __syncthreads();
  }
}
inline void prepare_steps(int *dest, int *rare, const Orb *orb, double dt,
                          int n, cudaStream_t st, int *invalid, bool grouped = false) {
  CK(cudaMemsetAsync(rare, 0, 4, st));
  stage_delays<<<dim3(SK / 1024, n), 256, 0, st>>>(dest, rare, orb, dt,
                                                   1. / dt);
  fix_delays<<<128, 1024, 0, st>>>(dest, rare, orb, dt, 1. / dt, invalid, grouped);
}
__global__ void prepad(const float *data, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = i >= PAD && i < N + PAD ? data[i - PAD] : 0.f;
}
// Each extra row is 16 complex twiddles, loaded as aligned pairs.
DEV void apply_pairs(F (&a)[16], const F *tw, unsigned row) {
  const float4 *phases = reinterpret_cast<const float4 *>(tw + 4352 + row * 16);
#pragma unroll
  for (int j = 0; j < 16; j += 2) {
    float4 v = phases[j / 2];
    if (j)
      a[j] = mul(a[j], F{v.x, v.y});
    a[j + 1] = mul(a[j + 1], F{v.z, v.w});
  }
}
// First FFT pass. Apply the nearest-neighbor delay while loading the
// time series, then execute three radix-16 digits in 128-column tiles.
// The two kernels share a small L2-resident scratch buffer.
template <int W, int R, int MODE, int SUB>
__global__ void orbit_pass(const float *__restrict__ in, F *__restrict__ temp,
                           const int *__restrict__ steps, const F *tw,
                           unsigned off, const unsigned *start) {
  unsigned lane = (blockIdx.x * blockDim.x + threadIdx.x) % W,
           tile = (blockIdx.x * blockDim.x + threadIdx.x) / W, g = tile % R;
  unsigned row = tile / R, col = off + lane;
  F a[16];
  const unsigned head = ((g + (start ? *start : 0)) * 8 + col / 512) * L;
  int4 v[4];
  static_assert(MODE == 3);
  {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = reinterpret_cast<const int4 *>(steps + head + 16 * row)[j];
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    unsigned t = row + 256 * j, i = 2 * (t * L + col);
    int4 z = v[j / 4];
    int d = (j % 4 == 0 ? z.x : j % 4 == 1 ? z.y : j % 4 == 2 ? z.z : z.w);
    int2 pair = carry_pair(d, i);
    a[j] = {in[pair.x], in[pair.y]};
  }
  fft16(a);
  apply_pairs(a, tw, row);
#pragma unroll
  for (int k = 0; k < 16; k++) {
    F v = a[k];
    unsigned pos = (((g * 16 + k) * 256 + row) * W + lane);
    temp[pos] = v;
  }
}
// Rare groups use the exact reference address for every sample.
DEV unsigned long direct_index(const Orb &q, int i,double dt,double inv) {
  return __double2ull_rn(i + (q.a * sin(q.n * (i * dt) - q.p) * inv - q.z));
}
template <int W, int R, int MODE, int SUB>
__global__ void orbit_direct(const float *__restrict__ in, F *__restrict__ temp,
                           const Orb *__restrict__ bank, const F *tw, double dt, double inv,
                           unsigned off, const unsigned *start) {
  unsigned lane = (blockIdx.x * blockDim.x + threadIdx.x) % W,
           tile = (blockIdx.x * blockDim.x + threadIdx.x) / W, g = tile % R;
  unsigned row = tile / R, col = off + lane;
  F a[16];
  const Orb q = bank[g + *start];
#pragma unroll 4
  for (int j=0;j<16;++j) {
    unsigned t = row + 256*j;
    int i = 2*(t*L+col);
    unsigned long ia=direct_index(q,i,dt,inv);
    ++i;
    unsigned long ib=direct_index(q,i,dt,inv);
    a[j]=F{ia<N ? in[ia] : 0.f, ib<N ? in[ib] : 0.f};
  }
  fft16(a);
  apply_pairs(a, tw, row);
#pragma unroll
  for (int k = 0; k < 16; k++) {
    F v = a[k];
    unsigned pos = (((g * 16 + k) * 256 + row) * W + lane);
    temp[pos] = v;
  }
}
template <int W, int R, int SUB, bool SW>
__global__ void orbit_next(const F *__restrict__ temp, F *__restrict__ out,
                           const F *__restrict__ tw,
                           const F *__restrict__ seeds,
                           const F *__restrict__ inc, unsigned off) {
  // A warp owns one 32-column row. Exchange complex values together.
  static_assert(SW && SUB == 32);
  extern __shared__ F pairsm[];
  unsigned w = threadIdx.x % SUB, x = threadIdx.x / SUB;
  unsigned slot = blockIdx.x % (W / SUB), k = (blockIdx.x / (W / SUB)) % 16,
           g = blockIdx.x / (16 * (W / SUB));
  unsigned col = slot * SUB + w;
  F a[16];
#pragma unroll
  for (int j = 0; j < 16; j++)
    a[j] = temp[(((g * 16 + k) * 256 + x + 16 * j) * W + col)];
  fft16(a);
  apply_pairs(a, tw + 4096, x);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    F v = a[j];
    pairsm[(j * 16 + x) * SUB + w] = v;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 16; j++) {
    a[j] = pairsm[(x * 16 + j) * SUB + w];
  }
  fft16(a);
  unsigned id = k + 16 * x;
  F b = seeds[id * L + off + col], z = inc[off + col];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    out[g * M + (id + 256 * j) * L + off + col] = mul(a[j], b);
    b = step(b, z);
  }
}
template <int W, int R, int MODE, int SUB, int C = 256, bool SW = false>
void orbit_split(const float *x, F *out, F *scratch, Layout t,
                 cudaStream_t stream, int stages,
                 const unsigned *start = nullptr) {
  for (int c = 0; c < L; c += W) {
    if (stages & 1)
      orbit_pass<W, R, MODE, SUB><<<256 * W * R / C, C, 0, stream>>>(
          x, scratch, t.steps, t.tw, c, start);
    if (stages & 2)
      orbit_next<W, R, SUB, SW>
          <<<R * 16 * (W / SUB), 16 * SUB, SUB * 2048, stream>>>(
              scratch, out, t.tw, t.twiddle, t.inc, c);
  }
}

// Four independent 4096-point transforms per CTA. Exchange the two
// components in separate rounds. The skewed stride avoids bank conflicts.
template <int S>
DEV void part4(F (&a)[16], const F *tw, int id, int w, float *sm) {
  const int x = id & 15, y = id >> 4;
  fft16(a);
#pragma unroll
  for (int j = 1; j < 16; j++)
    a[j] = mul(a[j], tw[S == 0 ? j * 256 + id : 4096 + j * 16 + x]);
#pragma unroll
  for (int m = 0; m < 2; m++) {
    if (m != 0 || S == 1)
      __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int h = S == 0 ? id : (x * 17 + y);
      // 8 FFT indices and 4 transform ids share each warp.
      int pos = (j * (S == 0 ? 256 : 272) + h) * 4 + w;

      sm[pos] = m ? a[j].y : a[j].x;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int pos = (y * (S == 0 ? 256 : 272) + j * (S == 0 ? 16 : 17) + x) * 4 + w;

      if (m)
        a[j].y = sm[pos];
      else
        a[j].x = sm[pos];
    }
  }
}
DEV void four(F (&a)[16], int id, int w, const F *tw, float *sm) {
  part4<0>(a, tw, id, w, sm);
  part4<1>(a, tw, id, w, sm);
  fft16(a);
}
DEV F powerpair(F a, F b, F w, F &right, bool zero) {
  const float x = a.x - b.x, y = a.y + b.y, er = a.x + b.x, ei = a.y - b.y;
  float re = __fmaf_rn(y, w.x, __fmul_rn(x, w.y));
  float im = __fmaf_rn(y, w.y, __fmul_rn(-x, w.x));
  if (zero) {
    right = F{a.x - a.y, copysignf(0.f, a.y)};
    return F{a.x + a.y, 0.f};
  }
  right = F{0.5f * (er - re), 0.5f * (-ei + im)};
  return F{0.5f * (er + re), 0.5f * (ei + im)};
}
DEV float norm2(F a) { return __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y)); }
DEV float normp(F a, F b, float mean, float sigma) {
  float amp = norm2(a), e = 0.5f * norm2(diff(a, b));
  return (sqrtf(fmaxf(e, amp)) - mean) / sigma;
}
// Boundary transforms for both sides of each of the four tiles.
// The two-transform CTA for the interior is defined below.
template <int P, int W, int LOAD = 0>
__global__ __launch_bounds__(P * 256) void second(const F *__restrict__ input,
                                                  F *__restrict__ scratch,
                                                  const F *__restrict__ tw,
                                                  unsigned offset) {
  static_assert(LOAD == 4);
  constexpr int S = W;
  unsigned id = threadIdx.x / P, w = threadIdx.x % P;
  // Bulk blocks are unchanged. The 4-CTA boundary transform spans
  // several independent trials to avoid running a mostly empty wave.
  unsigned col = blockIdx.x * P + w;
  if constexpr (LOAD == 4) {
    unsigned trial = blockIdx.x / 4;
    input += trial * M;
    scratch += trial * (16 * L);
    col &= 15;
  }
  bool hi = col >= S;
  int local = hi ? col - S : col;
  int c = int(offset) + local;
  if constexpr (LOAD == 4) {
    hi = (col & 2) != 0;
    c = int(col / 4) * 512 + ((col & 1) ? 512 : -1);
  }
  int raw = hi ? -c : c;
  unsigned k = raw & (L - 1);
  extern __shared__ float sm[];
  F a[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    unsigned y = id + 256 * j;
    unsigned ix = k * L + y;
    a[j] = input[ix];
  }
  static_assert(P == 4);
  four(a, id, w, tw, sm);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int b = (int(id) + 256 * j - (raw >> 12));
    int row = (hi ? -b : b) & (L - 1);
    if constexpr (LOAD == 4)
      scratch[2 * L * 512 + col * L + row] = a[j];
    else
      scratch[(hi ? L * S : 0) + row * S + local] = a[j];
  }
}
// Directed upward, deliberately conservative. A saturated term alone
// passes every four-fold test; negative saturation only raises the bound.
// The biased interval [2^23,2^23+255] has FP32 spacing 1.
// Directed rounding therefore obtains ceil(4*x)+7 in the low byte.
// Keep the original conversion for NaN, which has no finite ceiling.
DEV unsigned char upper_byte(float v) {
  if (isnan(v))
    return __float2int_ru(v * 4.f) + 7;
  float w = fmaxf(-1.75f, fminf(62.f, v));
  return __float_as_uint(__fmaf_ru(w, 4.f, 8388615.f));
}

DEV void store_power(float *out, unsigned char *upper, unsigned k,
                     float value) {
  out[k] = value;
  if (upper)
    upper[k] = upper_byte(value);
}
template <int S, int Kind, int P>
DEV void exchange_pair(F (&a)[16], const F *tw, int id, int w, float *sm) {
  const int x = id & 15, y = id >> 4;
  fft16(a);
#pragma unroll
  for (int j = 1; j < 16; j++)
    a[j] = mul(a[j], tw[S == 0 ? j * 256 + id : 4096 + j * 16 + x]);
  constexpr int stride = (S == 0 ? 256 : 272);
  static_assert(Kind == 1 && P == 2);
  {
    if constexpr (S == 1)
      __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int h = S == 0 ? id : (x * 17 + y);
      reinterpret_cast<F *>(sm)[(j * stride + h) * P + w] = a[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++)
      a[j] = reinterpret_cast<F *>(
          sm)[(y * stride + j * (S == 0 ? 16 : 17) + x) * P + w];
  }
}
// For ROW=2 or 4: keep adjacent rows together to align every four
// complex results, even for CTAs working on only two columns at once.
template <int P, int Kind, int ROW>
__global__
__launch_bounds__(P * 256, (Kind == 1 ? 1 : 4 / P)) void fft_interior(
    const F *__restrict__ input, F *__restrict__ scratch,
    const F *__restrict__ tw, unsigned offset) {
  unsigned id = threadIdx.x / P, w = threadIdx.x % P;
  unsigned col = blockIdx.x * P + w, local = col & 511;
  bool hi = col >= 512;
  int c = int(offset) + local;
  unsigned k = (hi ? -c : c) & (L - 1);
  extern __shared__ float sm[];
  F a[16];
#pragma unroll
  for (int j = 0; j < 16; j++)
    a[j] = input[k * L + id + 256 * j];
  exchange_pair<0, Kind, P>(a, tw, id, w, sm);
  exchange_pair<1, Kind, P>(a, tw, id, w, sm);
  fft16(a);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    unsigned b = id + 256 * j;
    unsigned row = hi ? ((-b - (c != 0)) & (L - 1)) : b;
    unsigned ix = (row / ROW) * (512 * ROW) + local * ROW + row % ROW;
    scratch[(hi ? 512 * L : 0) + ix] = a[j];
  }
}

// The orbit pass already supplies both twiddle layouts. Both contain the
// same FP32 values. The packed layout handles two twiddles per load.
template <int S, int P, int MAP, int LOAD>
DEV void exchange11(F (&a)[16], const F *tw, int id, int w, F *sm) {
  const int x = id & 15, y = id >> 4;
  fft16(a);
  if constexpr (LOAD == 1 || (LOAD == 2 && S == 1)) {
    apply_pairs(a,tw + (S==0 ? 0 : 4096),S==0 ? id : x);
  } else {
#pragma unroll
    for (int j = 1; j < 16; j++)
      a[j] = mul(a[j], tw[S == 0 ? j * 256 + id : 4096 + j * 16 + x]);
  }
  // Stage 1 cannot reuse the stage 0 storage until all reads complete.
  if constexpr (S == 1)
    __syncthreads();
#pragma unroll
  for (int j=0; j<16; ++j) {
    int pos;
    if constexpr(S==0) pos=j*256+id;
    else if constexpr(MAP==0) pos=j*272+x*17+y;
    else if constexpr(MAP==1) pos=j*256+x*16+(x^y);
    else pos=j*257+id;
    sm[pos*P+w]=a[j];
  }
  __syncthreads();
#pragma unroll
  for (int j=0; j<16; ++j) {
    int pos;
    if constexpr(S==0) pos=y*256+j*16+x;
    else if constexpr(MAP==0) pos=y*272+j*17+x;
    else if constexpr(MAP==1) pos=y*256+j*16+(j^x);
    else pos=x*257+y*16+j;
    a[j]=sm[pos*P+w];
  }
}
template <int P, int MAP, int ROW, int BLOCKS, int LOAD>
__global__ __launch_bounds__(P * 256, BLOCKS)
void interior11(const F *__restrict__ input, F *__restrict__ scratch,
                const F *__restrict__ tw, unsigned offset) {
  static_assert(P==1 || P==2);
  const unsigned id=threadIdx.x/P, w=threadIdx.x%P;
  const unsigned col=blockIdx.x*P+w, local=col&511;
  const bool hi=col>=512;
  const int c=int(offset)+local;
  const unsigned k=(hi ? -c : c)&(L-1);
  extern __shared__ F sm11[];
  F a[16];
#pragma unroll
  for(int j=0; j<16; ++j) {
    auto addr=input+k*L+id+256*j;
    if constexpr (LOAD==3) a[j]=__ldcs(addr);
    else a[j]=*addr;
  }
  exchange11<0,P,MAP,LOAD>(a,tw,id,w,sm11);
  exchange11<1,P,MAP,LOAD>(a,tw,id,w,sm11);
  fft16(a);
#pragma unroll
  for(int j=0; j<16; ++j) {
    unsigned b=(MAP==2 ? (id&15)*16+(id>>4) : id)+256*j;
    unsigned row=hi ? ((-b-(c!=0))&(L-1)) : b;
    unsigned ix=(row/ROW)*(512*ROW)+local*ROW+row%ROW;
    scratch[(hi ? 512*L : 0)+ix]=a[j];
  }
}
template <int TILE, int CODE, bool PACK, int ROW = 1>
__global__ void
finish_pairs(const F *__restrict__ scratch, const F *__restrict__ table,
             float *__restrict__ out, unsigned offset, float mean, float sigma,
             unsigned char *upper, unsigned groupSlot) {
  constexpr int G = TILE + 2;
  unsigned tid = threadIdx.x;
  unsigned row = blockIdx.x / (512 / TILE);
  unsigned base = (blockIdx.x % (512 / TILE)) * TILE;
  unsigned h = tid < TILE ? tid + 1 : (tid == TILE ? 0 : TILE + 1);
  unsigned l = base + h - 1;
  unsigned k = (row * L + offset + l) & (M - 1);
  __shared__ F lp[G], hp[G];
  F lo, hi;
  if (tid < TILE + 2) {
    unsigned ix = (row / ROW) * (512 * ROW) + l * ROW + row % ROW,
             stride = 512 * L;
    if (l >= 512) {
      ix = 2 * L * 512 + groupSlot * 16 * L + (offset / 512) * 4 * L + row +
           (l == 512 ? L : 0);
      stride = 2 * L;
    }
    F a = scratch[ix], z = scratch[ix + stride];
    F tw = code_tw(table, k);
    lo = powerpair(a, z, tw, hi, k == 0);
    lp[h] = lo;
    hp[h] = hi;
  }
  __syncthreads();
  if (tid >= TILE)
    return;
  static_assert(!PACK && CODE == 0);
  F left = lp[tid], right = hp[tid + 2];
  if (!k)
    left = {0.f, 0.f};
  store_power(out, upper, k, normp(lo, left, mean, sigma));
  if (offset + l || !k)
    store_power(out, upper, M - k, normp(hi, right, mean, sigma));
  if (offset + l == 2047)
    store_power(out, upper, k + 1, normp(lp[tid + 2], lo, mean, sigma));
}
template <int TILE, int CODE, bool PACK, int ROW = 1>
__global__ void
four_rows11(const F *__restrict__ scratch, const F *__restrict__ table,
             float *__restrict__ out, unsigned offset, float mean, float sigma,
             unsigned char *upper, unsigned groupSlot) {
  constexpr int G = TILE + 8;
  unsigned tid = threadIdx.x / 4, rot = threadIdx.x & 3;
  unsigned row = 4 * (blockIdx.x / (512 / TILE)) + rot;
  unsigned base = (blockIdx.x % (512 / TILE)) * TILE;
  unsigned h = tid < TILE ? tid + 1 : (tid == TILE ? 0 : TILE + 1);
  unsigned l = base + h - 1;
  unsigned k = (row * L + offset + l) & (M - 1);
  __shared__ F lp[4 * G], hp[4 * G];
  F lo, hi;
  if (tid < TILE + 2) {
    unsigned ix = (row / ROW) * (512 * ROW) + l * ROW + row % ROW,
             stride = 512 * L;
    if (l >= 512) {
      ix = 2 * L * 512 + groupSlot * 16 * L + (offset / 512) * 4 * L + row +
           (l == 512 ? L : 0);
      stride = 2 * L;
    }
    F a = scratch[ix], z = scratch[ix + stride];
    F tw = code_tw(table, k);
    lo = powerpair(a, z, tw, hi, k == 0);
    lp[rot * G + h] = lo;
    hp[rot * G + h] = hi;
  }
  __syncthreads();
  if (threadIdx.x >= 4 * TILE)
    return;
  tid = threadIdx.x % TILE;
  rot = threadIdx.x / TILE;
  row = 4 * (blockIdx.x / (512 / TILE)) + rot;
  l = base + tid;
  k = row * L + offset + l;
  lo = lp[rot * G + tid + 1];
  hi = hp[rot * G + tid + 1];
  static_assert(!PACK && CODE == 0);
  F left = lp[rot * G + tid], right = hp[rot * G + tid + 2];
  if (!k)
    left = {0.f, 0.f};
  store_power(out, upper, k, normp(lo, left, mean, sigma));
  if (offset + l || !k)
    store_power(out, upper, M - k, normp(hi, right, mean, sigma));
  if (offset + l == 2047)
    store_power(out, upper, k + 1, normp(lp[rot * G + tid + 2], lo, mean, sigma));
}
struct Stream {
  cudaStream_t st;
  Stream() { CK(cudaStreamCreate(&st)); }
  void persist(void *ptr, size_t size, int kind) {
    if (!kind)
      return;
    cudaStreamAttrValue v{};
    v.accessPolicyWindow.base_ptr = ptr;
    v.accessPolicyWindow.hitRatio = 1;
    v.accessPolicyWindow.num_bytes = std::min<size_t>(size, 48u << 20);
    v.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    v.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                          v.accessPolicyWindow.num_bytes));
    CK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &v));
  }
  ~Stream() { cudaStreamDestroy(st); }
};

// At threshold >=8, q=ceil(4*x)+7 with saturation gives a conservative
// bound. Thresholds below include ties. An upper-saturated value (255)
// passes even the largest cutoff (240). Re-evaluate all survivors in FP32
// with the reference multiply-and-round bin selection and addition order.
struct Found25 {
  Peak25 *peaks;
  // A 20,000-template batch has up to 5 * (M + 1) * 20000 tests.
  // Saturating the record buffer must never wrap the accepted-count check.
  unsigned long long *count;
  unsigned limit;
  Ranges25 r;
  __device__ __forceinline__ void add(unsigned t, unsigned fold, int bin,
                                      float v) const {
    if (v > r.threshold && bin >= r.begin[fold] && bin < r.end[fold]) {
      auto id = atomicAdd(count, 1ULL);
      if (id < limit)
        peaks[id] = {t, fold, bin, v};
    }
  }
};
template <int K>
__device__ __forceinline__ float get25(const float *data, float x) {
  return data[__float2int_rn(x * (K * 0.0625f))];
}
template <class T, int K> DEV int gather_upper(const T *data, float x) {
  return int(data[__float2int_rn(x * (K * 0.0625f))]);
}
template <class T> DEV bool may_hit(const T *q, float x) {
  int a = q[int(x)], b = a + gather_upper<T, 8>(q, x);
  int c = b + gather_upper<T, 12>(q, x) + gather_upper<T, 4>(q, x);
  int d = c + gather_upper<T, 2>(q, x) + gather_upper<T, 6>(q, x) +
          gather_upper<T, 10>(q, x) + gather_upper<T, 14>(q, x);
  int e = d + gather_upper<T, 1>(q, x) + gather_upper<T, 3>(q, x) +
          gather_upper<T, 5>(q, x) + gather_upper<T, 7>(q, x) +
          gather_upper<T, 9>(q, x) + gather_upper<T, 11>(q, x) +
          gather_upper<T, 13>(q, x) + gather_upper<T, 15>(q, x);
  return a >= 39 || b >= 60 || c >= 92 || d >= 147 || e >= 240;
}
__device__ __noinline__ void refine25(int idx, const float *__restrict__ data,
                                      Found25 f, unsigned trial) {
  float v = data[idx];
  float x = idx;
  f.add(trial, 0, idx, v);
  v += get25<8>(data, x);
  f.add(trial, 1, idx, v * 0.7071067811865475f);
  v += get25<12>(data, x);
  v += get25<4>(data, x);
  f.add(trial, 2, idx, v * 0.5f);
  v += get25<2>(data, x);
  v += get25<6>(data, x);
  v += get25<10>(data, x);
  v += get25<14>(data, x);
  f.add(trial, 3, idx, v * 0.35355339059327373f);
  v += get25<1>(data, x);
  v += get25<3>(data, x);
  v += get25<5>(data, x);
  v += get25<7>(data, x);
  v += get25<9>(data, x);
  v += get25<11>(data, x);
  v += get25<13>(data, x);
  v += get25<15>(data, x);
  f.add(trial, 4, idx, v * 0.25f);
}

__global__ void peaks25(const float *__restrict__ data, Found25 f,
                        unsigned trial, const unsigned *offset = nullptr,
                        const unsigned char *upper = nullptr) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx > M)
    return;
  if (upper && !may_hit(upper, float(idx)))
    return;
  refine25(idx, data, f, trial + (offset ? *offset : 0));
}

// For K<=8, x*K/16 lies in [0,2^23]. Adding 2^23 rounds it to
// an integer with ties to even. Preserve the prior FP32 multiply
// unless it is an exact scale by a power of two.
template <int K>
DEV int read_bound(const unsigned char *q, unsigned idx, float x) {
  if constexpr (K == 16)
    return q[idx];
  constexpr float scale = K * 0.0625f;
  if constexpr (K <= 8) {
    float v;
    if constexpr ((K & (K - 1)) == 0)
      v = __fmaf_rn(x, scale, 8388608.0f);
    else
      v = __fadd_rn(__fmul_rn(x, scale), 8388608.0f);
    return q[__float_as_uint(v) - 0x4b000000u];
  }
  return q[__float2uint_rn(x * scale)];
}
DEV bool can_pass(const unsigned char *q, unsigned idx) {
  float x = idx;
#define READ_BOUND(K) read_bound<K>(q, idx, x)
  int a = READ_BOUND(16), b = a + READ_BOUND(8);
  int c = b + READ_BOUND(12) + READ_BOUND(4);
  int d = c + READ_BOUND(2) + READ_BOUND(6) + READ_BOUND(10) + READ_BOUND(14);
  int e = d + READ_BOUND(1) + READ_BOUND(3) + READ_BOUND(5) + READ_BOUND(7) +
          READ_BOUND(9) + READ_BOUND(11) + READ_BOUND(13) + READ_BOUND(15);
#undef READ_BOUND
  return a >= 39 || b >= 60 || c >= 92 || d >= 147 || e >= 240;
}

template <unsigned CTA>
__global__ void scan_screened(const float *__restrict__ data, Found25 f,
                              unsigned trial, const unsigned *offset,
                              const unsigned char *__restrict__ q) {
  unsigned idx = blockIdx.x * CTA + threadIdx.x;
  if (idx > M)
    return;
  bool take = can_pass(q, idx);
  if (take)
    refine25(idx, data, f, trial + *offset);
}

using namespace std;
constexpr unsigned QMAX = 5000000;
constexpr int BW = 128, Depth = 8;
static_assert(sizeof(Peak25) == 16, "Peak record mismatch");
struct Run25 {
  Layout t{};
  Stream stream;
  F *space = alloc<F>(L * 1536), *middle = alloc<F>(size_t(M) * Depth);
  int *rare = alloc<int>(SK * Depth + 1);
  int *invalid = alloc<int>(2500);
  std::vector<int> exact;
  unsigned char *upper = alloc<unsigned char>(M + 1);
  float *x = alloc<float>(N + 2 * PAD), *power = alloc<float>(M + 1);
  Found25 hits{alloc<Peak25>(QMAX), alloc<unsigned long long>(1), QMAX, {}};
  Orb *bank = alloc<Orb>(20000);
  vector<Orb> previous;
  double last_dt = 0;
  int *records = alloc<int>(20000ULL * L * 8);
  unsigned *position = alloc<unsigned>(1);
  unsigned char *codes = nullptr;
  bool allowed = true;
  Run25() {
    Ref ref;
    Factors f(ref);
    Codes c(f.post);
    codes = c.ptr;
    t.tw = f.tw;
    t.inc = alloc<F>(L);
    t.seed = alloc<F>(L * 256);
    t.twiddle = f.large;
    t.steps = records;
    auto err = alloc<int>(2);
    CK(cudaMemset(err, 0, 8));
    init_step<<<L, 256>>>(f.large, t.seed, t.inc, err);
    check_step<<<L, 256>>>(f.large, t.seed, t.inc, err + 1);
    auto v = copy(err, 2);
    if (v[0] || v[1])
      allowed = false;
    cudaFree(err);
    CK(cudaDeviceSynchronize());
    CK(cudaGraphExecDestroy(ref.exec));
    CK(cudaGraphDestroy(ref.graph));
    CK(cufftDestroy(ref.p));
    CK(cudaStreamDestroy(ref.stream));
    for (auto p : {ref.x, ref.a, ref.b, f.post, t.seed})
      CK(cudaFree(p));
    t.seed = nullptr;
    CK(cudaFuncSetAttribute(orbit_next<128, 8, 32, true>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            65536));
    stream.persist(space, L * 1536 * 8, 1);
    CK(cudaFuncSetAttribute(fft_interior<2, 1, 2>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            69632));
    CK(cudaFuncSetAttribute(
        second<4, 512, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632));
  }
  ~Run25() {
    for (auto p : {t.tw, t.inc, t.twiddle, space, middle})
      cudaFree(p);
    cudaFree(rare);
    cudaFree(invalid);
    cudaFree(upper);
    cudaFree(x);
    cudaFree(power);
    cudaFree(t.steps);
    cudaFree(hits.peaks);
    cudaFree(hits.count);
    cudaFree(bank);
    cudaFree(position);
    cudaFree(codes);
    cudaCtxResetPersistingL2Cache();
  }
};
#ifdef FFT25_AUDIT
static thread_local Run25 *audit_instance = nullptr;
static thread_local float *verified_planes = nullptr;
void compare_planes(cudaStream_t, const float *, const Orb *, double, float,
                    float);
#endif
__global__ void advance25(unsigned *base) { *base += Depth; }
bool run(const float *series, double dt, float mean, float sigma,
         const vector<Trial25> &orbits, Ranges25 range, vector<Peak25> &peaks,
         bool *too_many=nullptr) {
  int dev;
  cudaDeviceProp prop;
  int ver = 0;
  CK(cudaGetDevice(&dev));
  CK(cudaGetDeviceProperties(&prop, dev));
  CK(cufftGetVersion(&ver));
  if (orbits.size() > 20000 || prop.major != 8 || prop.minor != 9 ||
      ver != 10900 || orbits.size() % Depth || !(dt > 0.00030 && dt < 0.00031))
    return false;
  vector<Orb> packed;
  packed.reserve(orbits.size());
  for (auto z : orbits) {
    if (!(fabs(z.n) <= 0.0003 && fabs(z.a) <= 3.01 && fabs(z.p) < 6.4))
      return false;
    packed.push_back({z.n, z.a, z.p, -z.a * sin(z.p) * (1. / dt)});
  }
  auto order = reorder25(packed, dt, Depth);
  static thread_local unique_ptr<Run25> state;
  if (!state) {
    size_t free_bytes = 0, total_bytes = 0;
    CK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (free_bytes < (size_t(5) << 30))
      return false;
    state = make_unique<Run25>();
  }
  auto &b = *state;
#ifdef FFT25_AUDIT
  audit_instance = &b;
  if (!verified_planes)
    verified_planes = alloc<float>(size_t(Depth) * (M + 1));
#endif
  if (!b.allowed)
    return false;
  auto st = b.stream.st;
  vector<Orb> input(order.size());
  for (size_t i = 0; i < order.size(); i++)
    input[i] = packed[order[i]];
  if (b.last_dt != dt || b.previous.size() != input.size() ||
      memcmp(input.data(), b.previous.data(), input.size() * sizeof(Orb))) {
    // A rejected bank can partially overwrite the old record buffer.
    // Commit the bank identity only after validating its replacement.
    b.last_dt = 0;
    CK(cudaMemsetAsync(b.invalid, 0, 2500 * sizeof(int), st));
    CK(cudaMemcpyAsync(b.bank, input.data(), input.size() * sizeof(Orb),
                       cudaMemcpyHostToDevice, st));
    constexpr int batch = 32;
    for (int j = 0; j < input.size(); j += batch) {
      int cnt = std::min(batch, int(input.size()) - j);
      prepare_steps(b.records + size_t(j) * L * 8, b.rare, b.bank + j, dt, cnt,
                    st, b.invalid+j/8, true);
    }
    CK(cudaStreamSynchronize(st));
    b.exact = copy(b.invalid, input.size()/8);
    fprintf(stderr,"exact_groups=%zu/%zu\n", size_t(count(b.exact.begin(), b.exact.end(), 1)), b.exact.size());
    b.previous = input;
    b.last_dt = dt;
  }
  b.hits.r = range;
  bool use_screen = range.threshold >= 8.0f && !getenv("PS25_NOSCREEN");
  CK(cudaMemsetAsync(b.invalid, 0, 4, st));
  CK(cudaMemsetAsync(b.position, 0, 4, st));
  CK(cudaMemsetAsync(b.hits.count, 0, sizeof(*b.hits.count), st));
  prepad<<<(N + 2 * PAD) / 256, 256, 0, st>>>(series, b.x);
  CK(cudaStreamSynchronize(st));
  cudaGraph_t graphs[2];
  cudaGraphExec_t handles[2];
  int ngraphs = std::find(b.exact.begin(),b.exact.end(),1)==b.exact.end() ? 1 : 2;
  for (int direct=0; direct<ngraphs; ++direct) {
  auto &graph=graphs[direct];
  auto &exec=handles[direct];
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  if (direct) {
    for (int c=0;c<L;c+=128) {
      orbit_direct<128,8,0,32><<<1024,256,0,st>>>(b.x+PAD,b.space,b.bank,b.t.tw,dt,1./dt,c,b.position);
      orbit_next<128,8,32,true><<<512,512,65536,st>>>(b.space,b.middle,b.t.tw,b.t.twiddle,b.t.inc,c);
    }
  } else {

  orbit_split<BW, Depth, 3, 32, 256, true>(b.x + PAD, b.middle, b.space, b.t,
                                           st, 3, b.position);

  }
  for (int i = 0; i < Depth; i++) {
    auto power = b.power;
    auto upper = use_screen ? b.upper : nullptr;
    constexpr unsigned group = 2;
    // One 32 MiB bulk transform, followed by 512 KiB per halo.
    static_assert(Depth % group == 0 && 2 * 512 + group * 16 <= 1536);
    const unsigned halo_slot = i % group;
    if (!halo_slot)
      second<4, 512, 4><<<4 * group, 1024, 69632, st>>>(b.middle + i * M,
                                                        b.space, b.t.tw, 0);
    for (unsigned off = 0; off < 2048; off += 512) {
      interior11<1, 0, 4, 2, 0>
          <<<1024, 256, 34816, st>>>(b.middle + i * M, b.space, b.t.tw, off);
      four_rows11<64, 0, false, 4><<<8192, 288, 0, st>>>(
          b.space, (F *)b.codes, power, off, mean, sigma, upper, halo_slot);
    }
    auto tail = st;
    if (upper)
      scan_screened<256>
          <<<M / 256 + 1, 256, 0, tail>>>(power, b.hits, i, b.position, upper);
    else
      peaks25<<<M / 256 + 1, 256, 0, tail>>>(power, b.hits, i, b.position,
                                             upper);
#ifdef FFT25_AUDIT
    // Snapshot every power before the following template overwrites it.
    CK(cudaMemcpyAsync(verified_planes + size_t(i) * (M + 1), power,
                       sizeof(float) * (M + 1), cudaMemcpyDeviceToDevice,
                       tail));
#endif
  }
  advance25<<<1, 1, 0, st>>>(b.position);
  CK(cudaStreamEndCapture(st, &graph));
  CK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  }
  for (size_t i = 0; i < orbits.size(); i += Depth) {

    CK(cudaGraphLaunch(handles[b.exact.at(i/Depth)], st));
#ifdef FFT25_AUDIT
    compare_planes(st, series, input.data() + i, dt, mean, sigma);
#endif
  }
  CK(cudaStreamSynchronize(st));
  for (int i=0;i<ngraphs;++i) {
    CK(cudaGraphExecDestroy(handles[i]));
    CK(cudaGraphDestroy(graphs[i]));
  }
  if (copy(b.position, 1)[0] != orbits.size())
    throw runtime_error("Incomplete FFT graph");
  const auto total_hits = copy(b.hits.count,1)[0];
  if (total_hits > QMAX) {
    if (too_many) *too_many=true;
    return false;
  }
  const unsigned count=static_cast<unsigned>(total_hits);
  auto hit = copy(b.hits.peaks, count);
  vector<unsigned> offsets(orbits.size() + 1, 0);
  for (auto &e : hit) {
    e.trial = order.at(e.trial);
    ++offsets[e.trial + 1];
  }
  partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  auto cursor = offsets;
  peaks.resize(count);
  for (auto &e : hit)
    peaks[cursor[e.trial]++] = e;
  for (size_t i = 0; i < order.size(); i++)
    sort(peaks.begin() + offsets[i], peaks.begin() + offsets[i + 1],
         [](auto u, auto v) {
           return tie(u.trial, u.fold, u.bin) < tie(v.trial, v.fold, v.bin);
         });
  fprintf(stderr, "FFT25 trials %zu peaks %u\n", orbits.size(), count);
  return true;
}

} // namespace fft25

bool bank_search25(const float *series, double dt, float mean, float sigma,
              const std::vector<Trial25> &orbits, Ranges25 range,
              std::vector<Peak25> &peaks) {
  bool too_many=false;
  if(fft25::run(series, dt, mean, sigma, orbits, range, peaks, &too_many))
    return true;
#ifdef FFT25_AUDIT
  // A validator must never certify a partial batch. It can be run on
  // narrower chunks if a single validation buffer cannot hold the peaks.
  if (too_many) throw std::runtime_error("Validation peak capacity exceeded");
#endif
  if (!too_many || orbits.size()<2*fft25::Depth) return false;
  // Neither output truncation nor a hidden trial resampling is allowed.
  // Retry the two disjoint halves and restore the original trial IDs.
  const size_t mid=orbits.size()/(2*fft25::Depth)*fft25::Depth;
  fprintf(stderr,"Splitting dense bank of %zu templates at %zu\n",orbits.size(),mid);
  std::vector<Trial25> first(orbits.begin(),orbits.begin()+mid);
  std::vector<Trial25> second(orbits.begin()+mid,orbits.end());
  std::vector<Peak25> tail;
  if(!bank_search25(series,dt,mean,sigma,first,range,peaks) ||
     !bank_search25(series,dt,mean,sigma,second,range,tail)) {
    peaks.clear();
    return false;
  }
  for(auto &r:tail) r.trial+=static_cast<unsigned>(mid);
  peaks.insert(peaks.end(),tail.begin(),tail.end());
  return true;
}

// Apply a fixed working-set size to both the unchanged and tuned kernels.
// Template order, all trials, global trial IDs and the original distiller
// are preserved. No assumptions about similarity between successive banks.
#include <limits>
bool search25(const float *series, double dt, float mean, float sigma,
              const std::vector<Trial25> &orbits, Ranges25 range,
              std::vector<Peak25> &peaks) {
  constexpr size_t cap=20000;
  if (orbits.size()<=cap)
    return bank_search25(series,dt,mean,sigma,orbits,range,peaks);
  if (orbits.size()>std::numeric_limits<unsigned>::max() || orbits.size()%8)
    return false;
  peaks.clear();
  std::vector<Trial25> bank;
  std::vector<Peak25> rows;
  size_t processed=0;
  for(size_t start=0;start<orbits.size();start+=cap) {
    const size_t stop=std::min(start+cap,orbits.size());
    bank.assign(orbits.begin()+start,orbits.begin()+stop);
    rows.clear();
    if(!bank_search25(series,dt,mean,sigma,bank,range,rows)) {
      peaks.clear(); return false;
    }
    for(auto& r:rows) {
      if(r.trial>=bank.size()) throw std::runtime_error("Bad trial offset");
      r.trial+=(unsigned)start;
    }
    peaks.insert(peaks.end(),rows.begin(),rows.end());
    processed+=bank.size();
  }
  fprintf(stderr,"BANKS trials=%zu peaks=%zu\n", processed,peaks.size());
  return processed==orbits.size();
}

