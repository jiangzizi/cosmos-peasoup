// Single precision real FFT and circular-orbit search for the 2^25
// configuration. This translation unit intentionally uses the same FP32
// operation order as the pinned CUDA 11.8 reference, including its real-FFT
// postprocessing.
#include <algorithm>
#include <api25.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <cfenv>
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
template <int Fast>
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
    if (dist * fabs(y - x) > 0.02048) {
      jump = pos;
    } else if constexpr (Fast == 0) {
      jump = -1;
    } else {
      // This branch is only reached if u != v AND both endpoints are
      // separated from the nearest half-integer by more than 2e-5.
      const double span = fabs(y - x);
      // With span > 0.041, every sample except the one nearest the
      // linearized crossing is separated by > 2e-5 from the half-integer,
      // before accounting for a chord deviation of at most 1.11e-5.
      if ((Fast == 1 || Fast == 3 || Fast == 4) && span > 0.041) {
        int k = __double2int_rn(crossing);
        if (k>0 && k<1024) {
          int j = base+k;
          int z0 = __double2int_rn(j + (a*sin(n*(j*dt)-p)*inv - z)) - j;
          jump = z0==u ? k+1 : z0==v ? k : -1;
        } else jump=-1;
      } else if (Fast>=2 && span>0.0002) {
        // |f''| <= 8.4e-11 and mean slope magnitude > 1.95e-7,
        // so each increment has a consistent sign and magnitude >
        // 1.52e-7. This also keeps the rounded sequence monotone when
        // adding the absolute sample number in FP64 (ULP <= 7.46e-9).
        int lo=0, hi=1024;
        if constexpr (Fast == 4) {
          int radius = __double2int_ru(0.02048 / span) + 1;
          lo = max(lo, pos-radius);
          hi = min(hi, pos+radius);
        }
#pragma unroll 1
        while (hi-lo>1) {
          int mid=(lo+hi)/2, j=base+mid;
          int z0 = __double2int_rn(j + (a*sin(n*(j*dt)-p)*inv - z)) - j;
          if (z0==u) lo=mid;
          else hi=mid;
        }
        jump=hi;
      } else jump=-1;
      // The reference repair observes samples 0..1023 only. A change at
      // 1024 is encoded as an unchanged tile, always with positive sign.
      if (jump==1024) v=u;
    }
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
template <int Fast = 4>
inline void prepare_steps(int *dest, int *rare, const Orb *orb, double dt,
                          int n, cudaStream_t st, int *invalid, bool grouped = false) {
  CK(cudaMemsetAsync(rare, 0, 4, st));
  stage_delays<Fast><<<dim3(SK / 1024, n), 256, 0, st>>>(dest, rare, orb, dt,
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
// Every original low half is stored unchanged. At magnitudes below
// 32768 the upper 16 bits are also the original ones. At larger
// magnitudes a 256-wide bin fits wholly within one high-word interval.
namespace planes160 {
constexpr unsigned limit_bits=0x4a660000u; // 3768320, exclusive
constexpr unsigned split=0x47000000u;
#ifdef __CUDACC__
#define PI_INLINE __device__ __forceinline__
PI_INLINE unsigned bits(float x){return __float_as_uint(x);}
PI_INLINE float fp(unsigned u){return __uint_as_float(u);}
#else
#define PI_INLINE inline
PI_INLINE unsigned bits(float x){unsigned u;std::memcpy(&u,&x,4);return u;}
PI_INLINE float fp(unsigned u){float f;std::memcpy(&f,&u,4);return f;}
#endif
PI_INLINE unsigned high(unsigned u,unsigned &bad){
  unsigned a=u&0x7fffffff;
  bad|=unsigned(a>=limit_bits);
#ifdef __CUDACC__
  unsigned large=bits(__fadd_rd(fp(a),2152103936.f));
#else
  double v=double(fp(a))+2152103936.;
  unsigned large=bits(float(v))-unsigned(double(float(v))>v);
#endif
  return a<split?u>>16:large|((u>>16)&0x8000);
}
PI_INLINE unsigned center_bits(unsigned code){
  unsigned m=code&32767;
  auto value=fp(0x4e800001u|(m<<1))-1078362112.f;
  unsigned large=bits(value)|((code<<16)&0x80000000u);
  return m<18176u?(code<<16)|0x8000:large;
}
PI_INLINE float center(unsigned h){return fp(center_bits(h));}
PI_INLINE float decode(unsigned hi,unsigned lo){
#ifdef __CUDACC__
  return fp(__byte_perm(lo,center_bits(hi),0x7610));
#else
  return fp((center_bits(hi)&0xffff0000u)|(lo&65535u));
#endif
}
PI_INLINE void encode2(float x,float y,unsigned &bad,unsigned &top,unsigned &lo){
  unsigned a=bits(x),b=bits(y),u=high(a,bad),v=high(b,bad);
#ifdef __CUDACC__
  top=__byte_perm(u,v,0x5410);
  lo=__byte_perm(a,b,0x5410);
#else
  top=(u&65535u)|(v<<16);
  lo=(a&65535u)|(b<<16);
#endif
}
#undef PI_INLINE
}
// Reversible FP32 storage. Upper bits alone name an interval. No such
// center is ever allowed into an emitted harmonic score.
__global__ void verify_unitary(const F *small,const F *post,int *bad) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>M/2)return;
  F t=post[i];
  if(!(double(t.x)*t.x+double(t.y)*t.y<=1.000019))atomicExch(bad,1);
  if(i<8704){
    t=small[i];
    if(!(double(t.x)*t.x+double(t.y)*t.y<=1.000019))atomicExch(bad,1);
  }
}
template<int K> struct Plane16 {
  static constexpr int stride=(K-1)%4==0?M:((K-1)%4==1?4096:(K-1)%4==2?256:64);
  static DEV unsigned loc(unsigned i){return (i&~(stride-1u))+i;}
  static DEV void put(F *dst,unsigned i,F v,unsigned &bad){
    if constexpr(K==0){__stcs(dst+i,v);return;}
    unsigned hi,lo;
    planes160::encode2(v.x,v.y,bad,hi,lo);
    auto u=(unsigned *)dst+loc(i);
    if constexpr(K<=4){
      __stcs(u,hi);__stcs(u+stride,lo);
    }else if constexpr(K<=8){
      u[0]=hi;__stcs(u+stride,lo);
    }else{
      u[0]=hi;u[stride]=lo;
    }
  }
  template<bool Full>
  static DEV F get(const F *src,unsigned i) {
    if constexpr(K==0)return __ldcs(src+i);
    auto p=(const unsigned*)src+loc(i);
    unsigned hi=__ldcs(p);
    if constexpr(!Full)return {planes160::center(hi),planes160::center(hi>>16)};
    unsigned lo=__ldcs(p+stride);
    return {planes160::decode(hi,lo),planes160::decode(hi>>16,lo>>16)};
  }
};
template<int K>
__global__ void compare_planes16(const F *input,const F *truth,unsigned long long *bad){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  auto a=Plane16<K>::template get<true>(input,i);
  auto c=Plane16<K>::template get<false>(input,i);
  F z=truth[i];
  if(__float_as_uint(z.x)!=__float_as_uint(a.x) || __float_as_uint(z.y)!=__float_as_uint(a.y) ||
    !(fabs(double(a.x)-c.x)<=128.0&&fabs(double(a.y)-c.y)<=128.0) ||
    !(fabsf(c.x)<=4194304.f && fabsf(c.y)<=4194304.f))atomicAdd(bad+2,1ULL);
}
template <int W, int R, int SUB, bool SW,int Coded=0>
__global__ void orbit_next(const F *__restrict__ temp, F *__restrict__ out,
                           const F *__restrict__ tw,
                           const F *__restrict__ seeds,
                           const F *__restrict__ inc, unsigned off,int *failure=nullptr) {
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
  unsigned fault=0;
  F b = seeds[id * L + off + col], z = inc[off + col];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    if constexpr(Coded)Plane16<Coded>::put(out,g*M+(id+256*j)*L+off+col,mul(a[j],b),fault);
    else out[g * M + (id + 256 * j) * L + off + col] = mul(a[j], b);
    b = step(b, z);
  }
  if constexpr(Coded)if(fault)atomicExch(failure,1);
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
    else if constexpr (MAP==259) pos=x*259+j*16+y;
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
    else if constexpr (MAP==259) pos=j*259+y*16+x;
    else pos=x*257+y*16+j;
    a[j]=sm[pos*P+w];
  }
}
// Within each four-row group, adjacent columns occupy one 64-byte block.
// The two conjugate halves each need 512 * L float2 values as before.
DEV unsigned paired_address(unsigned row, unsigned col) {
  return ((col / 2) * L + (row / 4) * 4) * 2 + (col % 2) * 4 + row % 4;
}
template <int P, int MAP, int ROW, int BLOCKS, int LOAD, bool PAIRED=false>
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
    unsigned ix=PAIRED ? paired_address(row,local)
                         : (row/ROW)*(512*ROW)+local*ROW+row%ROW;
    scratch[(hi ? 512*L : 0)+ix]=a[j];
  }
}
template <int TILE, int CODE, bool PACK, int ROW = 1, bool PAIRED=false>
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
    unsigned ix = PAIRED ? paired_address(row, l)
                         : (row / ROW) * (512 * ROW) + l * ROW + row % ROW,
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

// Preserve the 16-step FP32 recurrence exactly. Compute the shared checkpoints
// from the original seed and increment once; the first 256 rows are untouched.
// The same immutable checkpoints apply to all eight templates in a graph.
__global__ void checkpoint19(F *table,const F *inc){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=256*L)return;
  F a=table[i],z=inc[i%L];
#pragma unroll
  for(unsigned j=1;j<16;++j){
    a=step(a,z);
    table[j*256*L+i]=a;
  }
}
__global__ void certify19(const F *table,const F *inc,int *bad){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=256*L)return;
  F a=table[i],z=inc[i%L];
  for(unsigned j=1;j<16;++j){
    a=step(a,z);
    F b=table[j*256*L+i];
    if(__float_as_uint(a.x)!=__float_as_uint(b.x)||__float_as_uint(a.y)!=__float_as_uint(b.y))atomicExch(bad,1);
  }
}
template<int E>
DEV void push19(F *dst,unsigned idx,F a,unsigned &fault) {
  if constexpr(E==0)Plane16<2>::put(dst,idx,a,fault);
  else {
    unsigned x=__float_as_uint(a.x),y=__float_as_uint(a.y);
    unsigned ax=x&0x7fffffffu,ay=y&0x7fffffffu;
    unsigned hx=__float_as_uint(__fadd_rd(fabsf(a.x),2152103936.f));
    unsigned hy=__float_as_uint(__fadd_rd(fabsf(a.y),2152103936.f));
    if constexpr(E&1)fault=max(fault,max(hx,hy));
    else fault|=unsigned(ax>=planes160::limit_bits||ay>=planes160::limit_bits);
    unsigned raw=__byte_perm(x,y,0x7632);
    unsigned low=__byte_perm(x,y,0x5410);
    unsigned high;
    if constexpr(E&2){
      unsigned u=hx<0x4f004700u?x>>16:hx;
      unsigned v=hy<0x4f004700u?y>>16:hy;
      high=__byte_perm(u,v,0x5410)|(raw&0x80008000u);
    } else if constexpr(E&4){
      unsigned u=ax<planes160::split?x>>16:hx;
      unsigned v=ay<planes160::split?y>>16:hy;
      high=__byte_perm(u,v,0x5410)|(raw&0x80008000u);
    }else{
      unsigned u=ax<planes160::split?x>>16:(hx|((x>>16)&0x8000u));
      unsigned v=ay<planes160::split?y>>16:(hy|((y>>16)&0x8000u));
      high=__byte_perm(u,v,0x5410);
    }
    auto p=(unsigned*)dst+Plane16<2>::loc(idx);
    if constexpr(E&8){__stcs(p+L,low);__stcs(p,high);}
    else{__stcs(p,high);__stcs(p+L,low);}
  }
}
template<int Chains,int Enc,int Order>
DEV void finish19(F(&a)[16],F* out,const F* seeds,const F* inc,unsigned g,unsigned id,unsigned col,int* failure){
  unsigned fault=0;
  F z=inc[col];
  static_assert(16%Chains==0);
  constexpr int n=16/Chains;
  F b[Chains];
#pragma unroll
  for(int i=0;i<Chains;++i)b[i]=seeds[(id+256*i*n)*L+col];
#pragma unroll
  for(int i=0;i<16;++i){
    int h=Order?i/n:i%Chains;
    int j=Order?i:i/Chains+h*n;
    push19<Enc>(out,g*M+(id+256*j)*L+col,mul(a[j],b[h]),fault);
    b[h]=step(b[h],z);
  }
  if((Enc&1)?(fault>=0x4f008000u):bool(fault))atomicExch(failure,1);
}

// Independent warp groups: retire one tile and gather the next. Both
// buffers are global. Kernel boundaries publish the completed tile.
// Only the transpose group enters the counted SM-local named barrier.
template <int W,int SUB,int ORDER,int HINT,int CS,int MAP,int Coded=0,int Chains=0,int Enc=0,int Order=0>
__global__ __launch_bounds__(32*SUB,32/SUB)
void conjoint160(const float *__restrict__ in, F *__restrict__ dest,
                 F *__restrict__ src,F *__restrict__ out,const int *__restrict__ steps,
                 const F *__restrict__ tw, const F *__restrict__ seeds,
                 const F *__restrict__ inc, unsigned next_col,const unsigned *start,int *failure=nullptr) {
  extern __shared__ F pairsm[];
  constexpr int R=8;
  unsigned lane160=threadIdx.x%(16*SUB);
  bool first=(threadIdx.x/(16*SUB))==ORDER;
  if (first) {
    unsigned off=next_col;
    F *temp=dest;
  unsigned lane = (blockIdx.x * (16*SUB) + lane160) % W,
           tile = (blockIdx.x * (16*SUB) + lane160) / W, g = tile % R;
  unsigned row=tile/R, col=off+lane;
  if constexpr(MAP==2) {
    g=(tile/16)%R;
    row=(tile/(16*R))*16+tile%16;
  }
  F a[16];
  const unsigned head = ((g + (start ? *start : 0)) * 8 + col / 512) * L;
  int4 v[4];
  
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
    if constexpr (HINT) a[j]={__ldcg(in+pair.x),__ldcg(in+pair.y)};
    else a[j]={in[pair.x],in[pair.y]};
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
  else {
    unsigned off=next_col-W;
    const F *temp=src;
  unsigned w = lane160 % SUB, x = lane160 / SUB;
  unsigned slot = blockIdx.x % (W / SUB), k = (blockIdx.x / (W / SUB)) % 16,
           g = blockIdx.x / (16 * (W / SUB));
  if constexpr(MAP==1) {
    g=(blockIdx.x/(W/SUB))%8;
    k=blockIdx.x/(8*(W/SUB));
  }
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
  asm volatile("barrier.sync 1, %0;" :: "n"(16*SUB) : "memory");
#pragma unroll
  for (int j = 0; j < 16; j++) {
    a[j] = pairsm[(x * 16 + j) * SUB + w];
  }
  fft16(a);
  unsigned id = k + 16 * x;
  if constexpr(Chains>0){
    static_assert(Coded==2);
    finish19<Chains,Enc,Order>(a,out,seeds,inc,g,id,off+col,failure);
  }else{
  unsigned fault=0;
  F b = seeds[id * L + off + col], z = inc[off + col];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    if constexpr(Coded)Plane16<Coded>::put(out,g*M+(id+256*j)*L+off+col,mul(a[j],b),fault);
    else if constexpr(CS) __stcs(out+g*M+(id+256*j)*L+off+col,mul(a[j],b));
    else out[g*M+(id+256*j)*L+off+col]=mul(a[j],b);
    b = step(b, z);
  }
  if constexpr(Coded)if(fault)atomicExch(failure,1);
  }
}

}
template <int W,int SUB,int ORDER,int HINT,int CS,int MAP,int Coded=0,int Chains=0,int Enc=0,int Order=0>
void pair160(const float *x,F *out,F *scratch,Layout t,cudaStream_t st,const unsigned *start,int *failure=nullptr) {
  constexpr int stride=8*4096*W;
  orbit_pass<W,8,3,32><<<256*W*8/256,256,0,st>>>(x,scratch,t.steps,t.tw,0,start);
  for (int j=1;j<L/W;++j) {
    auto dst=scratch+(j%2)*stride;
    auto src=scratch+((j+1)%2)*stride;
    conjoint160<W,SUB,ORDER,HINT,CS,MAP,Coded,Chains,Enc,Order><<<8*16*(W/SUB),SUB*32,SUB*2048,st>>>(x,dst,src,out,t.steps,t.tw,t.twiddle,t.inc,j*W,start,failure);
  }
  orbit_next<W,8,32,true,Coded><<<8*16*(W/32),512,65536,st>>>(scratch+stride,out,t.tw,t.twiddle,t.inc,L-W,failure);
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

using namespace std;
constexpr unsigned QMAX = 5000000;
constexpr int BW = 128, Depth = 8;
static_assert(sizeof(Peak25) == 16, "Peak record mismatch");
// Two four-bin groups share each K<=8 input pair. For K>8 the
// second group may span the next pair, selected once per phase.
struct Pick160 {
  const unsigned char *region;
  const uint4 *selectors;
};
struct Gather160 {
  unsigned char *qp_region=nullptr;
  unsigned char *region;
  uint4 *selectors;
  operator Pick160() const { return {region,selectors}; }
  Gather160() {
    if (std::fegetround() != FE_TONEAREST)
      throw std::runtime_error("FP32 harmonic table requires round-to-nearest");
    constexpr unsigned warps=M/256;
    std::vector<unsigned> cuts={0,warps};
    for(unsigned k=1;k<16;++k)
      for(unsigned e=20;e<=24;++e) {
        unsigned w=(1u<<(e+4))/(256*k);
        if(w<warps) {cuts.push_back(w); cuts.push_back(w+1);}
      }
    std::sort(cuts.begin(),cuts.end());
    cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    if(cuts.size()>256) throw std::runtime_error("harmonic region count");
    std::vector<unsigned char> r(warps);
    std::vector<uint4> t(160*cuts.size());
    for(unsigned c=0;c+1<cuts.size();++c) {
      std::fill(r.begin()+cuts[c],r.begin()+cuts[c+1],c);
      for(unsigned lane=0;lane<32;++lane) {
        const unsigned g=cuts[c]*32+lane;
        unsigned packed[16]={};
        for(unsigned k=1;k<16;++k) {
          unsigned sel=0,choice=0;
          for(unsigned j=0;j<8;++j) {
            volatile float prod=float(8*g+j)*float(k*0.0625f);
            const unsigned bin=unsigned(std::nearbyint(float(prod)));
            const unsigned rel=bin-4*((g*k)>>3);
            if(rel>(j<4 || k<=8 ? 7u:11u)) throw std::runtime_error("harmonic gather outside window");
            if(j>=4 && rel<4) choice|=1;
            if(j>=4 && rel>=8) choice|=2;
            sel |= (rel&7) << (4*j);
          }
          if(choice==3) throw std::runtime_error("gapped harmonic window");
          if(choice==2) packed[15] |= 1u<<k;
          packed[k-1]=sel;
        }
        for(unsigned h=0;h<4;++h)
          memcpy(&t[160*c+lane+32*h],packed+4*h,16);
        unsigned odd[4]={};
        for(unsigned k=1;k<16;k+=2) for(unsigned j=0;j<4;j++) {
          volatile float prod=float(4*g+j)*float(k*0.0625f);
          const unsigned bin=unsigned(std::nearbyint(float(prod)));
          const unsigned rel=bin-4*((g*k)>>4);
          if(rel>7) throw std::runtime_error("harmonic odd window");
          odd[k/4]|=rel<<(4*j+((k&2)?16:0));
        }
        memcpy(&t[160*c+lane+128],odd,16);
      }
    }
    // The first 8/16 lanes repeat exactly in most regions. Check the
    // actual generated table, not just the mathematical phase period.
    std::vector<unsigned char> packed_region(r);
    if(cuts.size()>128)throw std::runtime_error("qpack region tag overflow");
    for(unsigned c=0;c+1<cuts.size();++c){
      bool exact=true;
      for(unsigned word=0;word<5;++word)for(unsigned lane=0;lane<32;++lane){
        auto *p=t.data()+160*c+32*word;
        if(std::memcmp(p+lane,p+(lane&(word==4?15:7)),sizeof(uint4)))exact=false;
      }
      if(!exact)for(unsigned i=cuts[c];i<cuts[c+1];++i)packed_region[i]|=128;
    }
    qp_region=alloc<unsigned char>(packed_region.size());
    CK(cudaMemcpy(qp_region,packed_region.data(),packed_region.size(),cudaMemcpyHostToDevice));
    region=alloc<unsigned char>(r.size());
    selectors=alloc<uint4>(t.size());
    CK(cudaMemcpy(region,r.data(),r.size(),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(selectors,t.data(),t.size()*sizeof(uint4),cudaMemcpyHostToDevice));
  }
  Gather160(const Gather160&)=delete;
  ~Gather160(){cudaFree(qp_region);cudaFree(region);cudaFree(selectors);}
};
struct Lane160 {
  uint4 sel[4],odd;
  DEV Lane160(Pick160 t,unsigned g) {
    unsigned slot=t.region[g>>5]*160+(g&31);
#pragma unroll
    for(unsigned h=0;h<4;++h) sel[h]=t.selectors[slot+32*h];
    odd=t.selectors[slot+128];
  }
  template<int K> DEV unsigned select() const {
    static_assert(K>0 && K<16);
    constexpr int r=(K-1)%4;
    uint4 part=sel[(K-1)/4];
    return r==0?part.x:r==1?part.y:r==2?part.z:part.w;
  }
};

template<int K,int Load>
DEV uint2 group8(const unsigned *q,unsigned g,const Lane160& lane) {
  if constexpr(K==16) return ((const uint2*)q)[g];
  else {
    const unsigned ix=(g*K)>>3,s=lane.select<K>();
    unsigned lo=q[ix],hi=q[ix+1],op=lo;
    if constexpr(K>8) {
      if constexpr(Load==0) op=(lane.sel[3].w&(1u<<K))?q[ix+2]:lo;
      else if constexpr(Load==1) op=q[ix+((lane.sel[3].w>>(K-1))&2)];
      else {
        unsigned third=__ldca(q+ix+2);
        op=(lane.sel[3].w&(1u<<K))?third:lo;
      }
    }
    uint2 out;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(out.x) : "r"(lo),"r"(hi),"r"(s));
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(out.y) : "r"(op),"r"(hi),"r"(s>>16));
    return out;
  }
}
// Cheap rejection for a group of four. A byte >=32 forces exact fallback.
// Otherwise all groups of eight fit in a byte, and the early folds are
// bounded by 31,62,124. If d and odd are both <128, e fits in a byte.
// A carry from adding 16 flags every byte >=240. Inter-byte carries can
// only cause extra work; all ambiguous groups use the exact original test.
DEV bool reject160(const unsigned (&z)[16]) {
  unsigned hi=0;
#pragma unroll
  for(int k=0;k<16;++k) hi|=z[k];
  unsigned b=z[15]+z[7], c=b+z[11]+z[3];
  unsigned d=c+z[1]+z[5]+z[9]+z[13];
  unsigned odd=z[0]+z[2]+z[4]+z[6]+z[8]+z[10]+z[12]+z[14];
  unsigned e=d+odd;
  unsigned h=(b+0x44444444u)|(c+0x24242424u)|d|odd|(e&~(e+0x10101010u));
  return ((hi&0xe0e0e0e0u)|(h&0x80808080u))==0;
}
// For x=8*g+j, even j, the child's Kth input is the parent's (2*K)th.
// One thread scans 4 bins at 4*g and 8 bins at 8*g. Parent groups have
// an even highest bit. Their children have the next (odd) highest bit.
constexpr unsigned Parents160=(M/4-1)/3;
DEV unsigned parent160(unsigned t) {
  unsigned lead=1u<<((31-__clz(3*t+1))&~1);
  return t+(2*lead+1)/3;
}
template<int K>
DEV unsigned odd160(const unsigned *q,unsigned g,const Lane160& lane) {
  static_assert(K&1);
  unsigned ix=(g*K)>>4;
  uint4 meta=lane.odd;
  constexpr int r=(K-1)/4;
  unsigned v=r==0?meta.x:r==1?meta.y:r==2?meta.z:meta.w;
  unsigned s=(K&2)?v>>16:v,out;
  asm("prmt.b32 %0,%1,%2,%3;" : "=r"(out) : "r"(q[ix]),"r"(q[ix+1]),"r"(s));
  return out;
}
template<int Load>
DEV uint3 triple_gate160(const unsigned char *q,unsigned g,Pick160 t) {
  unsigned z[16],b[16],p[16];
  const Lane160 lut(t,g);
#define GET8(K) { uint2 pair=group8<K,Load>((const unsigned*)q,g,lut); z[K-1]=pair.x; b[K-1]=pair.y; }
#define BOTH(K) GET8(K) p[2*K-1]=__byte_perm(z[K-1],b[K-1],0x6420); p[2*K-2]=odd160<2*K-1>((const unsigned*)q,g,lut)
  BOTH(1);BOTH(2);BOTH(3);BOTH(4);BOTH(5);BOTH(6);BOTH(7);BOTH(8);
#undef BOTH
  unsigned a=reject160(p);
  GET8(16);GET8(12);GET8(10);GET8(14);
  GET8(9);GET8(11);GET8(13);GET8(15);
#undef GET8
  return {a,unsigned(reject160(z)),unsigned(reject160(b))};
}
// All alternatives are predictors of *bits*, never substitute coefficients.
// Each pair is encoded as two 4-bit corrections by comparison with the actual
// local cuFFT impulse. We also check every decoded float2 against the impulse.
constexpr unsigned anchor_start = M/16+2;
template<int SHIFT>
__global__ void fill_anchor(F *t) {
  unsigned j=(blockIdx.x*blockDim.x+threadIdx.x)<<SHIFT;
  if (j>M/2)return;
  F a;
  float phase=__fmul_rn(float(j),-2.f*float(M_PI)/N);
  sincosf(phase,&a.y,&a.x);
  t[anchor_start+(j>>SHIFT)] = a;
}
template<int Mode>
DEV F predict160(const F *t,unsigned j){
  float angle=__fmul_rn(float(j),-2.f*float(M_PI)/N);
  F w;
  if constexpr(Mode>=8) {
    bool sw=j>M/4;
    float y=sw?fabsf((float(M_PI/2)+angle)-4.371138828673793e-8f):-angle;
    float r=y*y;
    float u=__fmaf_rn(1.f/362880.f,r,-1.f/5040.f);
    u=__fmaf_rn(u,r,1.f/120.f);
    u=__fmaf_rn(u,r,-1.f/6.f);
    float sn=__fmaf_rn(u,r*y,y),cs;
    if constexpr(Mode==8) cs=__cosf(y);
    else {
      u=__fmaf_rn(-1.f/3628800.f,r,1.f/40320.f);
      u=__fmaf_rn(u,r,-1.f/720.f);
      u=__fmaf_rn(u,r,1.f/24.f);
      u=__fmaf_rn(u,r,-.5f);
      cs=__fmaf_rn(u,r,1.f);
    }
    w = sw ? F{sn,-cs}:F{cs,-sn};
  } else {
    constexpr int SHIFT=Mode<=2?9:Mode<=4?10:Mode<=6?11:12;
    constexpr int B=1<<SHIFT;
    unsigned h=(j+((Mode&1)?B/2:j>M/4?B-1:0))>>SHIFT;
    float d=__fsub_rn(angle,__fmul_rn(float(h),-2.f*float(M_PI)/N*B));
    F z=t[anchor_start+h];
    w.x=__fmaf_rn(-z.y,d,z.x);
    w.y=__fmaf_rn(z.x,d,z.y);
    if constexpr(Mode>=6) {
      float e=-.5f*d*d;
      w.x=__fmaf_rn(e,z.x,w.x);
      w.y=__fmaf_rn(e,z.y,w.y);
    }
    w.x=fabsf(w.x);
  }
  if(!j) w=F{1.f,0.f};
  return w;
}
template<int Mode>
DEV F decode160(const F* table,unsigned k){
  if constexpr(!Mode) return code_tw(table,k);
  unsigned j=min(k,M-k);
  unsigned q=((const unsigned char*)table)[j];
  F w=predict160<Mode>(table,j);
  w.x=__uint_as_float(__float_as_uint(w.x)+(q&15u)-8u);
  w.y=__uint_as_float(__float_as_uint(w.y)+(q>>4)-8u);
  if (k>M/2) w.x=-w.x;
  return w;
}
template<int Mode>
__global__ void encode160(F *t, const F *actual,unsigned *bad){
  unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j>M/2)return;
  auto v=predict160<Mode>(t,j);
  unsigned a=__float_as_uint(actual[j].x)-__float_as_uint(v.x)+8;
  unsigned b=__float_as_uint(actual[j].y)-__float_as_uint(v.y)+8;
  if(a>15 || b>15) atomicAdd(bad,1u);
  ((unsigned char*)t)[j]=(a&15)|(b<<4);
}
template<int Mode>
__global__ void check160(const F *t,const F *actual,unsigned *bad){
  unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j>M/2)return;
  F w=decode160<Mode>(t,j);
  if(__float_as_uint(w.x)!=__float_as_uint(actual[j].x) ||
     __float_as_uint(w.y)!=__float_as_uint(actual[j].y)) atomicAdd(bad,1u);
}
template<int Mode>
bool prepare160(F *&t,const F *post){
  constexpr int shift=Mode<=2?9:Mode<=4?10:Mode<=6?11:12;
  constexpr int count=(M/2>>shift)+1;
  t=alloc<F>(anchor_start+count);
  if constexpr(Mode<8) fill_anchor<shift><<<(count+255)/256,256>>>(t);
  auto d=alloc<unsigned>(2);
  CK(cudaMemset(d,0,8));
  encode160<Mode><<<M/512+1,256>>>(t,post,d);
  check160<Mode><<<M/512+1,256>>>(t,post,d+1);
  auto n=copy(d,2);
  CK(cudaFree(d));
  fprintf(stderr,"TWIDDLE mode=%d n=%u overflow=%u mismatch=%u\n",Mode,M/2+1,n[0],n[1]);
  return !n[0] && !n[1];
}
// Exact upper-byte lookup on intervals of positive FP32 power.
// sqrtf, subtraction, division by a positive sigma and upper_byte are
// monotone on finite nonnegative inputs. If an interval contains a single
// transition, binary-search its *first* representable high-side input.
// Other intervals go through the original expression. No tolerance.
DEV unsigned q_value(unsigned word, float mean,float sigma) {
  return upper_byte((sqrtf(__uint_as_float(word))-mean)/sigma);
}
template<int B>
__global__ void make_q(unsigned *lut,float mean,float sigma) {
  unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
  if(idx>=(1u<<(32-B)))return;
  constexpr unsigned size=1u<<B;
  unsigned base=idx<<B,last=base+size-1;
  if(last>=0x7f800000u || !(sigma>0) || !isfinite(mean) || !isfinite(sigma)) {
    lut[idx]=0xff000000u|size;
    return;
  }
  unsigned a=q_value(base,mean,sigma);
  unsigned z=q_value(last,mean,sigma);
  unsigned lim=size;
  if(z==a+1) {
    unsigned lo=base,hi=last;
#pragma unroll 1
    while(hi>lo+1){
      unsigned m=lo+(hi-lo)/2;
      if(q_value(m,mean,sigma)==a)lo=m;
      else hi=m;
    }
    lim=hi-base;
  }else if(z!=a) a=255u;
  lut[idx]=(a<<24)|lim;
}
template<int B>
DEV void q_exact(F a,F b,float mean,float sigma,unsigned char *q,float *out,
                 unsigned i,const unsigned *lut,unsigned write_cutoff){
  float p=fmaxf(norm2(a),.5f*norm2(diff(a,b)));
  constexpr unsigned bits=(1u<<B)-1u;
  unsigned x=__float_as_uint(p);
  unsigned entry=lut[x>>B];
  unsigned est=(entry>>24)+unsigned((entry&0xffffffu)<=(x&bits));
  unsigned val=est;
  if(est>=32 || write_cutoff==0){
    float v=(sqrtf(p)-mean)/sigma;
    if (est>=32) val=upper_byte(v);
    if(write_cutoff<256)out[i]=v;
  }
  q[i]=val;
}
template <int B,int TILE, int CODE, bool PACK, int ROW = 1, bool PAIRED=false>
__global__ void
q_rows(const F *__restrict__ scratch, const F *__restrict__ table,
             float *__restrict__ out, unsigned offset, float mean, float sigma,
             unsigned char *upper, unsigned groupSlot,unsigned cutoff,const unsigned *lut) {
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
    unsigned ix = PAIRED ? paired_address(row, l)
                         : (row / ROW) * (512 * ROW) + l * ROW + row % ROW,
             stride = 512 * L;
    if (l >= 512) {
      ix = 2 * L * 512 + groupSlot * 16 * L + (offset / 512) * 4 * L + row +
           (l == 512 ? L : 0);
      stride = 2 * L;
    }
    F a = scratch[ix], z = scratch[ix + stride];
    F tw = decode160<3>(table,k);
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
  q_exact<B>(lo,left,mean,sigma,upper,out,k,lut,cutoff);
  if (offset+l || !k)
    q_exact<B>(hi,right,mean,sigma,upper,out,M-k,lut,cutoff);
  if (offset+l==2047)
    q_exact<B>(lp[rot*G+tid+2],lo,mean,sigma,upper,out,k+1,lut,cutoff);
}
// A workload-generated set of 4096-point transforms for sparse FP32 retrieval.
// No observation values are cached across trials.
struct Requests {
  unsigned *pending, *ncols, *seen, *cols, *ids,*rev; F *compact;
  F *freq;
  template<int Mode=0> DEV void addcol(unsigned c) const {
    unsigned row=(c>>12)&4095;
    if constexpr(Mode>0){
      c&=4095;
      unsigned *entry=rev+L+c;
      unsigned old=0;
      if constexpr(Mode==1) old=atomicOr(entry,1u<<((row>>5)&7));
      if constexpr(Mode==2) old=atomicOr(entry,1u<<((row>>3)&31));
      if constexpr(Mode==3 || Mode==4) {
        unsigned tag=1+(Mode==3?(row&255):row);
        old=atomicCAS(entry,0u,tag);
        if(old && old!=tag) atomicExch(entry,0x80000000u);
      }
      if constexpr(Mode>=5) {
        unsigned bin=Mode==5?row&255:row;
        unsigned stride=Mode==5?8:128;
        atomicOr(rev+L*2+c*stride+bin/32,1u<<(bin&31));
        old=atomicOr(entry,1u<<((row>>5)&7));
      }
      if(!old)cols[atomicAdd(ncols,1u)]=c;
      return;
    }
    c&=4095;
    unsigned bit=1u<<(c&31);
    if(!(atomicOr(seen+c/32,bit)&bit)) cols[atomicAdd(ncols,1u)]=c;
  }
};
// 1. Generate a compact list of positions passing the original five upper bounds.
__device__ __noinline__ void gate_only(const unsigned char *q,unsigned x,Requests r){
#pragma unroll 1
  for(int j=0;j<4;++j)
    if(can_pass(q,x+j)) r.ids[atomicAdd(r.pending,1u)]=x+j;
}
template <int CTA>
__global__ void queue160(const unsigned char *q,Requests r,Pick160 t) {
  unsigned id=blockIdx.x*CTA+threadIdx.x;
  if(id>=Parents160){
    if(id==Parents160){
      gate_only(q,0,r);
      if(can_pass(q,M))r.ids[atomicAdd(r.pending,1u)]=M;
    }
    return;
  }
  unsigned g=parent160(id);
  uint3 no=triple_gate160<2>(q,g,t);
  if(no.x && no.y && no.z) return;
  if(!no.x) gate_only(q,4*g,r);
  if(!no.y) gate_only(q,8*g,r);
  if(!no.z) gate_only(q,8*g+4,r);
}
// Exact selector aliasing: addresses are redirected only after the host
// verifies equality of every single 128-bit table word in the region.
struct QPLane19 {
  uint4 sel[4],odd;
  template<bool Periodic>
  DEV void load(Pick160 t,unsigned g,const unsigned char *periodic) {
    unsigned tag=Periodic?periodic[g>>5]:t.region[g>>5];
    unsigned base=(Periodic?(tag&127u):tag)*160u;
    unsigned wide=Periodic&&tag<128?(g&7):(g&31);
    unsigned narrow=Periodic&&tag<128?(g&15):(g&31);
#pragma unroll
    for(unsigned h=0;h<4;++h)sel[h]=t.selectors[base+wide+32*h];
    odd=t.selectors[base+narrow+128];
  }
  template<int K> DEV unsigned select() const {
    static_assert(K>0 && K<16);
    constexpr int r=(K-1)%4;
    uint4 v=sel[(K-1)/4];
    return r==0?v.x:r==1?v.y:r==2?v.z:v.w;
  }
};
template<int K,int Shift,bool MulHi>
DEV unsigned qp_index19(unsigned g) {
  static_assert(K>0 && K<16 && (Shift==3 || Shift==4));
  if constexpr(!MulHi) return (g*K)>>Shift;
  else if constexpr(K==(1<<Shift)) return g;
  else if constexpr(K>(1<<Shift))
    return g+__umulhi(g,unsigned(K-(1<<Shift))<<(32-Shift));
  else return __umulhi(g,unsigned(K)<<(32-Shift));
}
template<int K,bool H>
DEV uint2 qp_eight19(const unsigned *q,unsigned g,const QPLane19 &lane) {
  if constexpr(K==16) return ((const uint2*)q)[g];
  else {
    const unsigned ix=qp_index19<K,3,H>(g),s=lane.select<K>();
    unsigned lo=q[ix],hi=q[ix+1],op=lo;
    if constexpr(K>8) {
      unsigned third=__ldca(q+ix+2);
      op=(lane.sel[3].w&(1u<<K))?third:lo;
    }
    uint2 out;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(out.x) : "r"(lo),"r"(hi),"r"(s));
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(out.y) : "r"(op),"r"(hi),"r"(s>>16));
    return out;
  }
}
template<int K,bool H>
DEV unsigned qp_odd19(const unsigned *q,unsigned g,const QPLane19& lane) {
  static_assert(K&1);
  unsigned ix=qp_index19<K,4,H>(g);
  uint4 meta=lane.odd;
  constexpr int r=(K-1)/4;
  unsigned v=r==0?meta.x:r==1?meta.y:r==2?meta.z:meta.w;
  unsigned s=(K&2)?v>>16:v,out;
  asm("prmt.b32 %0,%1,%2,%3;" : "=r"(out) : "r"(q[ix]),"r"(q[ix+1]),"r"(s));
  return out;
}
// When every input byte is <=31 all 2/4/8-term subtotals are carry-free.
// This is exactly the X19 packed rejection on that domain.
DEV unsigned qp_flags19(unsigned b,unsigned c,unsigned d,unsigned odd) {
  unsigned e=d+odd;
  return ((b+0x44444444u)|(c+0x24242424u)|d|odd|(e&~(e+0x10101010u)))&0x80808080u;
}
// If an odd child byte could have carried into an even byte during a
// packed sum, fall back to the original gate for the parent quartet.
__device__ __noinline__ unsigned qp_original_parent19(const unsigned char *q,unsigned g,Pick160 t) {
  return triple_gate160<2>(q,g,t).x;
}
template<int Gate,bool Periodic,bool MulHi>
DEV uint3 qp_test19(const unsigned char *q,unsigned g,Pick160 t,
                    const unsigned char *periodic) {
  if constexpr(Gate==0 && !Periodic && !MulHi) return triple_gate160<2>(q,g,t);
  QPLane19 lane;
  lane.load<Periodic>(t,g,periodic);
  unsigned z[16],b[16],p[16];
#define QP8(K) {auto v=qp_eight19<K,MulHi>((const unsigned*)q,g,lane);z[K-1]=v.x;b[K-1]=v.y;}
#define QP_BOTH(K) QP8(K) if constexpr(Gate==0)p[2*K-1]=__byte_perm(z[K-1],b[K-1],0x6420); p[2*K-2]=qp_odd19<2*K-1,MulHi>((const unsigned*)q,g,lane)
  QP_BOTH(1);QP_BOTH(2);QP_BOTH(3);QP_BOTH(4);
  QP_BOTH(5);QP_BOTH(6);QP_BOTH(7);QP_BOTH(8);
#undef QP_BOTH
  unsigned parent;
  if constexpr(Gate==0) parent=reject160(p);
  else {
    unsigned saturation=0,oddhigh=0;
#pragma unroll
    for(int j=0;j<8;++j){saturation|=z[j]|b[j];oddhigh|=p[2*j];}
    // For even target positions of both children, K is exactly the
    // parent's 2*K. Move three subtotals instead of eight individual terms.
    unsigned z2=z[7]+z[3], b2=b[7]+b[3];
    unsigned z4=z2+z[1]+z[5], b4=b2+b[1]+b[5];
    unsigned z8=z4+z[0]+z[2]+z[4]+z[6], b8=b4+b[0]+b[2]+b[4]+b[6];
    unsigned p2=__byte_perm(z2,b2,0x6420), p4=__byte_perm(z4,b4,0x6420);
    unsigned p8=__byte_perm(z8,b8,0x6420);
    unsigned odd=p[0]+p[2]+p[4]+p[6]+p[8]+p[10]+p[12]+p[14];
    unsigned flags=qp_flags19(p2,p4,p8,odd);
    parent=(flags|(oddhigh&0xe0e0e0e0u))==0;
    if(saturation&0xe0e0e0e0u) {
      if constexpr(Gate==1)parent=qp_original_parent19(q,g,t);
      else {
#pragma unroll
        for(int k=0;k<8;++k)p[2*k+1]=__byte_perm(z[k],b[k],0x6420);
        parent=reject160(p);
      }
    }
  }
  QP8(16);QP8(12);QP8(10);QP8(14);QP8(9);QP8(11);QP8(13);QP8(15);
#undef QP8
  return {parent,unsigned(reject160(z)),unsigned(reject160(b))};
}
constexpr unsigned qpRoots19=(Parents160-1)/5;
static_assert(qpRoots19*5+1==Parents160);
DEV unsigned qp_root19(unsigned t) {
  unsigned log2=31-__clz(15*t+4);
  unsigned first=1u<<(2+4*((log2-2)/4));
  return t+(14*first+4)/15;
}
template<int Order,int CTA>
DEV unsigned qp_parent19() {
  unsigned tid=threadIdx.x,id=blockIdx.x*CTA+tid;
  if constexpr(Order<=1) {
    if(id>=Parents160)return id==Parents160?0:~0u;
    if constexpr(Order==1)id=Parents160-1-id;
    return parent160(id);
  } else {
    // Each group of five warps processes one root and four adjacent
    // descendants. In this tree a group already owns two binary levels.
    static_assert(CTA%160==0);
    constexpr unsigned width=CTA/5;
    unsigned slot=tid<width?tid:(tid-width)/4;
    unsigned t=blockIdx.x*width+slot;
    if(t>=qpRoots19) {
      if(t==qpRoots19 && tid<width)return 1;
      if(t==qpRoots19 && tid==width+4*slot)return 0;
      return ~0u;
    }
    if constexpr(Order==3)t=qpRoots19-1-t;
    unsigned root=qp_root19(t);
    return tid<width?root:4*root+(tid&3);
  }
}
template<int Order,int CTA,int Gate,bool Periodic,bool MulHi>
__global__ void qpack19(const unsigned char *__restrict__ q,Requests r,Pick160 t,
                        const unsigned char *__restrict__ periodic) {
  unsigned g=qp_parent19<Order,CTA>();
  if(g==~0u)return;
  if(!g) {
    gate_only(q,0,r);
    if(can_pass(q,M))r.ids[atomicAdd(r.pending,1u)]=M;
    return;
  }
  uint3 no=qp_test19<Gate,Periodic,MulHi>(q,g,t,periodic);
  if(no.x&&no.y&&no.z)return;
  if(!no.x)gate_only(q,4*g,r);
  if(!no.y)gate_only(q,8*g,r);
  if(!no.z)gate_only(q,8*g+4,r);
}
// The first n factors are the exact terms of fold log2(n).
DEV unsigned factor160(unsigned lane){
  // low to high nibbles: 16,8,12,4,2,6,10,14 then 1,3,5,...15
  unsigned bits=lane<8?0xea624c80u:0xfdb97531u;
  return lane ? ((bits >> (4*(lane&7)))&15) : 16;
}
DEV int sparse_index(unsigned x,unsigned lane){
  return __float2int_rn(__fmul_rn(float(x),factor160(lane)*.0625f));
}
// 2. Lanes represent terms in the precise public FP32 addition order.
// Only determine how far to reconstruct: the integer upper tests have
// exactly the normal tie-inclusive thresholds.
template<int Mode=0> __global__ void expand160(const unsigned char *q,Found25 f,Requests r,unsigned keep) {
  unsigned lane=threadIdx.x%16;
  unsigned mask=(threadIdx.x&16)?0xffff0000u:0xffffu;
  for(unsigned u=(blockDim.x*blockIdx.x+threadIdx.x)/16;u<*r.pending;u+=blockDim.x*gridDim.x/16){
    unsigned x=__shfl_sync(mask,lane?0u:r.ids[u],0,16);
    int a=sparse_index(x,lane);
    unsigned val=q[a],acc=val;
    // Inclusive prefix sum on the sixteen unsigned upper bytes.
#pragma unroll
    for(int s=1;s<16;s*=2) {
      unsigned left=__shfl_up_sync(mask,acc,s,16);
      if(lane>=s)acc+=left;
    }
    unsigned n=lane+1, l=31-__clz(n);
    unsigned cutoff=l==4?240:l==3?147:l==2?92:l?60:39;
    bool pass=!(n&lane) && acc>=cutoff && int(x)>=f.r.begin[l] && int(x)<f.r.end[l];
    unsigned votes=__ballot_sync(mask,pass);
    votes=(votes>>((threadIdx.x&16)?16:0))&65535;
    unsigned need=32-__clz(votes);
    if (!lane)r.ids[u]=(x<<5)|need;
    // Only terms whose power was not stored need reconstruction.
    // Mark both complex partners for a and for the interbin neighbour.
    if (val<keep && lane<need) {
      r.addcol<Mode>(a);r.addcol<Mode>(0u-a);
      r.addcol<Mode>(a-1);r.addcol<Mode>(1u-a);
    }
  }
}
template<int Mode=0,int Coded=0> __global__ __launch_bounds__(256,2) void recover_fft(const F *__restrict__ src, const F *tw, Requests r) {
  extern __shared__ F smr[];
  unsigned id=threadIdx.x;
  unsigned n=*r.ncols;
  for(unsigned idx=blockIdx.x;idx<n;idx+=gridDim.x){
    unsigned c=r.cols[idx]; if(!id) r.rev[c]=idx;
    F a[16];
#pragma unroll
    for(int j=0;j<16;++j) a[j]=Plane16<Coded>::template get<true>(src,c*L+id+256*j);
    exchange11<0,1,259,0>(a,tw,id,0,smr);
    exchange11<1,1,259,0>(a,tw,id,0,smr);
    unsigned hdr=Mode?r.rev[L+c]:0;
    bool need=true;
    if constexpr(Mode==1)need=(hdr>>(id/32))&1;
    if constexpr(Mode==2)need=(hdr>>(id/8))&1;
    if constexpr(Mode==3 || Mode==4)need=(hdr>>31)||((hdr-1)&255)==id;
    if constexpr(Mode==5)need=(r.rev[2*L+8*c+id/32]>>(id&31))&1;
    if constexpr(Mode==6)need=(hdr>>(id/32))&1;
    if(need){
      fft16(a);
      F *dst=(r.compact && idx<1024 ? r.compact : r.freq)+(r.compact?idx:c)*L+id;
#pragma unroll
      for(int j=0;j<16;++j) {
        bool emit=true;
        if constexpr(Mode==4) emit=(hdr>>31)||(hdr-1)==id+256*j;
        if constexpr(Mode==6)emit=(r.rev[2*L+128*c+8*j+id/32]>>(id&31))&1;
        if(emit) dst[256*j]=a[j];
      }
    }
    if(idx+gridDim.x<n) __syncthreads();
  }
}
DEV F sparse_pair(Requests req, const F *post,unsigned j,bool upper) {
  unsigned y=(M-j)&(M-1);
  unsigned ka=j&(L-1),kb=y&(L-1);
  if(req.compact){ka=req.rev[ka];kb=req.rev[kb];}
  F a=(req.compact && ka<1024?req.compact:req.freq)[ka*L+(j>>12)];
  F b=(req.compact && kb<1024?req.compact:req.freq)[kb*L+(y>>12)];
  F hi;
  F lo=powerpair(a,b,code_tw(post,j),hi,j==0);
  return upper?hi:lo;
}
DEV float sparse_power(Requests req,const F *post,unsigned x,float mean,float sigma){
  bool hi=(x&(L-1))>2048 || x==M;
  unsigned j=hi ? M-x:x;
  F now=sparse_pair(req,post,j,hi);
  F prev=x ? sparse_pair(req,post,hi?j+1:j-1,hi):F{0.f,0.f};
  return normp(now,prev,mean,sigma);
}
__global__ void emit160(Requests r,const float *power,const unsigned char *q,const F *table,
    float mean,float sigma,Found25 hits,unsigned trial,const unsigned *pos,
    unsigned keep,unsigned long long *mismatches){
  unsigned lane=threadIdx.x%16;
  for(unsigned u=(blockDim.x*blockIdx.x+threadIdx.x)/16;u<*r.pending;u+=blockDim.x*gridDim.x/16){
    unsigned key=r.ids[u],x=key>>5,terms=key&31; if(!terms)continue;
    int i=sparse_index(x,lane);
    float val=0.f;
    if(lane<terms){
      if(q[i]>=keep)val=power[i];
      else val=sparse_power(r,table,i,mean,sigma);
      if(mismatches && __float_as_uint(power[i])!=__float_as_uint(val))
        atomicAdd(mismatches,1ULL);
    }
    unsigned mask=(threadIdx.x&16)?0xffff0000u:0xffffu;
    float v=0;
#pragma unroll
    for(unsigned j=0;j<16;++j){
      float f=__shfl_sync(mask,val,j,16);
      if(!lane && j<terms){
        if(j==0)v=f; else v+=f;
        if(j==0)hits.add(trial+*pos,0,x,v);
        if(j==1)hits.add(trial+*pos,1,x,v*0.7071067811865475f);
        if(j==3)hits.add(trial+*pos,2,x,v*0.5f);
        if(j==7)hits.add(trial+*pos,3,x,v*0.35355339059327373f);
        if(j==15)hits.add(trial+*pos,4,x,v*0.25f);
      }
    }
  }
}
template <int S, int P, int MAP, int LOAD>
DEV void stripe_exchange(F (&a)[16], const F *tw, int id, int w, F *sm, unsigned bar) {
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
    asm volatile("barrier.sync %0,256;" :: "r"(bar):"memory");
#pragma unroll
  for (int j=0; j<16; ++j) {
    int pos;
    if constexpr(S==0) pos=j*256+id;
    else if constexpr(MAP==0) pos=j*272+x*17+y;
    else if constexpr(MAP==1) pos=j*256+x*16+(x^y);
    else if constexpr (MAP==259) pos=x*259+j*16+y;
    else pos=j*257+id;
    sm[pos*P+w]=a[j];
  }
  asm volatile("barrier.sync %0,256;" :: "r"(bar):"memory");
#pragma unroll
  for (int j=0; j<16; ++j) {
    int pos;
    if constexpr(S==0) pos=y*256+j*16+x;
    else if constexpr(MAP==0) pos=y*272+j*17+x;
    else if constexpr(MAP==1) pos=y*256+j*16+(j^x);
    else if constexpr (MAP==259) pos=j*259+y*16+x;
    else pos=x*257+y*16+j;
    a[j]=sm[pos*P+w];
  }
}
DEV void queue_item(const unsigned char *q, Requests r,Pick160 t,unsigned id) {
  if(id>=Parents160){
    if(id==Parents160){
      gate_only(q,0,r);
      if(can_pass(q,M))r.ids[atomicAdd(r.pending,1u)]=M;
    }
    return;
  }
  unsigned g=parent160(id);
  uint3 no=triple_gate160<2>(q,g,t);
  if(no.x && no.y && no.z) return;
  if(!no.x) gate_only(q,4*g,r);
  if(!no.y) gate_only(q,8*g,r);
  if(!no.z) gate_only(q,8*g+4,r);
}

template<unsigned B,unsigned Q,unsigned TOP,unsigned S,unsigned MIN,unsigned NW>
__global__ __launch_bounds__(B*256+Q,MIN)
void weave(const F *__restrict__ input,F *__restrict__ scratch,
           const F *__restrict__ tw,unsigned offset,
           const unsigned char *__restrict__ q,Requests rr,Pick160 lut){
  constexpr unsigned T=256*B;
  extern __shared__ F weaveSm[];
  unsigned tid=threadIdx.x;
  // Only the FFT warp group uses named barrier #1. The other warps
  // consume an immutable q8 plane left by the preceding template.
  if(TOP ? tid>=Q : tid<T) {
    unsigned lane=TOP ? tid-Q : tid;
    unsigned id=lane&255, batch=lane>>8;
    F *sm=weaveSm+batch*259*16;
    unsigned col=blockIdx.x*B+batch, local=col&511;
    bool hi=col>=512;
    int c=int(offset)+local;
    unsigned kk=(hi ? -c : c)&(L-1);
    F a[16];
#pragma unroll
    for(int j=0;j<16;j++) a[j]=__ldcs(input+kk*L+id+256*j);
    stripe_exchange<0,1,259,0>(a,tw,id,0,sm,batch+1);
    stripe_exchange<1,1,259,0>(a,tw,id,0,sm,batch+1);
    fft16(a);
#pragma unroll
    for(int j=0;j<16;j++) {
      unsigned b=id+256*j;
      unsigned row=hi?((-b-(c!=0))&(L-1)):b;
      scratch[(hi ? 512*L : 0)+paired_address(row,local)]=a[j];
    }
  }else {
    unsigned lane=TOP ? tid : tid-T;
    constexpr unsigned count=(NW*1024/B)*Q;
    constexpr unsigned rounds=(Parents160+count)/count;
    unsigned block=(offset/512)*(1024/B)+blockIdx.x;
    unsigned start=block*Q*(S==1?rounds:1)+lane;
#pragma unroll 1
    for(unsigned j=0;j<rounds;++j){
       unsigned id=start+j*(S==1?Q:count);
       if(id<=Parents160)queue_item(q,rr,lut,id);
    }
  }
}
// Full conjugate-column search, specialized to K=16. The calibration
// and the positive-power interval table are the existing X15 objects.
namespace chords {
constexpr unsigned COLS=2048,K=16,GROUPS=COLS/K;
constexpr unsigned PQ=COLS*L;
struct Pair { F low,high; };
static_assert(sizeof(Pair)==16 && sizeof(uchar2)==2);
static_assert(PQ*sizeof(uchar2)+GROUPS*L*2*sizeof(Pair)==32u*1024*1024,
              "Temporaries must fit the original compact-recovery region");

// Each original anchor and correction retains its X15 value. Only the
// integer correction bytes are reordered. Keep the lookup of the anchor
// in the initialized X15 predictor; never substitute a new approximation.
// Predictors are used solely as a reversible codebook. The postprocessing
// path consumes the bit-exact decoded FP32 values, with integer corrections
// computed against X13 and checked for every (column,row) before a trial.
DEV F predict_col(unsigned j){
  float a=__fmul_rn(float(j),float(M_PI/2)/(M/2));
  float b=__fadd_rn(float(M_PI/2)-a,-4.371138828673793e-8f);
  bool flip=j>M/4;
  float v=flip?fabsf(b):a;
  float t=v*v;
  float p=__fmaf_rn(1.f/362880.f,t,-1.f/5040.f);
  p=__fmaf_rn(p,t,1.f/120.f);
  p=__fmaf_rn(p,t,-1.f/6.f);
  float sn=__fmaf_rn(t*v,p,v);
  float q=__fmaf_rn(-1.f/3628800.f,t,1.f/40320.f);
  q=__fmaf_rn(q,t,-1.f/720.f);
  q=__fmaf_rn(q,t,1.f/24.f);
  q=__fmaf_rn(q,t,-.5f);
  float cs=__fmaf_rn(t,q,1.f);
  return {flip?sn:cs,-(flip?cs:sn)};
}

// Encode and verify an independent layout of the exact impulse corrections.
template<int Mode>
DEV F estimate(const F *phase,unsigned j) {
  if constexpr(Mode==0) return predict160<3>(phase,j);
  else return predict_col(j);
}
DEV unsigned plane_index(unsigned c,unsigned row){
  return (c-1)*L+(row&255)*16+(row>>8);
}
template<int Mode>
__global__ void calibrate(const F *phase,unsigned char *cols,unsigned *bad) {
  unsigned z=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned c=z/L+1,row=z%L,k=row*L+c,j=min(k,M-k);
  F w=estimate<Mode>(phase,j),target=decode160<3>(phase,j);
  unsigned a=__float_as_uint(target.x)-__float_as_uint(w.x)+8;
  unsigned b=__float_as_uint(target.y)-__float_as_uint(w.y)+8;
  if(a>15||b>15)atomicAdd(bad,1u);
  cols[plane_index(c,row)]=(a&15u)|(b<<4);
}
template<int Mode>
DEV F corrected(const F *phase,unsigned code,unsigned k){
  F w=estimate<Mode>(phase,min(k,M-k));
  w.x=__uint_as_float(__float_as_uint(w.x)+(code&15u)-8u);
  w.y=__uint_as_float(__float_as_uint(w.y)+((code>>4)&15u)-8u);
  if(k>M/2)w.x=-w.x;
  return w;
}
template<int Mode>
__global__ void verify_table(const F *phase,const unsigned char *cols,unsigned *bad){
  unsigned z=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned c=z/L+1,row=z%L,k=row*L+c,j=plane_index(c,row);
  auto word=__ldg(reinterpret_cast<const unsigned long long*>(cols+(j&~7u)));
  unsigned code=unsigned(word>>(8*(j&7u)));
  F w=corrected<Mode>(phase,code,k),t=decode160<3>(phase,k);
  if(__float_as_uint(t.x)!=__float_as_uint(w.x)||__float_as_uint(t.y)!=__float_as_uint(w.y))
     atomicAdd(bad,1u);
}
template<int Mode>
unsigned char *prepare(const F *phase){
  auto columns=alloc<unsigned char>(PQ);
  auto bad=alloc<unsigned>(2);
  CK(cudaMemset(bad,0,8));
  calibrate<Mode><<<PQ/256,256>>>(phase,columns,bad);
  verify_table<Mode><<<PQ/256,256>>>(phase,columns,bad+1);
  auto n=fft25::copy(bad,2);CK(cudaFree(bad));
  fprintf(stderr,"PHASE_COL mode=%d pairs=%u overflow=%u mismatch=%u\n",Mode,PQ,n[0],n[1]);
  if(n[0]||n[1])throw std::runtime_error("Column coefficient mismatch");
  return columns;
}
// Same operations as q_exact<19>, with the resulting byte returned for
// the coalesced two-byte store instead of an individual row-major store.
DEV unsigned char byte_value(F a,F b,float mean,float sigma,float *out,
                              unsigned i,const unsigned *lut,unsigned write_cutoff) {
  float p=fmaxf(norm2(a),.5f*norm2(diff(a,b)));
  constexpr unsigned bits=(1u<<19)-1u;
  unsigned x=__float_as_uint(p);
  unsigned entry=lut[x>>19];
  unsigned est=(entry>>24)+unsigned((entry&0xffffffu)<=(x&bits));
  unsigned val=est;
  if(est>=32 || write_cutoff==0){
    float v=(sqrtf(p)-mean)/sigma;
    if (est>=32) val=upper_byte(v);
    if(write_cutoff<256)out[i]=v;
  }
  return val;
}
DEV uchar2 transition(Pair prev,Pair cur,float *out,unsigned k,float mean,float sigma,
                      const unsigned *lut,unsigned cutoff){
  unsigned char low=byte_value(cur.low,prev.low,mean,sigma,out,k,lut,cutoff);
  unsigned char high=byte_value(prev.high,cur.high,mean,sigma,out,M-k+1,lut,cutoff);
  return make_uchar2(low,high);
}
template<int Coded,bool Full>
__global__ __launch_bounds__(256,2)
void border(const F *input,const F *tw,F *buf) {
  extern __shared__ F ex_c15[];
  unsigned t=threadIdx.x,c=(blockIdx.x-1)&4095;
  F a[16];
#pragma unroll
  for(int j=0;j<16;j++)a[j]=Plane16<Coded>::template get<Full>(input,c*L+t+256*j);
  exchange11<0,1,259,3>(a,tw,t,0,ex_c15);
  exchange11<1,1,259,3>(a,tw,t,0,ex_c15);
  fft16(a);
#pragma unroll
  for(int j=0;j<16;j++)buf[blockIdx.x*L+t+256*j]=a[j];
}
__global__ void close(const Pair *__restrict__ edges,const F *__restrict__ border,
                      const F *phase,uchar2 *q,unsigned char *upper,float *out,
                      float mean,float sigma,const unsigned *lut,unsigned cutoff) {
  unsigned z=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned group=z/L,r=z%L,c=group*K+1,k=r*L+c;
  Pair now=edges[(2*group)*L+r];
  if(group){
    Pair prev=edges[(2*group-1)*L+r];
    q[(c-1)*L+r]=transition(prev,now,out,k,mean,sigma,lut,cutoff);
  }else{
    unsigned m=(-r)&4095;
    F hi0;
    F lo0=powerpair(border[L+r],border[L+m],decode160<3>(phase,k-1),hi0,r==0);
    F left{0.f,0.f};
    if(r){
      F unused;
      left=powerpair(border[r-1],border[2*L+m],decode160<3>(phase,k-2),unused,false);
    }
    q_exact<19>(lo0,left,mean,sigma,upper,out,k-1,lut,cutoff);
    unsigned char qlo=byte_value(now.low,lo0,mean,sigma,out,k,lut,cutoff);
    unsigned char qhi=!r ? byte_value(hi0,now.high,mean,sigma,out,M,lut,cutoff) : 0;
    q[r]=make_uchar2(qlo,qhi);
  }
}
template<int Coded,bool Full>
__global__ __launch_bounds__(256,2)
void all_borders19(const F *input,const F *tw,F *buf) {
  extern __shared__ F ex_c15[];
  unsigned t=threadIdx.x,c=(blockIdx.x%3-1)&4095;
  input+=size_t(blockIdx.x/3)*M;
  F a[16];
#pragma unroll
  for(int j=0;j<16;j++)a[j]=Plane16<Coded>::template get<Full>(input,c*L+t+256*j);
  exchange11<0,1,259,3>(a,tw,t,0,ex_c15);
  exchange11<1,1,259,3>(a,tw,t,0,ex_c15);
  fft16(a);
#pragma unroll
  for(int j=0;j<16;j++)buf[blockIdx.x*L+t+256*j]=a[j];
}
template<int Style>
__global__ void close_clean19(const Pair *__restrict__ edges,const F *__restrict__ border,
                      const F *phase,uchar2 *q,unsigned char *upper,float *out,
                      float mean,float sigma,const unsigned *lut,unsigned cutoff,Requests req) {
  unsigned z=blockIdx.x*blockDim.x+threadIdx.x;
  // All consumers of the previous request have retired. Every address
  // has a single writer. The next consumer is in a different kernel.
  if constexpr(Style==1 || Style==2){
    if(z<130)req.pending[z]=0;
    if constexpr(Style==1){if(z<8192)req.rev[z]=0;}
    else {if(z<4096)req.rev[4096+z]=0;}
  }
  if constexpr(Style==3){
    if(z==0){*req.pending=0;*req.ncols=0;}
    if(z<8192)req.rev[z]=0;
  }
  if constexpr(Style==4){
    if(z>=GROUPS*L){
      unsigned j=z-GROUPS*L;
      if(j<130)req.pending[j]=0;
      req.rev[j]=0;
      return;
    }
  }
  unsigned group=z/L,r=z%L,c=group*K+1,k=r*L+c;
  Pair now=edges[(2*group)*L+r];
  if(group){
    Pair prev=edges[(2*group-1)*L+r];
    q[(c-1)*L+r]=transition(prev,now,out,k,mean,sigma,lut,cutoff);
  }else{
    unsigned m=(-r)&4095;
    F hi0;
    F lo0=powerpair(border[L+r],border[L+m],decode160<3>(phase,k-1),hi0,r==0);
    F left{0.f,0.f};
    if(r){
      F unused;
      left=powerpair(border[r-1],border[2*L+m],decode160<3>(phase,k-2),unused,false);
    }
    q_exact<19>(lo0,left,mean,sigma,upper,out,k-1,lut,cutoff);
    unsigned char qlo=byte_value(now.low,lo0,mean,sigma,out,k,lut,cutoff);
    unsigned char qhi=!r ? byte_value(hi0,now.high,mean,sigma,out,M,lut,cutoff) : 0;
    q[r]=make_uchar2(qlo,qhi);
  }
}
// Handle a slice of the previous template's exact q8 queue. Every active
// thread is also an FFT thread; this does not add new warps to the CTA.
template<unsigned MODE>
DEV void previous_bin(unsigned j,const unsigned char* old,Requests r,Pick160 picks){
  if constexpr(MODE==0) return;
  if(!old)return;
  constexpr unsigned threads=128*512;
  unsigned tid=threadIdx.x;
  unsigned lane=(blockIdx.x<<9)+tid;
  if constexpr(MODE==1||MODE==5||MODE==6) {
    unsigned i=lane+j*threads;
#pragma unroll 1
    for(;i<=Parents160;i+=16*threads)queue_item(old,r,picks,i);
  }else if constexpr(MODE==2){
    // Alternate the small and large batches, keeping whole CTAs together.
    unsigned step=(j*5u)&15;
    unsigned i=lane+step*threads;
    queue_item(old,r,picks,i);
    if(i+16*threads<=Parents160)queue_item(old,r,picks,i+16*threads);
  }else if constexpr(MODE==3||MODE==7){
    unsigned i=lane+j*threads;
    queue_item(old,r,picks,i);
    if((tid>>5)<6){
      unsigned z=tid+192*(blockIdx.x+128*j);
      if(z+16*threads<=Parents160)queue_item(old,r,picks,z+16*threads);
    }
  }else if constexpr(MODE==4||MODE==8){
    unsigned step=(j*5u)&15;
    // Each of the 2048 CTA steps receives 21 or 22 complete warp tasks.
    unsigned b=blockIdx.x+128*step;
    unsigned start=((b*43691u)>>11)<<5;
    unsigned end=(((b+1u)*43691u)>>11)<<5;
    unsigned t=start+tid;
    queue_item(old,r,picks,t);
    t+=512;
    if(t<end && t<=Parents160)queue_item(old,r,picks,t);
  }
}
// The first digit now reads aligned complete 32-lane rows, even when
// conjugate partners must land in the same warp after the last exchange.
// Side and ID are reinterpreted only at the two SM-local transposes.
template<int D,int STRIDE,int Variant>
DEV void mix_rows(F (&a)[16],const F *tw,F *sm,unsigned trialIdx,unsigned trialSide,unsigned id,unsigned side) {
  constexpr int A=Variant&3;
  constexpr int B=(Variant>>2)&3;
  unsigned tid=threadIdx.x;
  unsigned u=tid&255,v=tid>>8;
  if constexpr(A==1){u=trialIdx;v=trialSide;}
  if constexpr(A==2){u=id;v=side;}
  if constexpr(A==3){v=(tid>>4)&1;u=(tid>>5)*16+(tid&15);}
  unsigned first=trialIdx+trialSide*STRIDE*16;
  unsigned mid=u+v*STRIDE*16;
  fft16(a);
#pragma unroll
  for(int j=1;j<16;j++)a[j]=mul(a[j],tw[j*256+trialIdx]);
#pragma unroll
  for(int j=0;j<16;++j)sm[first+256*j]=a[j];
  __syncthreads();
#pragma unroll
  for(int j=0;j<16;++j)a[j]=sm[(u/16)*256+j*16+(u&15)+v*STRIDE*16];
  fft16(a);
#pragma unroll
  for(int j=1;j<16;j++)a[j]=mul(a[j],tw[4096+j*16+(u&15)]);
  __syncthreads();
#pragma unroll
  for(int j=0;j<16;++j) {
    unsigned base=(u&15)*STRIDE+j*16+u/16;
    unsigned loc=B==1?base*2+v:base+v*STRIDE*16;
    sm[loc]=a[j];
  }
  __syncthreads();
#pragma unroll
  for(int j=0;j<16;++j){
    unsigned base=j*STRIDE+id;
    unsigned loc=B==1?base*2+side:base+side*STRIDE*16;
    a[j]=sm[loc];
  }
}

template<int D,int ROT,unsigned GATE,int FORM,int Coded=0,bool Full=true>
__global__ __launch_bounds__(512,1)
void scan(const F *__restrict__ input,const F *__restrict__ tw,
          const F *__restrict__ phase,const unsigned char *__restrict__ codes,
          Pair *__restrict__ edges,uchar2 *__restrict__ q,float *out,
          float mean,float sigma,const unsigned *lut,unsigned cutoff,
          const unsigned char *old,Requests rr,Pick160 picks) {
  unsigned t=threadIdx.x,side=(t/D)&1,id=(t/(2*D))*D+t%D;
  unsigned idx=side?255-id:id;
  extern __shared__ F sm_conj15[];
  unsigned firstSide=(FORM&16)?(t>>5)&1:t>>8;
  unsigned firstId=(FORM&16)?(t>>6)*32+(t&31):t&255;
  if constexpr(FORM&8)if(firstSide)firstId=255-firstId;
  F old0[8],old1[8];
#pragma unroll 1
  for(unsigned j=0;j<K;j++){
    unsigned c=1+K*blockIdx.x+j,col=firstSide?L-c:c;
    F a[16];
    if constexpr(GATE==5)previous_bin<GATE>(j,old,rr,picks);
#pragma unroll
    for(int b=0;b<16;b++)a[b]=Plane16<Coded>::template get<Full>(input,col*L+firstId+256*b);
    if constexpr(GATE>=1&&GATE<=4)previous_bin<GATE>(j,old,rr,picks);
    if(j)__syncthreads();
    mix_rows<D,259,FORM>(a,tw,sm_conj15,firstId,firstSide,idx,side);
    fft16(a);
    const auto word=__ldg(reinterpret_cast<const unsigned long long*>(codes+(c-1)*L+id*16+side*8));
#pragma unroll
    for(int m=0;m<8;m++){
      unsigned row=id+256*(m+8*side),k=row*L+c;
      F sent=side?a[15-m]:a[m+8];
      F own=side?a[7-m]:a[m];
      F other={__shfl_xor_sync(0xffffffff,sent.x,D),__shfl_xor_sync(0xffffffff,sent.y,D)};
      Pair now;
      now.low=powerpair(side?other:own,side?own:other,corrected<ROT>(phase,unsigned(word>>(8*m)),k),now.high,false);
      if(j)q[(c-1)*L+row]=transition({old0[m],old1[m]},now,out,k,mean,sigma,lut,cutoff);
      if(!j||j==K-1)edges[(2*blockIdx.x+unsigned(j!=0))*L+row]=now;
      old0[m]=now.low;
      old1[m]=now.high;
    }
    if constexpr(GATE>=6)previous_bin<GATE>(j,old,rr,picks);
  }
}
// When called after trial 0, a separate warp group may scan the previous
// immutable q array while this trial's bytes are transposed. Only the
// transpose group uses the named barrier. The existing delayed tail consumes
// the old queue after the kernel and drains the final trial explicitly.
template<int Y,int Q,bool TOP>
__global__ void restore(const uchar2 *__restrict__ src,unsigned char *__restrict__ dst,
                        const unsigned char *old,Requests request,Pick160 picks) {
  constexpr int T=Y*32;
  __shared__ unsigned tile[32][33];
  unsigned t=threadIdx.x;
  if(TOP?t>=Q:t<T) {
    unsigned lane=TOP?t-Q:t;
    unsigned x=lane%32,y=lane/32;
    unsigned startR=32*(blockIdx.x%128),startC=32*(blockIdx.x/128);
#pragma unroll
    for(int j=0;j<32;j+=Y){
      uchar2 v=src[(startC+y+j)*L+startR+x];
      tile[y+j][x]=unsigned(v.x)|(unsigned(v.y)<<8);
    }
    if constexpr(Q) asm volatile("barrier.sync 1, %0;" :: "n"(T) : "memory");
    else __syncthreads();
#pragma unroll
    for(int j=0;j<32;j+=Y){
      unsigned r=startR+y+j,c=startC+x+1,k=r*L+c;
      unsigned v=tile[x][y+j];
      dst[k]=v&255;
      if(c!=1||!r)dst[M-k+1]=v>>8;
    }
  } else if constexpr(Q) {
    unsigned lane=TOP?t:t-T;
    for(unsigned id=blockIdx.x*Q+lane;id<=Parents160;id+=8192*Q)
      queue_item(old,request,picks,id);
  }
}
// Tile the two output ranges so every warp writes naturally aligned
// complete cache sectors, including both sides of the real FFT midpoint.
template<int P,int Perm>
DEV unsigned shared_slot(unsigned j){
  return Perm?(j%P)*33+(j/P):j;
}
template<int P,int Y,int Perm>
__global__ void align_q(const uchar2 *__restrict__ source,unsigned char *dest){
  constexpr unsigned W=32*P;
  __shared__ unsigned tile[33*P+1][33];
  unsigned x=threadIdx.x&31,y=threadIdx.x>>5;
  unsigned r0=(blockIdx.x&127u)*32,c0=(blockIdx.x>>7)*W;
  unsigned r=r0+x;
#pragma unroll
  for(unsigned j=y;j<W;j+=Y){
    uchar2 t=source[(c0+j)*L+r];
    tile[shared_slot<P,Perm>(j+1)][x]=unsigned(t.x)|(unsigned(t.y)<<8);
  }
  if(!y){
    unsigned char first=c0?source[(c0-1)*L+r].x:dest[r*L];
    tile[0][x]=first;
    if(!blockIdx.x&&!x)dest[M]=source[0].y;
  }
  if(y==1){
    unsigned char last=(c0+W<2048)?source[(c0+W)*L+r].y:source[2047*L+(4095-r)].x;
    tile[shared_slot<P,Perm>(W+1)][x]=unsigned(last)<<8;
  }
  __syncthreads();
#pragma unroll
  for(unsigned j=y;j<32;j+=Y){
    unsigned row=r0+j;
    unsigned k=row*L+c0+x*P;
    unsigned lo=0,hi=0;
#pragma unroll
    for(int i=0;i<P;++i){
      unsigned p=x*P+i;
      lo|=(tile[shared_slot<P,Perm>(p)][j]&255u)<<(8*i);
      hi|=(tile[shared_slot<P,Perm>(p+2)][j]>>8)<<(8*(P-1-i));
    }
    if constexpr(P==1){dest[k]=lo;dest[M-k-1]=hi;}
    if constexpr(P==2){
      reinterpret_cast<unsigned short*>(dest)[k/2]=lo;
      reinterpret_cast<unsigned short*>(dest)[(M-k-2)/2]=hi;
    }
    if constexpr(P==4){
      reinterpret_cast<unsigned*>(dest)[k/4]=lo;
      reinterpret_cast<unsigned*>(dest)[(M-k-4)/4]=hi;
    }
  }
}
template<int D,int ROT,unsigned GATE,int Q,int FORM,int Coded=0,bool Full=true,int Y=8,bool TOP=false,int PACK=0,int Map=0>
void execute(const F *input,const F *tw,const F *phase,const unsigned char *codes,
             F *space,Requests req,Pick160 picks,const unsigned *lut,float *out,
             unsigned char *upper,const unsigned char *old,float mean,float sigma,
             unsigned cutoff,cudaStream_t st) {
  auto q=reinterpret_cast<uchar2*>(space);
  auto edges=reinterpret_cast<Pair*>(space+PQ*sizeof(uchar2)/sizeof(F));
  border<Coded,Full><<<3,256,33152,st>>>(input,tw,req.freq);
  scan<D,ROT,GATE,FORM,Coded,Full><<<GROUPS,512,66304,st>>>(input,tw,phase,codes,edges,q,out,mean,sigma,lut,cutoff,old,req,picks);
  close<<<GROUPS*L/256,256,0,st>>>(edges,req.freq,phase,q,upper,out,mean,sigma,lut,cutoff);
  if (old && Q)
    restore<Y,Q,TOP><<<8192,Y*32+Q,0,st>>>(q,upper,old,req,picks);
  else {
    if constexpr(PACK==0)restore<Y,0,false><<<8192,Y*32,0,st>>>(q,upper,nullptr,req,picks);
    else align_q<PACK,Y,Map><<<8192/PACK,Y*32,0,st>>>(q,upper);
    if(!GATE && old)queue160<256><<<Parents160/256+1,256,0,st>>>(old,req,picks);
  }
}
// Row r stays with the same thread for all 16 columns in this CTA.
// The small row table holds only predictors of bits. Every decoded value
// must reproduce the calibrated coefficient exactly, including signed zero.
constexpr unsigned ColumnWords=PQ/sizeof(F);
DEV unsigned row_slot19(unsigned row) {
  return ((row>>8)&7u)*512u+2u*(row&255u)+(row>>11);
}
__global__ void anchors19(const F *phase,F *dest) {
  unsigned row=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned h=min(row,unsigned(L)-row);
  dest[row_slot19(row)]=phase[anchor_start+4*h];
}
template<int Model>
DEV F estimate19(F anchor,unsigned k){
  const unsigned j=min(k,M-k);
  const unsigned row=k>>12,h=min(row,unsigned(L)-row);
  float a=__fmul_rn(float(j),-2.f*float(M_PI)/N);
  float d=__fsub_rn(a,__fmul_rn(float(h),-2.f*float(M_PI)/N*L));
  F z={__fmaf_rn(-anchor.y,d,anchor.x),__fmaf_rn(anchor.x,d,anchor.y)};
  if constexpr(Model==2) {
    float v=__fmul_rn(__fmul_rn(-.5f,d),d);
    z.x=__fmaf_rn(v,anchor.x,z.x);
    z.y=__fmaf_rn(v,anchor.y,z.y);
  }
  z.x=fabsf(z.x);
  return z;
}
template<int Model>
DEV F exact_col19(F anchor,unsigned code,unsigned k) {
  F w=estimate19<Model>(anchor,k);
  w.x=__uint_as_float(__float_as_uint(w.x)+(code&15u)-8u);
  w.y=__uint_as_float(__float_as_uint(w.y)+((code>>4)&15u)-8u);
  if(k>M/2)w.x=-w.x;
  return w;
}
template<int Model,bool Verify>
__global__ void encode_col19(const F *phase,unsigned char *cols,unsigned *bad) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned c=i/L+1,row=i%L,k=row*L+c,at=plane_index(c,row);
  F z=(reinterpret_cast<const F*>(cols)+ColumnWords)[row_slot19(row)];
  if constexpr(!Verify) {
    F a=estimate19<Model>(z,k),b=decode160<3>(phase,min(k,M-k));
    unsigned x=__float_as_uint(b.x)-__float_as_uint(a.x)+8u;
    unsigned y=__float_as_uint(b.y)-__float_as_uint(a.y)+8u;
    if(x>15u || y>15u)atomicAdd(bad,1u);
    cols[at]=(x&15u)|(y<<4);
  } else {
    auto word=__ldg(reinterpret_cast<const unsigned long long*>(cols+(at&~7u)));
    F a=exact_col19<Model>(z,unsigned(word>>(8*(at&7u))),k),b=decode160<3>(phase,k);
    if(__float_as_uint(a.x)!=__float_as_uint(b.x) ||
       __float_as_uint(a.y)!=__float_as_uint(b.y))atomicAdd(bad+1,1u);
  }
}
template<int Model>
unsigned char *prepare_col19(const F *phase) {
  auto table=alloc<unsigned char>(PQ+L*sizeof(F));
  auto bad=alloc<unsigned>(2);
  CK(cudaMemset(bad,0,8));
  anchors19<<<16,256>>>(phase,reinterpret_cast<F*>(table)+ColumnWords);
  encode_col19<Model,false><<<PQ/256,256>>>(phase,table,bad);
  encode_col19<Model,true><<<PQ/256,256>>>(phase,table,bad);
  auto counts=fft25::copy(bad,2);
  CK(cudaFree(bad));
  fprintf(stderr,"COLUMN19 model=%d pairs=%u overflow=%u mismatch=%u\n",
          Model,PQ,counts[0],counts[1]);
  if(counts[0] || counts[1])throw std::runtime_error("Non-exact column coefficient");
  return table;
}

template<int D,int STRIDE,int Variant>
DEV void mix_column19(F (&a)[16],const F *tw,const F *lastTw,F *sm,unsigned trialIdx,unsigned trialSide,unsigned id,unsigned side) {
  constexpr int A=Variant&3;
  constexpr int B=(Variant>>2)&3;
  unsigned tid=threadIdx.x;
  unsigned u=tid&255,v=tid>>8;
  if constexpr(A==1){u=trialIdx;v=trialSide;}
  if constexpr(A==2){u=id;v=side;}
  if constexpr(A==3){v=(tid>>4)&1;u=(tid>>5)*16+(tid&15);}
  unsigned first=trialIdx+trialSide*STRIDE*16;
  fft16(a);
#pragma unroll
  for(int j=1;j<16;j++)a[j]=mul(a[j],tw[j*256+trialIdx]);
#pragma unroll
  for(int j=0;j<16;++j)sm[first+256*j]=a[j];
  __syncthreads();
#pragma unroll
  for(int j=0;j<16;++j)a[j]=sm[(u/16)*256+j*16+(u&15)+v*STRIDE*16];
  fft16(a);
#pragma unroll
  for(int j=1;j<16;j++)a[j]=mul(a[j],lastTw[j*16+(u&15)]);
  __syncthreads();
#pragma unroll
  for(int j=0;j<16;++j) {
    unsigned base=(u&15)*STRIDE+j*16+u/16;
    unsigned loc=B==1?base*2+v:base+v*STRIDE*16;
    sm[loc]=a[j];
  }
  __syncthreads();
#pragma unroll
  for(int j=0;j<16;++j){
    unsigned base=j*STRIDE+id;
    unsigned loc=B==1?base*2+side:base+side*STRIDE*16;
    a[j]=sm[loc];
  }
}

template<int Model,int Place,int Pitch,bool StageTw>
__global__ __launch_bounds__(512,1)
void scan_column19(const F *__restrict__ input,const F *__restrict__ tw,
          const F *__restrict__ phase,const unsigned char *__restrict__ codes,
          Pair *__restrict__ edges,uchar2 *__restrict__ q,float *out,
          float mean,float sigma,const unsigned *lut,unsigned cutoff,
          const unsigned char *old,Requests rr,Pick160 picks) {
  constexpr int D=1,FORM=22,Coded=2;
  constexpr bool Full=false;
  unsigned t=threadIdx.x,side=(t/D)&1,id=(t/(2*D))*D+t%D;
  unsigned idx=side?255-id:id;
  extern __shared__ float4 columns19[];
  F *sm_conj15=reinterpret_cast<F*>(columns19);
  F *sharedBase=sm_conj15+Pitch*32;
  F *lastTw=sharedBase+((Place==1 || Place==3)?4096:0);
  const F *seed=reinterpret_cast<const F*>(codes)+ColumnWords;
  F reg[8];
  if constexpr(Place==1 || Place==2) {
#pragma unroll
    for(int m=0;m<8;m++){
      if constexpr(Place==1)sharedBase[m*512+t]=seed[m*512+t];
      else reg[m]=seed[m*512+t];
    }
  } else if constexpr(Place==3){
#pragma unroll
    for(int m=0;m<4;m++){
      unsigned z=2*t+m*1024;
      unsigned ad=unsigned(__cvta_generic_to_shared(sharedBase+z));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                   "r"(ad),"l"(seed+z):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
  }
  if constexpr(StageTw)if(t<256)lastTw[t]=tw[4096+t];
  unsigned firstSide=(FORM&16)?(t>>5)&1:t>>8;
  unsigned firstId=(FORM&16)?(t>>6)*32+(t&31):t&255;
  if constexpr(FORM&8)if(firstSide)firstId=255-firstId;
  F old0[8],old1[8];
#pragma unroll 1
  for(unsigned j=0;j<K;j++){
    unsigned c=1+K*blockIdx.x+j,col=firstSide?L-c:c;
    F a[16];
#pragma unroll
    for(int b=0;b<16;b++)a[b]=Plane16<Coded>::template get<Full>(input,col*L+firstId+256*b);
    if constexpr(Place==3)if(!j)asm volatile("cp.async.wait_group 0;":::"memory");
    if(j||StageTw||Place==1||Place==3)__syncthreads();
    mix_column19<D,Pitch,FORM>(a,tw,StageTw?lastTw:tw+4096,sm_conj15,firstId,firstSide,idx,side);
    fft16(a);
    const auto word=__ldg(reinterpret_cast<const unsigned long long*>(codes+(c-1)*L+id*16+side*8));
#pragma unroll
    for(int m=0;m<8;m++){
      unsigned row=id+256*(m+8*side),k=row*L+c;
      F sent=side?a[15-m]:a[m+8];
      F own=side?a[7-m]:a[m];
      F other={__shfl_xor_sync(0xffffffff,sent.x,D),__shfl_xor_sync(0xffffffff,sent.y,D)};
      F factor;
      if constexpr(!Model)factor=corrected<1>(phase,unsigned(word>>(8*m)),k);
      else {
        F z;
        if constexpr(Place==0) z=__ldg(seed+m*512+t);
        if constexpr(Place==1||Place==3) z=sharedBase[m*512+t];
        if constexpr(Place==2) z=reg[m];
        factor=exact_col19<Model>(z,unsigned(word>>(8*m)),k);
      }
      Pair now;
      now.low=powerpair(side?other:own,side?own:other,factor,now.high,false);
      if(j)q[(c-1)*L+row]=transition({old0[m],old1[m]},now,out,k,mean,sigma,lut,cutoff);
      if(!j||j==K-1)edges[(2*blockIdx.x+unsigned(j!=0))*L+row]=now;
      old0[m]=now.low;
      old1[m]=now.high;
    }
  }
}
// An envelope-only equivalent of close_clean19<1> + align_q. The
// inputs of a group boundary are held in edges until this grid retires.
// No FP32 power destination is touched (the envelope cutoff is 256).
template<int P,int Y,int Perm,int Order>
__global__ void edge_aligned19(const Pair *__restrict__ edges,
       const F *__restrict__ border,const F *phase,const uchar2 *__restrict__ source,
       unsigned char *dest,float mean,float sigma,const unsigned *lut,Requests req) {
  constexpr unsigned W=32*P;
  static_assert(W%K==0 && (P==1 || P==2 || P==4));
  __shared__ unsigned tile[33*P+1][33];
  unsigned x=threadIdx.x&31,y=threadIdx.x>>5;
  unsigned r0=(blockIdx.x&127u)*32,c0=(blockIdx.x>>7)*W;
  unsigned r=r0+x;
  unsigned z=blockIdx.x*blockDim.x+threadIdx.x;
  if(z<130)req.pending[z]=0;
  if(z<8192)req.rev[z]=0;
  // Every column except the first of each group was filled by scan.
  if constexpr(Order!=2) {
#pragma unroll
    for(unsigned j=y;j<W;j+=Y){
      if(j%K){
        uchar2 v=source[(c0+j)*L+r];
        tile[shared_slot<P,Perm>(j+1)][x]=unsigned(v.x)|(unsigned(v.y)<<8);
      }
    }
  } else {
#pragma unroll
    for(unsigned i=y;i<W-W/K;i+=Y){
      unsigned j=1+i+i/(K-1);
      uchar2 v=source[(c0+j)*L+r];
      tile[shared_slot<P,Perm>(j+1)][x]=unsigned(v.x)|(unsigned(v.y)<<8);
    }
  }
  if(!y && c0)tile[0][x]=source[(c0-1)*L+r].x;
  if(y==1) {
    // The high-side halo coincides with the start of the next group.
    // Only its upper component is needed. The final tile wraps to the
    // low component of the reflected row at the real FFT midpoint.
    unsigned col=c0+W;
    unsigned last;
    if(col==2048)last=source[2047*L+(4095-r)].x;
    else {
      unsigned g=col/K;
      F prev=edges[(2*g-1)*L+r].high,now=edges[(2*g)*L+r].high;
      last=byte_value(prev,now,mean,sigma,nullptr,M-r*L-col,lut,256u);
    }
    tile[shared_slot<P,Perm>(W+1)][x]=last<<8;
  }
#pragma unroll
  for(unsigned i=y;i<W/K;i+=Y) {
    unsigned pos=(Order==1?W/K-1-i:i)*K;
    unsigned g=(c0+pos)/K,k=r*L+c0+pos+1;
    Pair now=edges[2*g*L+r];
    uchar2 v;
    if(g) {
      Pair prev=edges[(2*g-1)*L+r];
      v=transition(prev,now,nullptr,k,mean,sigma,lut,256u);
    } else {
      unsigned mirror=(-r)&4095;
      F hi0;
      F lo0=powerpair(border[L+r],border[L+mirror],decode160<3>(phase,k-1),hi0,!r);
      F left{0.f,0.f};
      if(r) {
        F dummy;
        left=powerpair(border[r-1],border[2*L+mirror],decode160<3>(phase,k-2),dummy,false);
      }
      tile[0][x]=byte_value(lo0,left,mean,sigma,nullptr,k-1,lut,256u);
      v.x=byte_value(now.low,lo0,mean,sigma,nullptr,k,lut,256u);
      v.y=0;
      if(!r)dest[M]=byte_value(hi0,now.high,mean,sigma,nullptr,M,lut,256u);
    }
    tile[shared_slot<P,Perm>(pos+1)][x]=unsigned(v.x)|(unsigned(v.y)<<8);
  }
  __syncthreads();
#pragma unroll
  for(unsigned j=y;j<32;j+=Y){
    unsigned row=r0+j;
    unsigned k=row*L+c0+x*P;
    unsigned lo=0,hi=0;
#pragma unroll
    for(int i=0;i<P;++i){
      unsigned p=x*P+i;
      lo|=(tile[shared_slot<P,Perm>(p)][j]&255u)<<(8*i);
      hi|=(tile[shared_slot<P,Perm>(p+2)][j]>>8)<<(8*(P-1-i));
    }
    if constexpr(P==1){dest[k]=lo;dest[M-k-1]=hi;}
    if constexpr(P==2){
      reinterpret_cast<unsigned short*>(dest)[k/2]=lo;
      reinterpret_cast<unsigned short*>(dest)[(M-k-2)/2]=hi;
    }
    if constexpr(P==4){
      reinterpret_cast<unsigned*>(dest)[k/4]=lo;
      reinterpret_cast<unsigned*>(dest)[(M-k-4)/4]=hi;
    }
  }
}

} // namespace chords


// Keep the real upper and the envelope separately in the validation build.
// We require every one of M+1 bounds to dominate its exact counterpart.
__global__ void certify_envelope(const unsigned char *envelope,
                    const unsigned char *actual,unsigned long long *bad) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<=M && envelope[i]<actual[i]) atomicAdd(bad,1ULL);
}
// Each slot owns enough IDs for every bin, both row maps and a full
// column list. Only descriptors are carried across templates, never q8.
constexpr unsigned RT19_WORDS=2+128+4096+M+1+2*L;
struct RT19 {
  unsigned *primary,*more;
  F *compact,*freq;
  const float *oracle;
  const float *last;
  unsigned batch,base;
  __host__ __device__ Requests slot(unsigned j) const {
    unsigned *p=j?more+(j-1)*RT19_WORDS:primary;
    return Requests{p,p+1,p+2,p+130,p+4226,p+4226+M+1,compact,freq};
  }
};
template<int Capacity>struct RT19Storage {
  static_assert(Capacity==1 || Capacity==2 || Capacity==4 || Capacity==8);
  unsigned *more=Capacity==1?nullptr:alloc<unsigned>(size_t(Capacity-1)*RT19_WORDS);
  // A distinct global column pool leaves the precomputed 24 border
  // columns in rr.freq untouched. For a singleton, original storage is safe.
  F *pool=Capacity==1?nullptr:alloc<F>(size_t(Capacity)*M);
  ~RT19Storage(){if(more)cudaFree(more);if(pool)cudaFree(pool);}
};
// Only call this kernel with keep=256. q is still needed for the exact
// integer prefix decision, but its value can never authorize a power load.
template<int Merge>
__global__ void expand_rt19(const unsigned char *__restrict__ q,Found25 f,Requests r) {
  unsigned lane=threadIdx.x&15;
  unsigned mask=(threadIdx.x&16)?0xffff0000u:0xffffu;
  for(unsigned u=(blockDim.x*blockIdx.x+threadIdx.x)/16;u<*r.pending;u+=blockDim.x*gridDim.x/16){
    unsigned x=__shfl_sync(mask,lane?0u:r.ids[u],0,16);
    unsigned a=sparse_index(x,lane),acc=q[a];
#pragma unroll
    for(int s=1;s<16;s*=2){
      unsigned left=__shfl_up_sync(mask,acc,s,16);
      if(lane>=s)acc+=left;
    }
    unsigned n=lane+1,l=31-__clz(n);
    unsigned cutoff=l==4?240:l==3?147:l==2?92:l?60:39;
    bool pass=!(n&lane)&&acc>=cutoff&&int(x)>=f.r.begin[l]&&int(x)<f.r.end[l];
    unsigned votes=__ballot_sync(mask,pass);
    unsigned need=32-__clz((votes>>((threadIdx.x&16)?16:0))&65535u);
    if(!lane)r.ids[u]=(x<<5)|need;
    unsigned active=__ballot_sync(mask,lane<need);
    if(lane>=need)continue;
    const unsigned phys=threadIdx.x&31;
    if constexpr(Merge==1) {
      // Congruence modulo 256 rows preserves the four column numbers
      // and all four row-mask positions, even when a is on a boundary.
      unsigned group=__match_any_sync(active,a&0xfffffu);
      if(phys!=unsigned(__ffs(group)-1))continue;
    }
    unsigned v[4]={a,0u-a,a-1,1u-a};
#pragma unroll
    for(unsigned k=0;k<4;++k) {
      unsigned col=v[k]&4095;
      unsigned row=(v[k]>>15)&31;
      if constexpr(Merge==2) {
        unsigned group=__match_any_sync(active,col|(row<<12));
        if(phys!=unsigned(__ffs(group)-1))continue;
      }
      unsigned old=atomicOr(r.rev+L+col,1u<<row);
      if(!old)r.cols[atomicAdd(r.ncols,1u)]=col;
    }
  }
}
// Prefix boundaries are immutable for the whole launch. Concatenating
// requests across slots makes even a nearly empty template share the tail
// of the launch with a busier one. Duplicate columns never cross templates.
template<int Batch,int Store>
__global__ __launch_bounds__(256,2) void recover_rt19(
     const F *__restrict__ src,const F *tw,RT19 batch) {
  extern __shared__ F sm_rt19[];
  const unsigned id=threadIdx.x;
  unsigned end[Batch],total=0;
#pragma unroll
  for(int j=0;j<Batch;++j)end[j]=(total+=*batch.slot(j).ncols);
  for(unsigned g=blockIdx.x;g<total;g+=gridDim.x){
    unsigned owner=0,start=0;
#pragma unroll
    for(int j=0;j<Batch-1;++j) {
      if(g>=end[j]){owner=j+1;start=end[j];}
    }
    auto r=batch.slot(owner);
    unsigned c=r.cols[g-start];
    if(!id)r.rev[c]=g;
    const F *origin=src+size_t(owner)*M;
    F a[16];
#pragma unroll
    for(int j=0;j<16;++j) a[j]=Plane16<2>::template get<true>(origin,c*L+id+256*j);
    exchange11<0,1,259,0>(a,tw,id,0,sm_rt19);
    exchange11<1,1,259,0>(a,tw,id,0,sm_rt19);
    unsigned hdr=r.rev[L+c];
    if((hdr>>(id/8))&1){
      fft16(a);
      F *dst=(g<1024?batch.compact:batch.freq)+g*L;
#pragma unroll
      for(int j=0;j<16;++j) {
        if constexpr(Store==0)dst[id+256*j]=a[j];
        if constexpr(Store==1)dst[(id/8)*128+j*8+(id%8)]=a[j];
        if constexpr(Store==2)dst[(id/32)*512+j*32+(id%32)]=a[j];
      }
    }
    if(g+gridDim.x<total)__syncthreads();
  }
}
template<int Store>
DEV F read_rt19(Requests r,unsigned index) {
  unsigned c=r.rev[index&4095],row=index>>12;
  unsigned offset=row;
  if constexpr(Store==1)offset=((row&255)/8)*128+(row>>8)*8+(row%8);
  if constexpr(Store==2)offset=((row&255)/32)*512+(row>>8)*32+(row%32);
  return (c<1024?r.compact:r.freq)[c*L+offset];
}
template<int Store>
DEV F pair_rt19(Requests req,const F *table,unsigned j,bool upper) {
  F a=read_rt19<Store>(req,j),b=read_rt19<Store>(req,(M-j)&(M-1)),hi;
  F lo=powerpair(a,b,code_tw(table,j),hi,j==0);
  return upper?hi:lo;
}
template<int Store>
DEV float value_rt19(Requests req,const F *table,unsigned i,float mean,float sigma){
  if constexpr(Store==0)return sparse_power(req,table,i,mean,sigma);
  bool hi=(i&(L-1))>2048 || i==M;
  unsigned j=hi?M-i:i;
  F now=pair_rt19<Store>(req,table,j,hi);
  F prev=i?pair_rt19<Store>(req,table,hi?j+1:j-1,hi):F{0.f,0.f};
  return normp(now,prev,mean,sigma);
}
// All actual terms are recomputed from both exact planes. Neither q nor
// a power slot is read for scoring. The last two pointers below are only
// non-null during the diagnostic or independent audit.
template<int Batch,int Store,int Emit>
__global__ void emit_rt19(RT19 batch,const F *table,float mean,float sigma,
                           Found25 hits,const unsigned *pos,
                           unsigned long long *mismatches) {
  const unsigned lane=threadIdx.x&15;
  const unsigned mask=(threadIdx.x&16)?0xffff0000u:0xffffu;
  const unsigned slot=blockIdx.x%Batch,trial=batch.base+slot;
  auto r=batch.slot(slot);
  for(unsigned u=(blockDim.x*(blockIdx.x/Batch)+threadIdx.x)/16;u<*r.pending;
      u+=blockDim.x*(gridDim.x/Batch)/16){
    unsigned key=r.ids[u],x=key>>5,terms=key&31;
    if(!terms)continue;
    unsigned i=sparse_index(x,lane);
    float val=0.f;
    if(lane<terms){
      val=value_rt19<Store>(r,table,i,mean,sigma);
      if(mismatches) {
        auto truth=(slot==Batch-1 && batch.last)?batch.last:batch.oracle+size_t(trial)*(M+1);
        if(__float_as_uint(truth[i])!=__float_as_uint(val))atomicAdd(mismatches,1ULL);
      }
    }
    float sum=0;
#pragma unroll
    for(unsigned j=0;j<16;++j){
      float next=__shfl_sync(mask,val,j,16);
      if constexpr(Emit) sum=j==0?next:__fadd_rn(sum,next);
      if(!lane && j<terms){
        if constexpr(!Emit)sum=j==0?next:__fadd_rn(sum,next);
        if(j==0)hits.add(trial+*pos,0,x,sum);
        if(j==1)hits.add(trial+*pos,1,x,sum*0.7071067811865475f);
        if(j==3)hits.add(trial+*pos,2,x,sum*0.5f);
        if(j==7)hits.add(trial+*pos,3,x,sum*0.35355339059327373f);
        if(j==15)hits.add(trial+*pos,4,x,sum*0.25f);
      }
    }
  }
}

struct Run25 {
#ifdef FFT25_AUDIT
  unsigned char *trueQ=alloc<unsigned char>(M+1);
  unsigned *trueLUT=alloc<unsigned>(8192);
  unsigned long long *under=alloc<unsigned long long>(1);
#endif
  Gather160 tbl160;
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
  // Alternating slots keep the last template live until its sparse
  // work queue, recomputations and exact FP32 sums have completed.
  float *altP=alloc<float>(M+1);unsigned char *altQ=alloc<unsigned char>(M+1);
  // One bounded request per output bin, at most 4096 unique input
  // columns, and two 4096-element arrays (reverse map and row mask).
  unsigned *tags = alloc<unsigned>(2+128+4096+M+1+2*L);
  Requests rr{tags,tags+1,tags+2,tags+130,tags+4226,tags+4226+M+1,nullptr,alloc<F>(M)};
  unsigned *qlut=alloc<unsigned>(1u<<(32-19));
  F *predictor=nullptr;
  bool allowed = true;
  unsigned char *col1=nullptr;
  unsigned char *anchor19_1=nullptr;
  RT19Storage<8> rt19;
  Run25() {
    Ref ref;
    Factors f(ref);
    if(!prepare160<3>(predictor,f.post))
      throw std::runtime_error("Lossless phase mapping not available");
    CK(cudaMemset(invalid,0,4));
    verify_unitary<<<M/512+1,256>>>(f.tw,f.post,invalid);
    if(copy(invalid,1)[0])throw std::runtime_error("Gain bound not met");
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
    CK(cudaFuncSetAttribute(orbit_next<64,8,32,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    CK(cudaFuncSetAttribute(conjoint160<64,32,0,0,1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    col1=chords::prepare<1>(predictor);
    CK(cudaFuncSetAttribute(chords::scan<1,1,0,22>,cudaFuncAttributeMaxDynamicSharedMemorySize,66304));
    CK(cudaFuncSetAttribute(orbit_next<64,8,32,true,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    CK(cudaFuncSetAttribute(orbit_next<128,8,32,true,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    CK(cudaFuncSetAttribute(conjoint160<64,32,0,0,1,1,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    CK(cudaFuncSetAttribute(chords::scan<1,1,0,22,2,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,66304));
    CK(cudaFuncSetAttribute(chords::scan<1,1,0,22,2,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,66304));
    CK(cudaFuncSetAttribute(conjoint160<64,32,0,0,1,1,2,1,3,0>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
    anchor19_1=chords::prepare_col19<1>(predictor);
    CK(cudaFuncSetAttribute(chords::scan_column19<1,1,259,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,101120));
    stream.persist(space, L * 1536 * 8, 1);
    CK(cudaFuncSetAttribute(
        second<4, 512, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632));
  }
  ~Run25() {
    for (auto p : {t.tw, t.inc, t.twiddle, space, middle})
      cudaFree(p);
    cudaFree(altP);cudaFree(altQ);
#ifdef FFT25_AUDIT
    cudaFree(trueQ);cudaFree(trueLUT);cudaFree(under);
#endif
    cudaFree(anchor19_1);
    cudaFree(tags);cudaFree(rr.freq);
    cudaFree(qlut);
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
    cudaFree(col1);
    cudaFree(predictor);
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
  if(!(sigma>0.f)||!std::isfinite(sigma)||!std::isfinite(mean))return false;
  // The two-panel path supplies only upper bounds to the selector.
  // No approximate score may be emitted. The dense call reads original values.
  bool envelope=use_screen;
  const float lower=envelope?std::nextafter(mean-1700000.f,-INFINITY):mean;
  if(!std::isfinite(lower)||double(lower)>double(mean)-(envelope?1700000.:0.))return false;
  make_q<19><<<32,256,0,st>>>(b.qlut,lower,sigma);
#ifdef FFT25_AUDIT
  if(!envelope)throw std::runtime_error("Audit requires active envelope path");
  make_q<19><<<32,256,0,st>>>(b.trueLUT,mean,sigma);
  CK(cudaMemsetAsync(b.under,0,8,st));
#endif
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
  if(envelope){
  if (direct) {
    for (int c=0;c<L;c+=128) {
      orbit_direct<128,8,0,32><<<1024,256,0,st>>>(b.x+PAD,b.space,b.bank,b.t.tw,dt,1./dt,c,b.position);
      orbit_next<128,8,32,true,2><<<512,512,65536,st>>>(b.space,b.middle,b.t.tw,b.t.twiddle,b.t.inc,c,b.invalid);
    }
  } else {

  pair160<64,32,0,0,1,1,2,1,3,0>(b.x+PAD,b.middle,b.space,b.t,st,b.position,b.invalid);

  }
  }else{
  if (direct) {
    for (int c=0;c<L;c+=128) {
      orbit_direct<128,8,0,32><<<1024,256,0,st>>>(b.x+PAD,b.space,b.bank,b.t.tw,dt,1./dt,c,b.position);
      orbit_next<128,8,32,true><<<512,512,65536,st>>>(b.space,b.middle,b.t.tw,b.t.twiddle,b.t.inc,c);
    }
  } else {

  pair160<64,32,0,0,1,1>(b.x+PAD,b.middle,b.space,b.t,st,b.position);

  }
  }
  if(envelope)chords::all_borders19<2,false><<<24,256,33152,st>>>(b.middle,b.t.tw,b.rr.freq);
  for (int i = 0; i < Depth; i++) {
    constexpr bool delayed=false;
    auto power=delayed && (i&1)? b.altP:b.power;
    auto upper=use_screen?(delayed && (i&1)?b.altQ:b.upper):nullptr;
    auto oldP=(i&1)? b.power:b.altP;
    auto oldQ=(i&1)? b.upper:b.altQ;
    if(delayed && i)CK(cudaMemsetAsync(b.tags,0,sizeof(unsigned)*130,st));
    unsigned cutoff=envelope?256:32;bool compact=1;
    bool use_sparse=upper && cutoff;
    // Current queue and row metadata remain valid until the entire
    // batch has been recovered. FFT and q8 buffers retain single ownership.
    constexpr unsigned batch_n=8;
    unsigned local19=unsigned(i)%batch_n;
    RT19 work19{b.tags,b.rt19.more,b.space,batch_n==1?b.rr.freq:b.rt19.pool,
                  nullptr,nullptr,batch_n,unsigned(i)-local19};
    Requests slot19=work19.slot(local19);
#ifdef FFT25_AUDIT
    // Earlier exact planes were already captured. The current template's
    // exact shadow is still in power until the snapshot just below this tail.
    work19.oracle=verified_planes;
    work19.last=power;
#endif

    if(use_sparse){
      {
        auto src=b.middle+i*M; auto q=reinterpret_cast<uchar2*>(b.space);
        auto edges=reinterpret_cast<chords::Pair*>(b.space+chords::PQ*sizeof(uchar2)/sizeof(F));
        chords::scan_column19<1,1,259,1><<<chords::GROUPS,512,101120,st>>>(src,b.t.tw,b.predictor,b.anchor19_1,edges,q,power,lower,sigma,b.qlut,256u,nullptr,b.rr,b.tbl160);
        chords::edge_aligned19<4,16,1,1><<<2048,512,0,st>>>(
            edges,b.rr.freq+3*L*i,b.predictor,q,upper,lower,sigma,b.qlut,slot19);
      }
#ifdef FFT25_AUDIT
      // A second independent pass through every stored bit verifies the
      // true scores. Suppress queue writes in this shadow pass. The real
      // request queue still uses the first pass and cutoff 256.
      chords::execute<1,1,0,0,22,2,true>(b.middle+i*M,b.t.tw,b.predictor,b.col1,
           b.space,b.rr,b.tbl160,b.trueLUT,power,b.trueQ,nullptr,
           mean,sigma,0u,st);
      certify_envelope<<<M/256+1,256,0,st>>>(upper,b.trueQ,b.under);
#endif
    } else {
    constexpr unsigned group = 4;
    // One 32 MiB bulk transform, followed by 512 KiB per halo.
    static_assert(Depth % group == 0 && 2 * 512 + group * 16 <= 1536);
    const unsigned halo_slot = i % group;
    if (!halo_slot)
      second<4, 512, 4><<<4 * group, 1024, 69632, st>>>(b.middle + i * M,
                                                        b.space, b.t.tw, 0);
    for (unsigned off = 0; off < 2048; off += 512) {
      interior11<1, 259, 4, 2, 3, true>
          <<<1024, 256, 33152, st>>>(b.middle + i * M, b.space, b.t.tw, off);
      four_rows11<64, 0, false, 4, true><<<8192, 288, 0, st>>>(
          b.space, (F *)b.codes, power, off, mean, sigma, upper, halo_slot);
    }
    }
    auto tail = st;
    if (use_sparse) {
      if (delayed && i) {
        auto request=b.rr;
        if(compact)request.compact=b.space;
      CK(cudaMemsetAsync(request.rev,0,sizeof(unsigned)*8192,tail));
      expand160<2><<<128,64,0,tail>>>(oldQ,b.hits,request,cutoff);
      recover_fft<2,2><<<256,256,33152,tail>>>(b.middle+(i-1)*M,b.t.tw,request);
      emit160<<<128,64,0,tail>>>(request,oldP,oldQ,(F*)b.codes,mean,sigma,b.hits,i-1,b.position,cutoff,nullptr);
      }
      {
      auto request=slot19;
      qpack19<0,256,1,1,0><<<Parents160/256+1,256,0,tail>>>(upper,request,b.tbl160,b.tbl160.qp_region);
#ifdef FFT25_AUDIT
      auto *retire_errors19=recon_errors;
#else
      unsigned long long *retire_errors19=nullptr;
#endif
        expand_rt19<0><<<128,64,0,tail>>>(upper,b.hits,request);
        if(local19==7){
          recover_rt19<8,1><<<256,256,33152,tail>>>(b.middle+size_t(work19.base)*M,b.t.tw,work19);
          emit_rt19<8,1,0><<<128,64,0,tail>>>(work19,(F*)b.codes,mean,sigma,b.hits,b.position,retire_errors19);
        }
      }
    } else
      peaks25<<<M/256+1,256,0,tail>>>(power,b.hits,i,b.position,nullptr);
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
  if(envelope && copy(b.invalid,1)[0]){
    fprintf(stderr,"Outside lossless panel domain, discard provisional results\n");
    return false;
  }
#ifdef FFT25_AUDIT
  auto understated=copy(b.under,1)[0];
  fprintf(stderr,"envelope_bins=%zu underestimates=%llu\n",
      orbits.size()*size_t(M+1),understated);
  if(understated)throw std::runtime_error("Envelope was below an exact bound");
#endif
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

