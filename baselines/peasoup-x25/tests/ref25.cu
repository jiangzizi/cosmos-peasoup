// Standalone validation build: process a DM using both paths, comparing
// all power bins directly against cuFFT and all raw peaks against FP32.
#define FFT25_AUDIT
#define search25 fast_search25
#include "ref25.instrument.cuh"
#undef search25
#include <iostream>
namespace fft25 {
__global__ void audit_resample(const float *x, float *q, Orb o, double dt,
                               double inv) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long src =
      __double2ull_rn(i + (o.a * sin(o.n * (i * dt) - o.p) * inv - o.z));
  q[i] = src < N ? x[src] : 0.f;
}
__global__ void audit_compare(const F *ref, const float *actual,
                              const unsigned char *upper, unsigned long long *mismatch, float mean,
                              float sigma) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > M)
    return;
  float p = normp(ref[i], i == 0 ? F{0, 0} : ref[i - 1], mean, sigma);
  if (__float_as_uint(p) != __float_as_uint(actual[i]))
    atomicAdd(mismatch, 1ULL);
  unsigned char q=p<=-1.75f ? 0 : p>=62.f ? 255 : __float2int_ru(p*4.f)+7;
  if(q!=upper[i]) atomicAdd(mismatch+1,1ULL);
}
__global__ void reference_power(const F *ref, float *power, float mean,
                                float sigma) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= M)
    power[i] = normp(ref[i], i ? ref[i - 1] : F{0, 0}, mean, sigma);
}
// Collect unscreened peaks from the same independent cuFFT outputs
// used for the bit comparison, on a separate buffer from the graph.
static thread_local Found25 truth;
static thread_local float *ref_power;
static thread_local unsigned checked;
static thread_local Ref *reference = nullptr;
static thread_local unsigned long long *errors = nullptr;
void compare_planes(cudaStream_t st, const float *x, const Orb *sorted,
                    double dt, float mean, float sigma) {
  auto &ref = *reference;
  truth.r = audit_instance->hits.r;
  CK(cufftSetStream(ref.p, st));
  for (int i = 0; i < Depth; ++i) {
    audit_resample<<<N / 256, 256, 0, st>>>(x, (float *)ref.x, sorted[i], dt,
                                            1. / dt);
    CK(cufftExecR2C(ref.p, (float *)ref.x, ref.a));
    reference_power<<<M / 256 + 1, 256, 0, st>>>(ref.a, ref_power, mean, sigma);
    peaks25<<<M / 256 + 1, 256, 0, st>>>(ref_power, truth, checked++, nullptr,
                                         nullptr);
    audit_compare<<<M / 256 + 1, 256, 0, st>>>(
        ref.a, verified_planes + size_t(i) * (M + 1),verified_upper+size_t(i)*(M+1),errors,mean,sigma);
  }
}
void audit(const float *x, double dt, float mean, float sigma,
           const std::vector<Trial25> &trials, Ranges25 range,
           const std::vector<Peak25> &records) {
  Ref &ref = *reference;
  auto &b = *audit_instance;
  auto st = b.stream.st;
  CK(cufftSetStream(ref.p, st));
  std::vector<Orb> bank;
  for (auto o : trials)
    bank.push_back({o.n, o.a, o.p, -o.a * sin(o.p) * (1. / dt)});
  auto order = reorder25(bank, dt, Depth);
  if (checked != trials.size())
    throw std::runtime_error("Incomplete audit");
  CK(cudaStreamSynchronize(st));
  CK(cudaGraphExecDestroy(ref.exec));
  CK(cudaGraphDestroy(ref.graph));
  CK(cufftDestroy(ref.p));
  CK(cudaStreamDestroy(ref.stream));
  for (auto p : {ref.x, ref.a, ref.b})
    CK(cudaFree(p));
  const auto count = copy(truth.count, 1)[0];
  if (count > QMAX || count != records.size() || copy(b.invalid, 1)[0])
    throw std::runtime_error("Raw count or indexing mismatch");
  auto q = copy(truth.peaks, count);
  for (auto &hit : q)
    hit.trial = order.at(hit.trial);
  CK(cudaFree(truth.peaks));
  CK(cudaFree(truth.count));
  CK(cudaFree(ref_power));
  std::sort(q.begin(), q.end(), [](auto u, auto v) {
    return tie(u.trial, u.fold, u.bin) < tie(v.trial, v.fold, v.bin);
  });
  const auto counts=copy(errors,2);
  const auto failed=counts[0];
  const auto recompute=copy(recon_errors,1)[0];
  std::cerr<<"upper_bins="<<trials.size()*(M+1ULL)<<" upper_errors="<<counts[1]<<" recompute_errors="<<recompute<<std::endl;
  CK(cudaFree(errors));
  std::cerr << "power_bins=" << trials.size() * (M + 1ULL)
            << " mismatches=" << failed << " unscreened_raw_peaks=" << count
            << std::endl;
  if (memcmp(q.data(), records.data(), sizeof(Peak25) * count) || failed || counts[1] || recompute)
    throw std::runtime_error("FFT or peak mismatch");
  std::cerr << "All FFT powers and raw peak records match bit for bit"
            << std::endl;
}
} // namespace fft25
bool validate_bank(const float *x, double dt, float mean, float sigma,
              const std::vector<Trial25> &trials, Ranges25 range,
              std::vector<Peak25> &peaks) {
  fft25::Ref ref;
  fft25::checked = 0;
  fft25::truth = {fft25::alloc<Peak25>(fft25::QMAX),
                  fft25::alloc<unsigned long long>(1),
                  fft25::QMAX,
                  {}};
  fft25::ref_power = fft25::alloc<float>(fft25::M + 1);
  CK(cudaMemset(fft25::truth.count, 0, sizeof(*fft25::truth.count)));
  fft25::reference = &ref;
  fft25::errors = fft25::alloc<unsigned long long>(2);
  CK(cudaMemset(fft25::errors, 0, 16));
  if (!fast_search25(x, dt, mean, sigma, trials, range, peaks))
    throw std::runtime_error("Not on optimized path");
  fft25::audit(x, dt, mean, sigma, trials, range, peaks);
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
    return validate_bank(series,dt,mean,sigma,orbits,range,peaks);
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
    if(!validate_bank(series,dt,mean,sigma,bank,range,rows)) {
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
