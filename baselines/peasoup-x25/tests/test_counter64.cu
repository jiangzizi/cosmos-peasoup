// Standalone regression test for the production Found25::add implementation.
// Place this file in tests/ and link with the same CUDA and cuFFT libraries
// as tests/check_indices.cu. No observation or large allocation is needed.
#include "../src/fft25.cu"

namespace counter_test {
using fft25::Found25;
using Counter = decltype(*Found25{}.count + 0);
static_assert(sizeof(Counter) == 8 && Counter(-1) > Counter(0),
              "Found25 requires an unsigned 64-bit counter");
static_assert(sizeof(Peak25) == 16, "Unexpected peak layout");

constexpr unsigned guard = 16;
constexpr unsigned capacity = 8;
constexpr unsigned total = 2 * guard + capacity;
constexpr unsigned long long wrap = 1ULL << 32;

__global__ void exercise(Found25 f, unsigned accepted) {
  unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned stride = gridDim.x * blockDim.x;
  for (unsigned i = id; i < accepted; i += stride) {
    unsigned fold = i % 5;
    // None of these calls may reserve a record.
    f.add(7000 + i, fold, 32, 8.f);
    f.add(7000 + i, fold, 32, 7.5f);
    f.add(7000 + i, fold, 31, 10.f);
    f.add(7000 + i, fold, 64, 10.f);
    // Both ends of the valid interval are exercised.
    f.add(7000 + i, fold, i & 1u ? 63 : 32, 9.f + float(i));
  }
}

bool run_case(const char *label, unsigned long long initial, unsigned accepted,
              unsigned blocks = 1, unsigned threads = 1) {
  // Surround both objects with byte canaries. A truncated 32-bit returned
  // atomic index can corrupt the payload even when the counter itself is 64-bit.
  auto records = fft25::alloc<Peak25>(total);
  auto words = fft25::alloc<Counter>(3);
  Counter expected_words[3] = {Counter(0x13572468bad00badULL),
                               Counter(initial), Counter(0xabcdef1234567890ULL)};
  CK(cudaMemcpy(words, expected_words, sizeof(expected_words), cudaMemcpyHostToDevice));
  CK(cudaMemset(records, 0xa5, total * sizeof(Peak25)));
  Found25 hits{records + guard, words + 1, capacity, {}};
  hits.r.threshold = 8.f;
  for (int k = 0; k < 5; ++k) {
    hits.r.begin[k] = 32;
    hits.r.end[k] = 64;
  }
  exercise<<<blocks, threads>>>(hits, accepted);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  auto got_words = fft25::copy(words, 3);
  auto got = fft25::copy(records, total);
  CK(cudaFree(words));
  CK(cudaFree(records));

  expected_words[1] = Counter(initial + accepted);
  bool ok = std::memcmp(got_words.data(), expected_words, sizeof(expected_words)) == 0;
  std::vector<Peak25> expected(total);
  std::memset(expected.data(), 0xa5, total * sizeof(Peak25));
  // Parallel cases start above capacity. The serial cases have a fixed
  // record order and check every byte of valid and untouched storage.
  for (unsigned i = 0; i < accepted && initial + i < capacity; ++i) {
    expected[guard + initial + i] = {7000 + i, i % 5, i & 1u ? 63 : 32, 9.f + float(i)};
  }
  bool guard_ok = std::memcmp(got.data(), expected.data(), guard * sizeof(Peak25)) == 0 &&
      std::memcmp(got.data() + guard + capacity, expected.data() + guard + capacity,
                  guard * sizeof(Peak25)) == 0;
  bool payload_ok = std::memcmp(got.data() + guard, expected.data() + guard,
                                capacity * sizeof(Peak25)) == 0;
  std::printf("case=%s initial=%llu expected=%llu actual=%llu counter_canaries=%d "
              "record_canaries=%d payload=%d\n",
              label, initial, initial + accepted, (unsigned long long)got_words[1],
              int(got_words[0] == expected_words[0] && got_words[2] == expected_words[2]),
              int(guard_ok), int(payload_ok));
  return ok && guard_ok && payload_ok;
}
}  // namespace counter_test

int main() {
  using namespace counter_test;
  bool ok = run_case("normal", 0, capacity);
  ok &= run_case("partial_capacity", capacity - 2, 15);
  ok &= run_case("at_limit", capacity, 9);
  ok &= run_case("cross_uint32", wrap - 1, 16);
  ok &= run_case("cross_uint32_parallel", wrap - 3, 4096, 8, 128);
  ok &= run_case("already_high", wrap + 1, 64, 1, 64);
  std::printf("COUNTER64 %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
