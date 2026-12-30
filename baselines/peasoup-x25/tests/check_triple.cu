// Compile in tests/ with the same flags as tests/check_indices.cu.
// Verify all 16 production gather addresses via their four byte planes.
// The all-ones coverage check also detects a missed or duplicated group.
#ifndef TRIPLE_SOURCE
#define TRIPLE_SOURCE "../src/fft25.cu"
#endif
#include TRIPLE_SOURCE
namespace fft25 {
__global__ void label_triple(unsigned char *q,unsigned shift) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<=M) q[i]=i>>shift;
}
__global__ void verify_triple(const unsigned char *q,unsigned shift,Pick160 t,
                              unsigned *seen,unsigned long long *bad) {
  unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
  if(id>Parents160) return;
  unsigned err=0;
  if(id==Parents160) {
    if(!shift) atomicAdd(seen,1u);
    for(unsigned j=0;j<5;++j) {
      unsigned i=j<4?j:M;
#define EDGE(k) err+=(unsigned(read_bound<k>(q,i,float(i)))!=((unsigned(__float2int_rn(__fmul_rn(float(i),k*0.0625f)))>>shift)&255u))
      EDGE(1);EDGE(2);EDGE(3);EDGE(4);EDGE(5);EDGE(6);EDGE(7);EDGE(8);
      EDGE(9);EDGE(10);EDGE(11);EDGE(12);EDGE(13);EDGE(14);EDGE(15);EDGE(16);
#undef EDGE
    }
  } else {
    const unsigned g=parent160(id);
    if(!g || 2*g+1>=M/4) {
      atomicAdd(bad,1ULL); return;
    }
    if(!shift) {
      atomicAdd(seen+g,1u);
      atomicAdd(seen+2*g,1u);
      atomicAdd(seen+2*g+1,1u);
    }
    const Lane160 lut(t,g);
    unsigned z[16],b[16],p[16];
#define GET8(K) {uint2 a=group8<K,2>((const unsigned*)q,g,lut);z[K-1]=a.x;b[K-1]=a.y;}
#define BOTH(K) GET8(K) p[2*K-1]=__byte_perm(z[K-1],b[K-1],0x6420); p[2*K-2]=odd160<2*K-1>((const unsigned*)q,g,lut)
    BOTH(1);BOTH(2);BOTH(3);BOTH(4);BOTH(5);BOTH(6);BOTH(7);BOTH(8);
    GET8(9);GET8(10);GET8(11);GET8(12);GET8(13);GET8(14);GET8(15);GET8(16);
#undef GET8
#undef BOTH
#pragma unroll 1
    for(unsigned j=0;j<12;++j) {
      const unsigned i=j<4?4*g+j:8*g+j-4;
#pragma unroll
      for(int k=1;k<=16;++k) {
        unsigned bins=j<4?p[k-1]:j<8?z[k-1]:b[k-1];
        unsigned expected=__float2int_rn(__fmul_rn(float(i),k*0.0625f));
        err+=(((bins>>(8*(j%4)))&255u)!=((expected>>shift)&255u));
      }
    }
  }
  if(err) atomicAdd(bad,(unsigned long long)err);
}
}
int main() {
  using namespace fft25;
  Gather160 t;
  auto *q=alloc<unsigned char>(M+1);
  auto *bad=alloc<unsigned long long>(1);
  auto *seen=alloc<unsigned>(M/4);
  CK(cudaMemset(bad,0,8)); CK(cudaMemset(seen,0,M));
  for(unsigned shift=0;shift<32;shift+=8) {
    label_triple<<<M/256+1,256>>>(q,shift);
    CK(cudaGetLastError());
    verify_triple<<<Parents160/256+1,256>>>(q,shift,t,seen,bad);
    CK(cudaGetLastError());
  }
  CK(cudaDeviceSynchronize());
  auto n=copy(bad,1)[0];
  auto counts=copy(seen,M/4);
  unsigned invalid=0;
  for(auto cnt:counts) invalid+=cnt!=1;
  CK(cudaFree(bad));CK(cudaFree(seen));CK(cudaFree(q));
  printf("group_count=%u invalid_groups=%u gather_indices=%llu byte_mismatches=%llu\n",
         M/4,invalid,16ULL*(M+1),n);
  return (invalid||n)?1:0;
}
