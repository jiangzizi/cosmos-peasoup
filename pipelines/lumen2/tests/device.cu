// Differential check at the boundary where the optimized algorithm begins.
// Both paths read the same complete intermediate plane.
#include "fast.cu"
#include <algorithm>
#include <iostream>
namespace fft25 {
#define lumen baseline
#include "../ref/src/lumen.cuh"
#undef lumen

__global__ void noise(F *dst,unsigned seed) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned x=i+seed;
  float sum=0,other=0;
  #pragma unroll
  for(int j=0;j<12;j++) {
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    x=x^(x>>16);
    sum+=float(x&65535u)/65536.f-.5f;
    other+=float(x>>16)/65536.f-.5f;
  }
  dst[i]={sum,other};
}
__global__ void verify(const F* a,const F* b,const float* p,const unsigned char* tag,unsigned* err) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>M)return;
  F t=lumen::read_z<1>(b,k);
  if(__float_as_uint(a[k].x)!=__float_as_uint(t.x)||__float_as_uint(a[k].y)!=__float_as_uint(t.y))
    atomicAdd(err,1u);
  if(lumen::scan_tag(p[k])!=tag[k])atomicAdd(err+1,1u);
}
void test() {
  Ref r;Factors factors(r);Codes code(factors.post);
  F *predictor=nullptr;
  if(!prepare160<3>(predictor,factors.post))throw std::runtime_error("Phase");
  auto anchor=chords::prepare_col19<1>(predictor);
  CK(cudaFuncSetAttribute(lumen::columns,cudaFuncAttributeMaxDynamicSharedMemorySize,68352));
  CK(cudaFuncSetAttribute(second<4,512,4>,cudaFuncAttributeMaxDynamicSharedMemorySize,69632));
  baseline::Scratch old;
  auto input=alloc<F>(M), scratch=alloc<F>(L*1536),z=alloc<F>(M+2*L);
  auto p=alloc<float>(M+1);
  auto tags=alloc<unsigned char>(M+1);
  auto temp=alloc<unsigned>(M+2),queue=alloc<unsigned>(M+2);
  auto border=alloc<F>(3*L);
  auto pos=alloc<unsigned>(1),err=alloc<unsigned>(2);
  CK(cudaMemset(pos,0,4));
  Ranges25 rr{};
  for(int j=0;j<=4;j++){
    rr.begin[j]=20551<<j; rr.end[j]=std::min(M+1,10275000<<j);
  }
  rr.threshold=5.65f;
  constexpr int max_hits=2000000;
  Found25 a{alloc<Peak25>(max_hits),alloc<unsigned long long>(1),max_hits,rr};
  Found25 b{alloc<Peak25>(max_hits),alloc<unsigned long long>(1),max_hits,rr};
  for(unsigned seed:{9743u,117747381u,91544391u}) {
    noise<<<M/256,256>>>(input,seed);
    second<4,512,4><<<4,1024,69632>>>(input,scratch,factors.tw,0);
    for(int off=0;off<2048;off+=512) {
      interior11<1,259,4,2,3,true><<<1024,256,33152>>>(input,scratch,factors.tw,off);
      four_rows11<64,0,false,4,true><<<8192,288>>>(scratch,(F*)code.ptr,p,off,0,1,nullptr,0,old.z);
    }
    // The high-noise case exercises a much denser queue. The last
    // case also checks the existing energy-only switch.
    float inv=(seed==9743u?1.0f:1.13f)/8192.f;
    bool energy=seed==91544391u;
    if(energy)setenv("LUMEN_ENERGY_ONLY","1",1);else unsetenv("LUMEN_ENERGY_ONLY");
    CK(cudaMemset(a.count,0,8));CK(cudaMemset(b.count,0,8));CK(cudaMemset(err,0,8));
    CK(cudaMemset(old.queue,0,4));
    baseline::propose<<<M/256+1,256>>>(old.z,p,inv);
    baseline::scan<<<M/256+1,256>>>(p,old.queue,rr);
    baseline::refine<<<384,128>>>(old.z,old.queue,a,0,pos,sqrtf(inv),energy);
    lumen::detect(z,input,factors.tw,predictor,anchor,border,tags,temp,queue,b,0,pos,inv,nullptr,6);
    verify<<<M/256+1,256>>>(old.z,z,p,tags,err);
    CK(cudaDeviceSynchronize());
    auto errors=copy(err,2);
    unsigned n1=copy(old.queue,1)[0],n2=copy(queue,1)[0];
    auto q1=copy(old.queue+1,n1),q2=copy(queue+1,n2);
    std::sort(q1.begin(),q1.end());std::sort(q2.begin(),q2.end());
    auto na=copy(a.count,1)[0],nb=copy(b.count,1)[0];
    if(na>max_hits||nb>max_hits)throw std::runtime_error("Too many unit-test peaks");
    auto q=copy(a.peaks,na),v=copy(b.peaks,nb);
    auto order=[](const Peak25& a,const Peak25& b){
      return std::tie(a.trial,a.fold,a.bin,a.power)<std::tie(b.trial,b.fold,b.bin,b.power);
    };
    std::sort(q.begin(),q.end(),order);std::sort(v.begin(),v.end(),order);
    unsigned diff=0;
    for(size_t i=0;i<std::min(q.size(),v.size());i++)diff+=!!memcmp(&q[i],&v[i],sizeof(Peak25));
    std::cout<<"seed="<<seed<<" bins="<<(M+1)<<" complex_diff="<<errors[0]<<" tag_diff="<<errors[1]
        <<" queue="<<n1<<"/"<<n2<<" queue_equal="<<(q1==q2)<<" peaks="<<na<<"/"<<nb
        <<" record_diff="<<diff<<" energy_only="<<energy<<std::endl;
    if(errors[0]||errors[1]||q1!=q2||na!=nb||diff)throw std::runtime_error("Mismatch");
  }
  std::cout<<"PASS"<<std::endl;
}
}
int main(){fft25::test();}
