// Exhaustive binary32 support, exact reconstruction and interval-radius
// check on the target device. No observation or stored matrix is used.
#include "../src/fft25.cu"
namespace fft25 {
__global__ void codec_check(unsigned long long *counts){
  unsigned lane=blockDim.x*blockIdx.x+threadIdx.x;
  unsigned valid=0,fail=0,lost=0,bound=0;
  float largest=0;
#pragma unroll 2
  for(unsigned j=0;j<128;++j){
    unsigned x=lane|(j<<24);
    // Sign inversion plus a bijective low-half permutation covers every
    // negative word, and catches swaps between the two residual halves.
    unsigned y=(x^65535u)|0x80000000u,h=0,l=0,bad=0;
    float a=__uint_as_float(x),b=__uint_as_float(y);
    planes160::encode2(a,b,bad,h,l);
    bool ok=x<0x4a660000u;
    if(bool(bad)==ok)++fail;
    if(ok) {
      valid+=2;
      float p=planes160::decode(h,l),q=planes160::decode(h>>16,l>>16);
      lost+=unsigned(__float_as_uint(p)!=x)+unsigned(__float_as_uint(q)!=y);
      float ca=planes160::center(h),cb=planes160::center(h>>16);
      float delta=fmaxf(fabsf(ca-a),fabsf(cb-b));
      largest=fmaxf(largest,delta);
      // Check both absolute bounds independently, including subnormals.
      if(!(fabsf(ca)<=4194304.f && fabsf(cb)<=4194304.f &&
           fabs(double(ca)-a)<=128.0 && fabs(double(cb)-b)<=128.0))++bound;
    }
  }
#pragma unroll
  for(int k=16;k;k>>=1){
    valid+=__shfl_down_sync(0xffffffff,valid,k);
    fail+=__shfl_down_sync(0xffffffff,fail,k);
    lost+=__shfl_down_sync(0xffffffff,lost,k);
    bound+=__shfl_down_sync(0xffffffff,bound,k);
    largest=fmaxf(largest,__shfl_down_sync(0xffffffff,largest,k));
  }
  if(!(lane&31)) {
    atomicAdd(counts,(unsigned long long)valid);
    if(fail)atomicAdd(counts+1,(unsigned long long)fail);
    if(lost)atomicAdd(counts+2,(unsigned long long)lost);
    if(bound)atomicAdd(counts+3,(unsigned long long)bound);
    atomicMax(counts+4,(unsigned long long)__float_as_uint(largest));
  }
}
}
int main(){
  using namespace fft25;
  auto a=alloc<unsigned long long>(5);
  CK(cudaMemset(a,0,40));
  codec_check<<<M/256,256>>>(a);
  CK(cudaGetLastError());
  auto data=copy(a,5);
  CK(cudaFree(a));
  unsigned word=data[4];float f;
  std::memcpy(&f,&word,4);
  printf("GPU_CODEC total=4294967296 accepted=%llu rejected=%llu bad_domain=%llu bit_mismatch=%llu radius_violation=%llu max_delta=%g\n",
         data[0],(1ull<<32)-data[0],data[1],data[2],data[3],f);
  return data[0]!=2496397312ull||data[1]||data[2]||data[3]||f!=128.f;
}
