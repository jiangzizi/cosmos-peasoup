// Compile against the actual selected CUDA source, without changing it.
#include OPERATOR_SOURCE
namespace fft25 {
template<int Enc>
__global__ void pack_words(unsigned step,F *storage,unsigned long long *errors){
  unsigned i=threadIdx.x+blockIdx.x*blockDim.x;
  unsigned word=i|(step<<24),other=(word^0xffffu)|0x80000000u;
  F input={__uint_as_float(word),__uint_as_float(other)};
  unsigned state=0;
  push19<Enc>(storage,i,input,state);
  bool reject=(Enc&1)?(state>=0x4f008000u):bool(state);
  if(reject!=(word>=planes160::limit_bits))atomicAdd(errors,1ull);
  unsigned sx=0,sy=0;
  push19<Enc>(storage+M,i,{input.x,0.f},sx);
  push19<Enc>(storage+2*M,i,{-0.f,input.y},sy);
  if(((Enc&1)?sx>=0x4f008000u:bool(sx))!=reject||
     ((Enc&1)?sy>=0x4f008000u:bool(sy))!=reject)atomicAdd(errors+1,1ull);
}
__global__ void unpack_words(unsigned step,F *storage,unsigned long long *errors){
  unsigned i=threadIdx.x+blockIdx.x*blockDim.x;
  unsigned word=i|(step<<24),other=(word^0xffffu)|0x80000000u;
  unsigned a=0,b=0,invalid=0;
  planes160::encode2(__uint_as_float(word),__uint_as_float(other),invalid,a,b);
  if(invalid)return;
  auto p=(const unsigned*)storage+Plane16<2>::loc(i);
  if(p[0]!=a||p[L]!=b)atomicAdd(errors+2,1ull);
  auto v=Plane16<2>::get<true>(storage,i);
  if(__float_as_uint(v.x)!=word||__float_as_uint(v.y)!=other)atomicAdd(errors+3,1ull);
}
}
int main(){
  using namespace fft25;
  auto ptr=alloc<F>(3*M);
  auto errors=alloc<unsigned long long>(4);
  CK(cudaMemset(errors,0,32));
  for(unsigned s=0;s<128;++s){
    pack_words<SELECTED_ENCODING><<<M/256,256>>>(s,ptr,errors);
    unpack_words<<<M/256,256>>>(s,ptr,errors);
  }
  CK(cudaGetLastError());
  auto v=copy(errors,4);
  CK(cudaFree(ptr));CK(cudaFree(errors));
  printf("PACKED encoding=%d words=4294967296 domain=%llu individual=%llu encoded=%llu decoded=%llu\n",
         SELECTED_ENCODING,v[0],v[1],v[2],v[3]);
  return v[0]||v[1]||v[2]||v[3];
}
