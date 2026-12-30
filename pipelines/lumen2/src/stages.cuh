// Included inside fft25, after the arithmetic of the pinned X-25 FFT.
namespace lumen {
DEV float strength(F x,F l,F r,float inv) {
  float a=norm2(x);
  a=fmaxf(a,.5f*norm2(diff(x,l)));
  a=fmaxf(a,.5f*norm2(diff(x,r)));
  return a*inv;
}
DEV float warp_max(float x) {
  #pragma unroll
  for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
  return x;
}
#include "scan.cuh"
#include "columns.cuh"
#include "phase.cuh"
#include "recover.cuh"

inline void detect(F* z,const F* input,const F* tw,const F* predictor,
                   const unsigned char* anchor,F* border,unsigned char* tags,
                   unsigned* tmp,unsigned* queue,Found25 hits,unsigned trial,
                   const unsigned* base,float inv,cudaStream_t st,int config){
  chords::border<0,true><<<3,256,33152,st>>>(input,tw,border);
  zero_col<<<16,256,0,st>>>(border,predictor,z);
  auto pairs=(float4*)z;
  // Each iteration produces (offset,offset+width] before consuming it.
  // The remaining seven samples around each real-FFT seam are repaired
  // below after all stripes are available.
  unsigned slice=128u<<(config&3);
  for(unsigned off=0;off<2048;off+=slice){
    columns<<<slice,512,68352,st>>>(input,tw,anchor,pairs,off);
    if(config&4)stripe<<<slice*2,256,0,st>>>(pairs,tags,inv,off,off+slice);
    else align_columns<<<slice*4,256,0,st>>>(pairs,tags,inv,off);
  }
  if(config&4)join_stripes<<<16*(2048/slice-1),256,0,st>>>(z,tags,inv,slice);
  border_tags<<<16,256,0,st>>>(z,tags,inv);
  CK(cudaMemsetAsync(queue,0,sizeof(unsigned),st));
  scan_sparse<1>(z,inv,queue,hits.r,tags,tmp,st);
  refine_fast<<<384,128,0,st>>>(z,queue,hits,trial,base,sqrtf(inv),getenv("LUMEN_ENERGY_ONLY")!=nullptr);
}
} // namespace lumen
