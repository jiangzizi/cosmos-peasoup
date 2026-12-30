// Include after scan.cuh and read_z<Layout>(z,k), inside fft25::lumen.
//
// The bits returned by scan_flags also admit per-byte rejection. Any byte
// with an input >=32 is explicitly marked. In an unmarked lane of any
// n<=8 term sum, all inputs are <=31 and the carry from lower bytes is
// <=n-1. Its computed byte is therefore at most 31*n+n-1 <=255 and no
// smaller than the mathematical sum. In particular C<=127. For E=D+U,
// D or U >=128 marks that byte, otherwise E<=127+127+1=255. Whenever
// a threshold offset is added, values already >=128 are marked (except
// A,B,C which cannot reach 128). Thus incoming carries only add retries.
DEV void scan_stage4(unsigned *temp,unsigned base,unsigned flags){
  #pragma unroll
  for(unsigned i=0;i<4;i++)
    if(flags&(255u<<(8*i))) temp[1+atomicAdd(temp,1u)]=base+i;
}
__global__ void scan_stage(const unsigned char *__restrict__ tags,unsigned *temp){
  unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=Parents160){
    if(t==Parents160){
      // The first quartet and the final Nyquist sample are not part
      // of the triple partition. Both are always checked directly.
      unsigned i=atomicAdd(temp,5u);
      #pragma unroll
      for(unsigned j=0;j<4;j++)temp[i+1+j]=j;
      temp[i+5]=M;
    }
    return;
  }
  unsigned g=parent160(t);
  uint3 r=scan_triple((const unsigned*)tags,g);
  if(!(r.x|r.y|r.z))return;
  scan_stage4(temp,4*g,r.x);
  scan_stage4(temp,8*g,r.y);
  scan_stage4(temp,8*g+4,r.z);
}

template<int Layout>
DEV float scan_power(const F *z,unsigned i,float inv){
  F x=read_z<Layout>(z,i);
  float a=norm2(x);
  if(i) a=fmaxf(a,.5f*norm2(diff(x,read_z<Layout>(z,i-1))));
  if(i<M) a=fmaxf(a,.5f*norm2(diff(x,read_z<Layout>(z,i+1))));
  return a*inv;
}

template<int Layout>
__global__ void scan_recover(const F* __restrict__ z,float inv,
                             const unsigned* __restrict__ temp,
                             unsigned* q,Ranges25 r){
  const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned n=*temp, lane=tid&15;
  const unsigned active=(tid&16)?0xffff0000u:0xffffu;
  // The four-term prefix is 16,8,4,12 in Lumen, not X-25's 16,8,12,4.
  unsigned word=lane<8?0xea62c480u:0xfdb97531u;
  unsigned h=lane?((word>>(4*(lane&7)))&15u):16u;
  for(unsigned t=tid/16;t<n;t+=gridDim.x*(blockDim.x/16)){
    unsigned k=temp[1+t];
    if(k<r.begin[0])continue;
    unsigned bin=(k*h+8)>>4;
    float value=scan_power<Layout>(z,bin,inv);
    float s=__shfl_sync(active,value,0,16);
    unsigned mask=(s>13.f && k<r.end[0]);
    #pragma unroll
    for(int j=1;j<=4;j++){
      #pragma unroll
      for(int i=1<<(j-1);i<(1<<j);i++)
        s=__fadd_rn(s,__shfl_sync(active,value,i,16));
      float gate=j==1?17.f:j==2?23.f:j==3?34.f:53.f;
      if(s>gate && k>=r.begin[j] && k<r.end[j])mask|=1u<<j;
    }
    if(lane==0 && mask)q[1+atomicAdd(q,1u)]=(k<<5)|mask;
  }
}

// The caller clears queue[0], as in Lumen 1. temp is a distinct M+2 array.
template<int Layout>
inline void scan_sparse(const F* z,float inv,unsigned* queue,Ranges25 r,
                        const unsigned char* tag,unsigned* temp,cudaStream_t st){
  CK(cudaMemsetAsync(temp,0,sizeof(unsigned),st));
  scan_stage<<<Parents160/256+1,256,0,st>>>(tag,temp);
  scan_recover<Layout><<<320,128,0,st>>>(z,inv,temp,queue,r);
}
