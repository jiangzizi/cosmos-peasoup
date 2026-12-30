// Veil 3: retain one optimum for each of 61 orbit rates x 3 speed strata,
// with no one-epoch detection threshold. Stream exact pairs through the GPU.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
using U=unsigned long long;
constexpr int NG=183;
__global__ void keep(const half2 *__restrict__ p,int width,const float2 *__restrict__ r,
                     const int* bound,int lo,int n,U* all,U* best){
  int a=blockIdx.y*blockDim.x+threadIdx.x;
  if(a>=n)return;
  int k=a+lo,m=blockIdx.x;
  int l=bound[m],h=bound[m+1];
  U top=0;
  for(int j=l;j<h;j++){
    const float2* v=r+j*20;
    float x=0,y=0,g=0,t=0;
    #pragma unroll
    for(int i=0;i<19;i++){
      float2 b=v[i];
      int z=k+__float2int_rn(k*b.x);
      float2 e=__half22float2(__ldg(p+size_t(i)*width+z));
      x+=e.x;y+=e.y;g+=b.y*e.x;t+=b.y*e.y;
    }
    float whole=fmaxf(x,y)*.229415733871f;
    float vis=fmaxf(g,t)*v[19].x;
    float s=fmaxf(whole,vis);
    unsigned code=(j<<2)+(vis>whole?2+(t>g):(y>x));
    // Signed float sorting, including negative scores.
    unsigned bits=__float_as_uint(s);
    bits^=(bits&0x80000000u?0xffffffffu:0x80000000u);
    top=max(top,((U)bits<<32)|code);
  }
  all[size_t(m)*n+a]=top;
  atomicMax(best+a,top);
}
__device__ float score(U u){
  unsigned h=u>>32;return __uint_as_float(h^((h&0x80000000u)?0x80000000u:0xffffffffu));
}
__device__ U merit(U a,U b,const int* strata,int dk){
    int i=unsigned(a)>>2,j=unsigned(b)>>2;
    int da=abs((strata[i]>>4)-(strata[j]>>4));
    int dr=abs((strata[i]&15)-(strata[j]&15));
    if(da>1||dr>2)return 0;
    float u=score(a),v=score(b);
    float s=fminf(u,v)+.68f*fmaxf(u,v)-.12f*abs(dk)-.14f*da-.1f*dr;
    if(s<=0)return 0;
    return (U(__float_as_uint(s))<<32)|unsigned(i|(j<<15)|((dk+1u)<<30));
}
__global__ void paired(const U* a,const U* b,const U* na,const U* nb,
                       const int* strata,int n,U* out){
  int k=blockIdx.y*blockDim.x+threadIdx.x;
  if(k>=n)return;
  int group=blockIdx.x;
  U top=0;
  if(group==8){
    for(int d=-1;d<=1;d++)if(k+d>=0&&k+d<n)top=max(top,merit(na[k],nb[k+d],strata,d));
  }else{
    // One winner per interleaved orbital class *after* matching. All
    // admissible radial strata and angular neighbors on night 2 compete.
    for(int m=group;m<61;m+=8)for(int s=0;s<3;s++){
      U x=a[(3*m+s)*size_t(n)+k];
      for(int j=max(0,m-1);j<=min(60,m+1);j++)for(int r=max(0,s-1);r<=min(2,s+1);r++){
        const U* p=b+(3*j+r)*size_t(n);
        #pragma unroll
        for(int d=-1;d<=1;d++)if(k+d>=0&&k+d<n)top=max(top,merit(x,p[k+d],strata,d));
      }
    }
  }
  out[group*size_t(n)+k]=top;
}
extern "C" int emit(const half2* p,int width,const float2* r,const int* groups,int lo,int n,U* all,U* best){
    auto x=cudaMemset(best,0,n*8);if(x)return int(x);
    keep<<<dim3(NG,(n+255)/256),256>>>(p,width,r,groups,lo,n,all,best);return cudaGetLastError();
}
extern "C" int match(const U* x,const U* y,const U* a,const U* b,const int* par,int n,U* out){
    paired<<<dim3(9,(n+255)/256),256>>>(x,y,a,b,par,n,out);return cudaGetLastError();
}
