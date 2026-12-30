// Full training trajectory and a recurrent sector of weak visibility.
// The same frequency and acceleration law determines the excluded sector.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
using U=unsigned long long;
__global__ void arcs(const half2 *__restrict__ p,int width,const float2 *__restrict__ model,
                     int base,int lo,int hi,U* out){
    int k=lo+blockIdx.y*blockDim.x+threadIdx.x;
    if(k>hi)return;
    const float2* r=model+blockIdx.x*20;
    float x=0,y=0,g=0,h=0;
    #pragma unroll 19
    for(int i=0;i<19;i++){
        float2 a=r[i];
        int n=k+__float2int_rn(k*a.x);
        float2 q=__half22float2(__ldg(p+size_t(i)*width+n));
        x+=q.x;y+=q.y;g+=a.y*q.x;h+=a.y*q.y;
    }
    float full=fmaxf(x,y)*.229415733871f; // 1/sqrt(19)
    float gap=fmaxf(g,h)*r[19].x;
    float z=fmaxf(full,gap);
    if(z>=5.50f){
        unsigned code=((blockIdx.x+base)<<2)+(gap>full?2+(h>g):(y>x));
        atomicMax(out+k,((U)__float_as_uint(z)<<32)|code);
    }
}
extern "C" int scan(const half2* p,int width,const float2* r,int num,int lo,int hi,U* out){
    if(num<1||lo<8||hi+2048>=width)return 1;
    auto e=cudaMemset(out,0,width*8);if(e)return int(e);
    for(int start=0;start<num;start+=4096)
        arcs<<<dim3(min(4096,num-start),(hi-lo+256)/256),256>>>(p,width,r+start*20,start,lo,hi,out);
    return cudaGetLastError();
}
