// Two harmonics, rectangular training split. No test-sample read.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
struct Clock {double v[8];};
__global__ void compress(const half* x,float2* out,Clock c,double freq,double w,double delay,double p){
    constexpr int blocks=76*128;
    int j=blockIdx.x,s=j*4096;
    if((j/128)%4==2 || j%128<2 || j%128>=126){
       if(!threadIdx.x){out[j]={0,0};out[j+blocks]={0,0};}
       return;
    }
    double t=(double(s)+threadIdx.x+1920.)*.000306242990654;
    double q=t/12000.,u=0.,v=0.;
    #pragma unroll
    for(int k=7;k>=1;k--){u=q*u+c.v[k];v=q*v+k*c.v[k];}
    u=t+u*q;v=1.+v/12000.;
    double sn,cs;sincos(w*u+p,&sn,&cs);
    double ph=(u+delay*sn)*freq,rate=v*freq*(1.+w*delay*cs);
    double inc=rate*.000306242990654*256.;
    float ds,dc,a,b;
    sincosf((float)(-6.283185307179586*(inc-nearbyint(inc))),&ds,&dc);
    ph-=7.5*inc;
    sincosf((float)(-6.283185307179586*(ph-nearbyint(ph))),&b,&a);
    float v1=0,v2=0,v3=0,v4=0;
    #pragma unroll
    for(int k=0;k<16;k++){
       float y=__half2float(x[s+threadIdx.x+k*256]);
       v1+=a*y;v2+=b*y;v3+=(a*a-b*b)*y;v4+=2*a*b*y;
       float z=a*dc-b*ds;b=a*ds+b*dc;a=z;
    }
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    #pragma unroll
    for(int d=16;d;d/=2){
       v1+=__shfl_down_sync(0xffffffff,v1,d);v2+=__shfl_down_sync(0xffffffff,v2,d);
       v3+=__shfl_down_sync(0xffffffff,v3,d);v4+=__shfl_down_sync(0xffffffff,v4,d);
    }
    __shared__ float4 parts[8];
    if(!lane)parts[warp]={v1,v2,v3,v4};
    __syncthreads();
    if(!threadIdx.x){
       float4 z=parts[0];
       for(int i=1;i<8;i++){z.x+=parts[i].x;z.y+=parts[i].y;z.z+=parts[i].z;z.w+=parts[i].w;}
       out[j]={z.x,z.y};out[j+blocks]={z.z,z.w};
    }
}
extern "C" int project(half* x,float2* y,double *coef,double f,double w,double axis,double phase){
    Clock c;
    for(int i=0;i<8;i++)c.v[i]=coef[i];
    compress<<<76*128,256>>>(x,y,c,f,w,axis,phase);
    return cudaGetLastError();
}
