#include <cuda_fp16.h>
#include <stdint.h>
__global__ void sumdm(const half* x,long long n,const float *delay,float *out,int N){
 int i=blockIdx.x*256+threadIdx.x;if(i>=N)return;
 float s=0;
 for(int c=0;c<128;c++){
  int k=int(delay[c]);float r=delay[c]-k;
  const half *p=x+n*c+i+k;
  float a=__half2float(p[0]),b=__half2float(p[1]);
  s+=a+r*(b-a);
 }
 out[i]=s;
}
__global__ void apply(half *x,long long n,const float *delay,const float *model,const float *weights,int N,float sign){
 int i=blockIdx.x*256+threadIdx.x,c=blockIdx.y;
 if(i>=N-2)return;
 float d=delay[c];int k=(int)d;float r=d-k;
 half *p=x+c*n+i+k+1;
 // Unbiased rounding keeps sub-ULP coherent signals from surviving subtraction.
 float value=__half2float(*p)+sign*weights[c]*(model[i+1]*(1-r)+model[i]*r);
 half lo=__float2half_rd(value),hi=__float2half_ru(value);
 unsigned u=(unsigned)i+0x9e3779b9u*(c+1)+__float_as_uint(delay[1]);
 u^=u>>16;u*=0x7feb352du;u^=u>>15;u*=0x846ca68bu;u^=u>>16;
 *p=(value-__half2float(lo)>(u*2.32830643654e-10f)*(__half2float(hi)-__half2float(lo)))?hi:lo;
}
extern "C" int launch(half *x,int n,float *d,float *model,float *weights,int N,int sign){
 if(sign==0)sumdm<<<(N+255)/256,256>>>(x,n,d,model,N);
 else apply<<<dim3((N+255)/256,128),256>>>(x,n,d,model,weights,N,sign);
 return cudaGetLastError();
}
// t is measured from the midpoint so that the reported frequency is the central one.
__global__ void warp_series(const float *y,float* dest,int N,double ratio,double alpha){
 int i=blockIdx.x*256+threadIdx.x;
 if(i>=N)return;
 double x=i-N*.5;
 double shift=x*(ratio+x*alpha);
 int k=__double2int_rd(shift);float r=shift-k;
 int j=i+k;
 if(j<1||j+2>=N){dest[i]=0;return;}
 float a=y[j-1],b=y[j],c=y[j+1],d=y[j+2];
 dest[i]=b+.5f*r*(c-a+r*(2*a-5*b+4*c-d+r*(3*(b-c)+d-a)));
}
extern "C" void warp(float *y,float *dest,int N,double ratio,double alpha){
 warp_series<<<(N+255)/256,256>>>(y,dest,N,ratio,alpha);
}
