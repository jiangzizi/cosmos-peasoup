// Lumen 1. Included inside namespace fft25, after Found25.
// A bin has one queue entry at most, including all five possible seed depths.
// The final score is a ranking statistic, not a calibrated Gaussian sigma.
namespace lumen {
struct Scratch {
  F *z = alloc<F>(M+1);
  unsigned *queue = alloc<unsigned>(M+2);
  ~Scratch() { cudaFree(z); cudaFree(queue); }
};

// The two adjacent half-bin responses share the central complex sample.
// Only proposals see this coarse score. No assumption of lossless screening.
__global__ void propose(const F* z, float *p, float inv) {
  unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>M) return;
  F x=z[k];
  float a=norm2(x);
  if (k) a=fmaxf(a,.5f*norm2(diff(x,z[k-1])));
  if (k<M) a=fmaxf(a,.5f*norm2(diff(x,z[k+1])));
  p[k]=a*inv;
}

__global__ void scan(const float* __restrict__ p, unsigned *q, Ranges25 r) {
  unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>M || k<r.begin[0]) return;
  unsigned mask=0;
  float s=p[k];
  // Each iteration adds only the odd harmonics k*(2i+1)/H.
  // Integer arithmetic avoids losing a fractional bin at high frequencies.
  #pragma unroll
  for (int j=0;j<=4;++j) {
    int H=1<<j;
    #pragma unroll
    for(int i=1;i<H;i+=2) s+=p[(k*i+H/2)>>j];
    float gate=j==0?13.0f:j==1?17.f:j==2?23.f:j==3?34.f:53.f;
    if (s>gate && k>=r.begin[j] && k<r.end[j]) mask|=1u<<j;
  }
  if (mask) q[1+atomicAdd(q,1u)]=(k<<5)|mask;
}

// q is a frequency in 1/32 bins. Project onto the finite sinc template
// and rotate the phase origin to the midpoint. In this convention the
// sign (-1)^k cancels the alternating sign of the Dirichlet sidelobes.
// Normalize each interpolation by its noise gain, including integer q.
DEV F interpolate(const F* z,int q,float norm) {
  int k=(q+16)>>5;
  if (k<4 || k>M-4) return F{0,0};
  float d=(q-32*k)*(1.f/32);
  F a=z[k]; float n=1.f;
  #pragma unroll
  for(int j=-3;j<=4;j++) if(j) {
    float w=d/(d-j);
    F b=z[k+j];
    n+=w*w; a.x+=w*b.x; a.y+=w*b.y;
  }
  float g=(k&1?-norm:norm)*rsqrtf(n);
  return F{a.x*g,a.y*g};
}

DEV float warp_max(float x) {
  #pragma unroll
  for (int d=16;d;d>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
  return x;
}

// One warp per seed. Lanes load different harmonics, then evaluate 32
// pulse phases. Three smooth pulse envelopes + a phase-free energy test
// allow resolved wide, narrow, and multi-component profiles.
__global__ void refine(const F *z, const unsigned *queue, Found25 out,
                       unsigned slot,const unsigned* base,float inv, bool energy_only) {
  unsigned lane=threadIdx.x&31, n=*queue;
  float c,s; __sincosf(lane*(6.28318530718f/32.f),&s,&c);
  for (unsigned t=(blockIdx.x*blockDim.x+threadIdx.x)/32;t<n;t+=gridDim.x*(blockDim.x/32)) {
    unsigned item=queue[1+t], k=item>>5;
    for (unsigned mask=item&31;mask;mask&=mask-1) {
      int j=__ffs(mask)-1, H=1<<j;
      float best=-1; int qb=0;
      int radius=16/H, step=max(1,4/H);
      int center=k*(32/H);
      for(int q=center-radius;q<=center+radius;q+=step) {
        if(q<out.r.begin[0]*32 || q>=out.r.end[0]*32) continue;
        // Test harmonics up to Nyquist, including non powers of two.
        int hmax=min(16, (M*32-144)/q);
        if(!hmax) continue;
        F v={0,0};
        if(lane<hmax) v=interpolate(z,q*(lane+1),inv);
        float x=c,y=s,u=0,b=0,d=0,nu=0,nb=0,nd=0,E=0,tail=0;
        #pragma unroll 1
        for(int h=1;h<=hmax;h++) {
          float a=__shfl_sync(0xffffffff,v.x,h-1);
          float f=__shfl_sync(0xffffffff,v.y,h-1);
          E+=a*a+f*f;
          // Gamma tail ranking proxy: last term of the Erlang
          // survival sum. Used for ordering, not a trials-corrected FAP.
          if (h==1 || h==2 || h==4 || h==8 || h==hmax) {
            float logfac[16]={0,0,.693147f,1.791759f,3.178054f,4.787492f,
              6.579251f,8.525161f,10.604603f,12.801827f,15.104413f,
              17.502308f,19.987214f,22.552164f,25.191221f,27.899271f};
            if(E>h) tail=fmaxf(tail,E-(h-1)*__logf(E)+logfac[h-1]);
          }
          if(!energy_only){
            float v0=a*x+f*y; float x2=x*c-y*s; y=x*s+y*c; x=x2;
            float w1=__expf(-.125f*(h*h-1)),w2=__expf(-.032f*(h*h-1)),
                  w3=__expf(-.007f*(h*h-1));
            u+=w1*v0; b+=w2*v0; d+=w3*v0;
            nu+=w1*w1; nb+=w2*w2; nd+=w3*w3;
          }
        }
        float score=sqrtf(2.f*tail);
        if(!energy_only) {
          float coherent=fmaxf(u*rsqrtf(nu),fmaxf(b*rsqrtf(nb),d*rsqrtf(nd)));
          score=fmaxf(score,1.41421356f*coherent);
        }
        score=warp_max(score);
        if(score>best){best=score;qb=q;}
      }
      if (!lane && best>out.r.threshold) {
        auto pos=atomicAdd(out.count,1ULL);
        if(pos<out.limit) out.peaks[pos]={slot+*base,(unsigned)j,qb,best};
      }
    }
  }
}

inline void run(Scratch& a,float* power,Found25 f,unsigned slot,
                const unsigned* base,float mean,float sigma,cudaStream_t st) {
  // For circular white noise the two unit-variance complex projections in
  // X-25's max have correlation 1/sqrt(2). E[max powers] = 1+1/sqrt(8).
  float inv=1.3535533905932738f/(mean*mean+sigma*sigma);
  CK(cudaMemsetAsync(a.queue,0,sizeof(unsigned),st));
  propose<<<M/256+1,256,0,st>>>(a.z,power,inv);
  scan<<<M/256+1,256,0,st>>>(power,a.queue,f.r);
  refine<<<384,128,0,st>>>(a.z,a.queue,f,slot,base,sqrtf(inv),getenv("LUMEN_ENERGY_ONLY")!=nullptr);
}
} // namespace lumen
