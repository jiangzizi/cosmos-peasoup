// Included in namespace fft25::lumen after the original refine kernel.
// Launch with 32, 64, 128 or 256 threads per block and no dynamic shared memory.
// Each warp packs several adjacent trial frequencies into the same set of
// gathers. Arithmetic on each trial uses Lumen 1's original harmonic order.
#pragma once

struct PhaseTables {
  float sinc[8][32];               // seven side taps and normalization
  F rotation[16][32];             // [harmonic-1][phase]
  float4 weight[16], gain[16];    // three pulse widths, log((h-1)!)
};

__device__ __constant__ float phase_logfac[16]={
    0,0,.693147f,1.791759f,3.178054f,4.787492f,6.579251f,8.525161f,
    10.604603f,12.801827f,15.104413f,17.502308f,19.987214f,22.552164f,
    25.191221f,27.899271f};

DEV void prepare_phase_tables(PhaseTables &t,float inv,bool energy_only){
  const unsigned lane=threadIdx.x&31;
  // Generate the interpolation coefficients on device with exactly the
  // same division and accumulation as interpolate(). Every input frequency
  // has a signed fractional offset from -16 to 15 units of 1/32 bin.
  if(threadIdx.x<32) {
    float d=(int(lane)-16)*(1.f/32);
    float n=1.f;
    #pragma unroll
    for(int j=-3;j<=4;j++) if(j) {
      float w=d/(d-j);
      n+=w*w;
      t.sinc[j<0 ? j+3 : j+2][lane]=w;
    }
    t.sinc[7][lane]=inv*rsqrtf(n);
  }
  if(!energy_only && (threadIdx.x/32)==(blockDim.x>=64 ? 1 : 0)) {
    float c,s;
    __sincosf(lane*(6.28318530718f/32.f),&s,&c);
    float x=c, y=s;
    // Do not replace the phase recurrence by sincos(h*theta).
    #pragma unroll 1
    for(int h=0;h<16;h++) {
      t.rotation[h][lane]=F{x,y};
      float x2=x*c-y*s; y=x*s+y*c; x=x2;
    }
  }
  if((threadIdx.x/32)==(blockDim.x>=96 ? 2 : 0) && lane<16) {
    float w1=0,w2=0,w3=0,nu=0,nb=0,nd=0;
    // Recompute the (at most 16 term) ordered prefix in each lane rather
    // than changing FP32 rounding through a parallel tree reduction.
    #pragma unroll 1
    for(int h=1;h<=int(lane)+1;h++) {
      w1=__expf(-.125f*(h*h-1)); w2=__expf(-.032f*(h*h-1));
      w3=__expf(-.007f*(h*h-1));
      nu+=w1*w1; nb+=w2*w2; nd+=w3*w3;
    }
    t.weight[lane]=make_float4(w1,w2,w3,phase_logfac[lane]);
    t.gain[lane]=make_float4(rsqrtf(nu),rsqrtf(nb),rsqrtf(nd),0.f);
  }
}

DEV F interpolate_cached(const F *z,int q,const PhaseTables &t) {
  int k=(q+16)>>5;
  if(k<4 || k>M-4)return F{0,0};
  unsigned r=(q+16)&31;
  F a=read_z<1>(z,k);
  #pragma unroll
  for(int j=-3;j<=4;j++) if(j) {
    float w=t.sinc[j<0 ? j+3 : j+2][r];
    F b=read_z<1>(z,k+j);
    a.x+=w*b.x;
    a.y+=w*b.y;
  }
  float g=t.sinc[7][r];
  if(k&1) g=-g;
  return F{a.x*g,a.y*g};
}

DEV float ordered_score(F v,unsigned source,int hmax,const PhaseTables &t,
                        unsigned lane,bool energy_only) {
  float u=0,b=0,d=0,E=0,tail=0;
  #pragma unroll 1
  for(int h=1;h<=hmax;h++){
    float a=__shfl_sync(0xffffffff,v.x,source+h-1);
    float f=__shfl_sync(0xffffffff,v.y,source+h-1);
    E+=a*a+f*f;
    float4 w=t.weight[h-1];
    if((h==1 || h==2 || h==4 || h==8 || h==hmax) && E>h)
      tail=fmaxf(tail,E-(h-1)*__logf(E)+w.w);
    if(!energy_only) {
      F p=t.rotation[h-1][lane];
      float v0=a*p.x+f*p.y;
      u+=w.x*v0; b+=w.y*v0; d+=w.z*v0;
    }
  }
  float score=sqrtf(2.f*tail);
  if(!energy_only) {
    float4 g=t.gain[hmax-1];
    float coherent=fmaxf(u*g.x,fmaxf(b*g.y,d*g.z));
    score=fmaxf(score,1.41421356f*coherent);
  }
  return score;
}

__global__ void refine_fast(const F *z,const unsigned *queue,Found25 out,
                            unsigned slot,const unsigned* base,float inv,bool energy_only) {
  unsigned n=*queue;
  unsigned first=blockIdx.x*(blockDim.x/32);
  if(first>=n)return; // uniform across block, before the first barrier
  __shared__ PhaseTables t;
  prepare_phase_tables(t,inv,energy_only);
  __syncthreads();
  const unsigned lane=threadIdx.x&31;
  constexpr int cap=M*32-144;
  for(unsigned i=first+threadIdx.x/32;i<n;i+=gridDim.x*(blockDim.x/32)){
    unsigned item=queue[i+1],k=item>>5;
    for(unsigned mask=item&31;mask;mask&=mask-1) {
      int j=__ffs(mask)-1;
      int center=int(k)<<(5-j), radius=16>>j, step=max(1,4>>j);
      // The endpoints of the requested search range are multiples of 32,
      // so clamping to them always preserves the original trial grid.
      int lo=max(center-radius,out.r.begin[0]*32);
      int hi=min(center+radius,out.r.end[0]*32-1);
      if(lo>hi || lo<=0 || lo>cap)continue;
      int top=min(16,cap/lo);
      int bits=32-__clz(unsigned(top-1)); // ceil(log2(top)), incl. top=1
      int batch=32>>bits, col=lane>>bits;
      int h=1+(lane&((1<<bits)-1));
      float best=-1; int qb=0;
      for(int block=lo;block<=hi;block+=batch*step){
        int q=block+col*step;
        F v={0,0};
        // Columns own contiguous subgroups of harmonic lanes. Multiplying
        // q*h is safe here: the padded subgroup has less than 2*top lanes.
        if(q<=hi && h<=top && q*h<=cap) v=interpolate_cached(z,q*h,t);
        for(int off=0;off<batch;off++) {
          int sample=block+off*step;
          if(sample>hi)break;
          // For q in a window of at most 32 fine bins, cap/q can cross
          // at most one integer in [1,16]. Neighbouring boundaries differ
          // by at least cap/(16*15), so the exact endpoint needs one test.
          int hm=top-int(sample*top>cap);
          if(!hm)continue;
          float score=ordered_score(v,off<<bits,hm,t,lane,energy_only);
          if(score>best){best=score;qb=sample;}
        }
      }
      // Maxima commute across phase and frequency. The original loop takes
      // the first frequency on ties, so explicitly retain the smallest q.
      float overall=warp_max(best);
      if(overall>out.r.threshold) {
        int winner=(best==overall)?qb:0x7fffffff;
        #pragma unroll
        for(int delta=16;delta;delta>>=1)
          winner=min(winner,__shfl_xor_sync(0xffffffff,winner,delta));
        if(!lane) {
          auto pos=atomicAdd(out.count,1ULL);
          if(pos<out.limit)
            out.peaks[pos]={slot+*base,(unsigned)j,winner,overall};
        }
      }
    }
  }
}
