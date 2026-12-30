// A pair (X[k], X[M-k]) stays coalesced in the column FFT lane order.
// For column 2048 only the low representative is canonical. The high
// representative at column zero is used only for the Nyquist bin.
DEV unsigned slot_r(unsigned r){return (r&0x700u)*2+2*(r&255)+(r>>11);}
DEV unsigned unslot_r(unsigned x){return ((x>>1)&2047)+(x&1)*2048;}
template<int Layout> DEV F read_z(const F *z,unsigned k) {
  if constexpr(!Layout)return z[k];
  bool rev=(k&4095)>2048 || k==M;
  unsigned i=rev?M-k:k;
  return z[2*((i&4095)*L+slot_r(i>>12))+unsigned(rev)];
}
__global__ void zero_col(const F *border,const F *phase,F *z) {
  unsigned r=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned k=r*L;
  F hi,lo=powerpair(border[L+r],border[L+((-r)&4095)],decode160<3>(phase,k),hi,!r);
  reinterpret_cast<float4*>(z)[slot_r(r)]={lo.x,lo.y,hi.x,hi.y};
}
__global__ __launch_bounds__(512,1)
void columns(const F *__restrict__ input,const F *__restrict__ tw,
             const unsigned char *__restrict__ codes,float4 *__restrict__ z,
             unsigned offset) {
  unsigned t=threadIdx.x,side=t&1,id=t>>1,idx=side?255-id:id;
  unsigned firstSide=(t>>5)&1,firstId=(t>>6)*32+(t&31);
  extern __shared__ float4 shared_columns[];
  F *sm=reinterpret_cast<F*>(shared_columns);
  const F *seed=reinterpret_cast<const F*>(codes)+chords::ColumnWords;
  F *lastTw=sm+259*32;
  if(t<256)lastTw[t]=tw[4096+t];
  {
    unsigned c=1+offset+blockIdx.x,col=firstSide?L-c:c;
    F a[16];
    #pragma unroll
    for(int m=0;m<16;m++)a[m]=__ldcs(input+col*L+firstId+256*m);
    __syncthreads();
    chords::mix_column19<1,259,22>(a,tw,lastTw,sm,firstId,firstSide,idx,side);
    fft16(a);
    const auto word=__ldg(reinterpret_cast<const unsigned long long*>(codes+(c-1)*L+id*16+side*8));
    #pragma unroll
    for(int m=0;m<8;m++) {
      unsigned row=id+256*(m+8*side),k=row*L+c;
      F sent=side?a[15-m]:a[m+8],own=side?a[7-m]:a[m];
      F other={__shfl_xor_sync(0xffffffff,sent.x,1),__shfl_xor_sync(0xffffffff,sent.y,1)};
      F w=chords::exact_col19<1>(__ldg(seed+m*512+t),unsigned(word>>(8*m)),k);
      F hi,lo=powerpair(side?other:own,side?own:other,w,hi,false);
      unsigned address=c*L+512*m+t;
      float4 v={lo.x,lo.y,hi.x,hi.y};
      z[address]=v;
    }
  }
}
// Boundaries of the conjugate halves differ from the uniform stride.
// Compute the six neighborhoods directly from the canonical coefficients.
__global__ void border_tags(const F* z,unsigned char* tags,float inv){
  unsigned r=blockIdx.x*blockDim.x+threadIdx.x;
  #pragma unroll
  for(int d=-1;d<=1;d++) {
    unsigned k=r*L+2048+d;
    tags[k]=scan_tag(strength(read_z<1>(z,k),read_z<1>(z,k-1),read_z<1>(z,k+1),inv));
    k=(r*L+d)&(M-1);
    tags[k]=scan_tag(strength(read_z<1>(z,k),read_z<1>(z,k?k-1:0),read_z<1>(z,k+1),inv));
  }
  if(!r)tags[M]=scan_tag(strength(read_z<1>(z,M),read_z<1>(z,M-1),read_z<1>(z,M),inv));
}
__global__ void align_columns(const float4 *z,unsigned char *tags,float inv,unsigned offset){
  constexpr int W=32;
  __shared__ unsigned sm[W][33];
  unsigned x=threadIdx.x&31,y=threadIdx.x/32;
  unsigned col=offset+(blockIdx.x/128)*W,row=(blockIdx.x%128)*32;
  #pragma unroll
  for(int j=0;j<W;j+=8) {
    unsigned c=col+y+j;
    unsigned i=c*L+row+x;
    unsigned v=0;
    {
      float4 a=z[i],l=z[c?i-L:i],r=z[i+L];
      v=scan_tag(strength({a.x,a.y},{l.x,l.y},{r.x,r.y},inv))+
        256u*scan_tag(strength({a.z,a.w},{l.z,l.w},{r.z,r.w},inv));
    }
    sm[y+j][x]=v;
  }
  __syncthreads();
  #pragma unroll
  for(int j=0;j<W;j+=8) {
    unsigned r=unslot_r(row+y+j),k=r*L+col+x,v=sm[x][y+j];
    tags[k]=v;
    if(col+x)tags[M-k]=v>>8;
  }
}

// A row thread consumes eight neighboring pairs. Each pair is loaded once
// within the thread. Both 64-bit tag sequences are aligned after reflection.
__global__ void stripe(const float4 *__restrict__ z,unsigned char *__restrict__ tags,
                       float inv,unsigned offset,unsigned limit) {
  __shared__ uint4 tile[8][33];
  unsigned x=threadIdx.x&31,y=threadIdx.x>>5;
  unsigned col=offset+(blockIdx.x>>7)*64,row=(blockIdx.x&127)*32;
  unsigned c=col+8*y,i=c*L+row+x;
  float4 a[11];
  #pragma unroll
  for(int j=0;j<11;j++){
    unsigned t=min(limit,unsigned(int(c)+j-1));
    if(!j&&!c)t=0;
    a[j]=z[t*L+row+x];
  }
  uint4 v={0,0,0,0};
  #pragma unroll
  for(int j=0;j<8;j++){
    unsigned lo=scan_tag(strength({a[j+1].x,a[j+1].y},{a[j].x,a[j].y},{a[j+2].x,a[j+2].y},inv));
    unsigned hi=scan_tag(strength({a[j+2].z,a[j+2].w},{a[j+1].z,a[j+1].w},{a[j+3].z,a[j+3].w},inv));
    if(j<4){v.x|=lo<<(8*j);v.w|=hi<<(24-8*j);}
    else {v.y|=lo<<(8*(j-4));v.z|=hi<<(56-8*j);}
  }
  tile[y][x]=v;
  __syncthreads();
  unsigned a0=threadIdx.x>>3, b=threadIdx.x&7;
  v=tile[b][a0];
  unsigned k=unslot_r(row+a0)*L+col+b*8;
  reinterpret_cast<uint2*>(tags)[k/8]={v.x,v.y};
  reinterpret_cast<uint2*>(tags)[(M-k-8)/8]={v.z,v.w};
}

// The reflected sample at the end of a stripe needs column c+1.
__global__ void join_stripes(const F* z,unsigned char *tags,float inv,unsigned slice) {
  unsigned r=(blockIdx.x%16)*256+threadIdx.x;
  unsigned i=M-r*L-slice*(1+blockIdx.x/16);
  tags[i]=scan_tag(strength(read_z<1>(z,i),read_z<1>(z,i-1),read_z<1>(z,i+1),inv));
}
