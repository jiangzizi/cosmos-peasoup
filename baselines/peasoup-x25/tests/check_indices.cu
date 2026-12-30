#include "../src/fft25.cu"

#include <fstream>
using namespace fft25;
// Use the same address code as the production fallback. Materialize
// first so the comparison executes in a separate kernel and layout.
__global__ void materialize(unsigned *addresses, const Orb *bank, double dt,double inv,unsigned off) {
  constexpr int W=128,R=8;
  unsigned lane = (blockIdx.x * blockDim.x + threadIdx.x) % W,
           tile = (blockIdx.x * blockDim.x + threadIdx.x) / W, g = tile % R;
  unsigned row = tile / R, col = off + lane;

  const Orb q = bank[g];
#pragma unroll 4
  for (int j=0;j<16;++j) {
    unsigned t = row + 256*j;
    int i = 2*(t*L+col);
    unsigned long ia=direct_index(q,i,dt,inv);
    ++i;
    unsigned long ib=direct_index(q,i,dt,inv);

    addresses[g*N+i-1] = ia<N ? unsigned(ia) : N;
    addresses[g*N+i] = ib<N ? unsigned(ib) : N;
  }
}
__global__ void compare_indices(const int *steps,const Orb *bank,double dt,double inv,
                                unsigned long long *errors,const unsigned *exact) {
  unsigned id=blockIdx.y;
  int i=threadIdx.x+blockIdx.x*blockDim.x;
  unsigned index;
  if (exact) index=exact[id*N+i];
  else {
    int packed=steps[quartet((id*8+((i>>10)&7))*4096+(i>>13))];
    int2 pair=carry_pair(packed,i&~1);
    index=(i&1)?pair.y:pair.x;
  }
  Orb o=bank[id];
  unsigned long full=__double2ull_rn(i+(o.a*sin(o.n*(i*dt)-o.p)*inv-o.z));
  if ((exact && index>N) || (index<N?index:N)!=(full<N?full:N)) atomicAdd(errors,1ULL);
}
int main(int argc,char **argv) {
  if (argc!=3) return 2;
  const unsigned requested=std::stoul(argv[2]);
  if (!requested || requested%Depth) return 2;
  const double dt=double(float(.000306242990654)), inv=1./dt;
  std::ifstream file(argv[1]);
  auto bank=alloc<Orb>(32);
  auto steps=alloc<int>(32*32768);
  auto flags=alloc<int>(4);
  auto rare=alloc<int>(1+32*32768);
  auto exact=alloc<unsigned>(size_t(N)*Depth);
  auto errors=alloc<unsigned long long>(1);
  CK(cudaMemset(errors,0,8));
  unsigned trials=0,fallbacks=0;
  while (trials<requested) {
    std::vector<Orb> src(std::min(20000u,requested-trials));
    for (auto &o:src) {
      if (!(file>>o.n>>o.a>>o.p)) return 3;
      if (!(fabs(o.n)<=0.0003 && fabs(o.a)<=3.01 && fabs(o.p)<6.4)) return 4;
      o.z=-o.a*sin(o.p)*inv;
    }
    auto order=reorder25(src,dt,Depth);
    for (unsigned j=0;j<src.size();j+=32) {
      Orb buf[32];
      unsigned count=std::min(32u,unsigned(src.size()-j));
      for (int k=0;k<count;++k) buf[k]=src[order.at(j+k)];
      CK(cudaMemcpy(bank,buf,count*sizeof(Orb),cudaMemcpyHostToDevice));
      CK(cudaMemset(flags,0,16));
      prepare_steps(steps,rare,bank,dt,count,nullptr,flags,true);
      auto marked=copy(flags,count/8);
      for (int k=0;k<count;k+=8) {
        bool direct=marked.at(k/8)!=0;
        if (direct) {
          ++fallbacks;
          printf("direct_indices group=%u rows_1based=", (trials+j+k)/8);
          for(int m=0;m<8;++m) printf("%s%u",m?",":"",1+trials+order[j+k+m]);
          puts("");
          CK(cudaMemset(exact,0xff,size_t(Depth)*N*4));
          for (unsigned col=0;col<L;col+=128)
            materialize<<<1024,256>>>(exact,bank+k,dt,inv,col);
          CK(cudaGetLastError());
        }
        compare_indices<<<dim3(N/256,8),256>>>(steps+k*32768,bank+k,dt,inv,errors,direct?exact:nullptr);
        CK(cudaGetLastError());
      }
    }
    trials+=src.size();
    fprintf(stderr,"completed=%u direct_groups=%u mismatches=%llu\n",trials,fallbacks,copy(errors,1)[0]);
  }
  std::string leftover;
  if (file>>leftover) return 5;
  auto v=copy(errors,1)[0];
  printf("templates=%u samples=%llu index_mismatches=%llu direct_groups=%u normal_groups=%u\n",trials,1ULL*trials*N,v,fallbacks,trials/8-fallbacks);
  return trials!=requested || v ? 1 : 0;
}
