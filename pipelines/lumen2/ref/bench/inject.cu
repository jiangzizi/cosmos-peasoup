// nvcc -std=c++17 -O3 -arch=sm_89 bench/inject.cu -o inject
// SIGPROC injection for the paired FFT25 benchmark. No catalogue inputs.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using byte_t = unsigned char;
using u64 = unsigned long long;
constexpr int N = 1 << 25, C = 128, T = 256, B = N / T, Pairs = N / 32;
constexpr double dt0 = .000306242990654;
__constant__ int lag[C];
struct Pulse { double f, phase, duty, ratio, offset, snr, n, a, phi; };
void check(bool b, const std::string& msg) { if (!b) throw std::runtime_error(msg); }
void gpu(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class A> A* allocate(size_t n) {
    A* ptr = nullptr;
    gpu(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(A)*n));
    return ptr;
}
struct Header {
    double dt=0, f0=0, df=0;
    int channels=0, bits=0, nifs=0, is_signed=0, samples=0;
    size_t samples_offset=0;
    std::vector<byte_t> data;
    template<class A> A get(std::ifstream& in) {
        A v;
        check(bool(in.read(reinterpret_cast<char*>(&v),sizeof v)), "short header");
        return v;
    }
    std::string key(std::ifstream& in) {
        int n=get<int>(in);
        check(n>=0 && n<=4096, "bad header string");
        std::string s(n,' ');
        check(bool(in.read(s.data(),n)), "short header field");
        return s;
    }
    explicit Header(std::ifstream& in) {
        check(key(in)=="HEADER_START", "not SIGPROC");
        const std::set<std::string> floats={"az_start","za_start","src_raj","src_dej","tstart","period","refdm"};
        const std::set<std::string> ints={"telescope_id","machine_id","data_type","ibeam","nbeams","barycentric","pulsarcentric","nbins","npuls"};
        while (true) {
            check(in.tellg()<65536, "header too large");
            auto k=key(in);
            if (k=="HEADER_END") break;
            if (k=="source_name" || k=="rawdatafile") key(in);
            else if (k=="tsamp") dt=get<double>(in);
            else if (k=="fch1") f0=get<double>(in);
            else if (k=="foff") df=get<double>(in);
            else if (k=="nchans") channels=get<int>(in);
            else if (k=="nbits") bits=get<int>(in);
            else if (k=="nifs") nifs=get<int>(in);
            else if (k=="signed") is_signed=get<byte_t>(in);
            else if (k=="nsamples") { samples_offset=size_t(in.tellg()); samples=get<int>(in); }
            else if (floats.count(k)) get<double>(in);
            else if (ints.count(k)) get<int>(in);
            else throw std::runtime_error("unknown header key "+k);
        }
        check(channels==C && bits==8 && nifs==1 && !is_signed &&
              std::abs(dt-dt0)<1.e-12 && std::abs(f0-1708.5517578125)<1.e-5 && std::abs(df+6.6875)<1.e-6,
              "unexpected dimensions or sampling grid");
        data.resize(size_t(in.tellg()));
        in.seekg(0);
        check(bool(in.read(reinterpret_cast<char*>(data.data()),data.size())), "cannot read header");
    }
};
std::vector<Pulse> read_pulses(const char* path) {
    std::ifstream in(path); check(in.good(), "cannot read injection list");
    std::vector<Pulse> pulses;
    for (std::string line;std::getline(in,line);) {
        if (line.find_first_not_of(" \t\r")==std::string::npos) continue;
        Pulse p{}; std::string extra; std::istringstream s(line);
        check(bool(s>>p.f>>p.phase>>p.duty>>p.ratio>>p.offset>>p.snr>>p.n>>p.a>>p.phi) && !(s>>extra), "expected nine numbers per line");
        check(p.f>=1 && p.f<=1000 && p.duty>=.001 && p.duty<=.35 && p.ratio>=0 && p.ratio<=2 &&
              p.snr>0 && p.snr<=10000 && std::abs(p.n)<=.0003 && std::abs(p.a)<=3.01 &&
              std::abs(p.phi)<6.4 && std::abs(p.phase)<=10 && std::abs(p.offset)<=10, "invalid pulse parameters");
        pulses.push_back(p);
    }
    check(in.eof() && !pulses.empty(), "empty or incomplete list");
    return pulses;
}
// Each warp reads a pair of adjacent time samples, separated from the next pair by 32.
__global__ void difference(const byte_t* raw, int* samples) {
    int j = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane=threadIdx.x%32;
    if (j>=Pairs) return;
    int t=j*32+((j*17)%31), v=0;
    #pragma unroll
    for (int c=lane;c<C;c+=32) {
        size_t i=size_t(t+lag[c])*C+c;
        v+=int(raw[i+C])-int(raw[i]);
    }
    for (int i=16;i>0;i/=2) v+=__shfl_down_sync(0xffffffff,v,i);
    if (!lane) samples[j]=v;
}
// Invert u = t + a[sin(n t - phi) + sin(phi)] at the two edges of
// each block. The interpolation error is < 0.3 ns over the supported bank.
__device__ double emission(double u, Pulse p) {
    double t=u;
    for (int i=0;i<5;++i) t=u-p.a*(sin(p.n*t-p.phi)+sin(p.phi));
    return t;
}
// Integrate a unit-peak periodic Gaussian over one sample. Include the
// nearest periodic image on each side to avoid a boundary at phase zero.
__device__ float profile(double phase, float h, float b) {
    float x=fabsf(float(phase-nearbyint(phase)));
    if (b*(x-h)>5.f) return 0.f;
    float v=erff(b*(x+h))-erff(b*(x-h));
    if (b*(1.f-x-h)<5.f) v+=erff(b*(1.f-x+h))-erff(b*(1.f-x-h));
    if (b*(1.f+x-h)<5.f) v+=erff(b*(1.f+x+h))-erff(b*(1.f+x-h));
    return v*(.443113462726379f/(b*h));
}
template<bool Audit>
__global__ void waveform(Pulse p,double dt,float* one,const float* sum,const int* actual,double2* partial,double mu) {
    __shared__ double edges[2], x[T], y[T];
    int j=threadIdx.x, i=blockIdx.x*T+j;
    if (j<2) edges[j]=emission((blockIdx.x*T + j*T)*dt,p);
    __syncthreads();
    double step=(edges[1]-edges[0])/T;
    double a=p.f*(edges[0]+j*step)-p.phase;
    float h=float(.5*p.f*step), b=float(1.6651092223153955/p.duty);
    double v=profile(a,h,b);
    if (p.ratio) v+=p.ratio*profile(a-p.offset,h,b);
    v=double(float(v));
    if constexpr(Audit) {
        x[j]=(v-mu)*actual[i];
        y[j]=(v-mu)*(actual[i]-double(C)*sum[i]);
    } else {
        one[i]=float(v);
        x[j]=v; y[j]=v*v;
    }
    __syncthreads();
    for (int w=T/2;w;w/=2) {
        if (j<w) { x[j]+=x[j+w]; y[j]+=y[j+w]; }
        __syncthreads();
    }
    if (j==0) partial[blockIdx.x]=make_double2(x[0],y[0]);
}
__global__ void accumulate(const float* one,float* sum,double mu,double scale) {
    int i=blockIdx.x*T+threadIdx.x;
    sum[i]+=float((one[i]-mu)*scale);
}
__device__ u64 mix64(u64 x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
__global__ void inject(byte_t* raw,size_t bytes,const float* sum,int* actual,u64 seed,u64* clipped) {
    size_t i=size_t(blockIdx.x)*T+threadIdx.x;
    if (i>=bytes) return;
    int t=int(i/C)-lag[i%C];
    if (t<0 || t>=N) return;
    float s=sum[t];
    int q=__float2int_rd(s);
    // Counter-based rounding. Mix the seed separately to avoid shifted streams.
    unsigned r=unsigned(mix64(i+mix64(seed))>>32);
    q+=double(r)*0x1.0p-32 < double(s)-q;
    if (q==0) return;
    int old=raw[i], now=old+q;
    if (now<0 || now>255) { atomicAdd(clipped,1ULL); now=now<0?0:255; }
    raw[i]=byte_t(now);
    atomicAdd(actual+t,now-old);
}
double2 reduce_host(double2* partial) {
    std::vector<double2> tmp(B);
    gpu(cudaGetLastError());
    gpu(cudaMemcpy(tmp.data(),partial,sizeof(double2)*B,cudaMemcpyDeviceToHost));
    double2 s={0,0};
    for(auto a:tmp) { s.x+=a.x; s.y+=a.y; }
    return s;
}
int median(std::vector<int>& a) {
    auto mid=a.begin()+a.size()/2;
    std::nth_element(a.begin(),mid,a.end());
    return *mid;
}
void write_all(int fd,const byte_t* p,size_t n) {
    while(n) {
        ssize_t k=::write(fd,p,n);
        if (k<0 && errno==EINTR) continue;
        check(k>0,"output write failed");
        p+=k; n-=k;
    }
}
void save(const std::string& dst,const Header& h,byte_t* raw,size_t bytes,std::vector<byte_t>& buf) {
    std::string tmp=dst+".tmp.XXXXXX";
    int fd=::mkstemp(tmp.data());
    check(fd>=0,"cannot create temporary file");
    try {
        write_all(fd,h.data.data(),h.data.size());
        for(size_t pos=0;pos<bytes;pos+=buf.size()) {
            size_t n=std::min(buf.size(),bytes-pos);
            gpu(cudaMemcpy(buf.data(),raw+pos,n,cudaMemcpyDeviceToHost));
            write_all(fd,buf.data(),n);
        }
        int rc=::close(fd); fd=-1;
        check(rc==0,"output close failed");
        check(::link(tmp.c_str(),dst.c_str())==0,"cannot publish output (destination exists or link failed)");
        check(::unlink(tmp.c_str())==0,"temporary file cleanup failed");
    } catch(...) {
        if (fd>=0) ::close(fd);
        ::unlink(tmp.c_str());
        throw;
    }
}
int main(int argc,char** argv) try {
    check(argc==6,"usage: inject ORIGINAL.fil DEST.fil DM seed injections.txt");
    struct stat st{};
    check(::lstat(argv[2],&st)!=0 && errno==ENOENT, "destination exists or inaccessible");
    size_t end;
    float dm=std::stof(argv[3],&end);
    check(!argv[3][end] && dm>=0 && dm<1000, "invalid DM");
    u64 seed=std::stoull(argv[4],&end);
    check(!argv[4][end] && argv[4][0]!='-', "invalid seed");
    auto pulses=read_pulses(argv[5]);
    std::ifstream in(argv[1],std::ios::binary); check(in.good(),"input unavailable");
    Header hdr(in);
    int delays[C];
    float f0=float(hdr.f0), df=float(hdr.df), dt=float(hdr.dt);
    for (int c=0;c<C;c++) {
        // Same precision and operation order as deps/stream/src/kernels.cuh.
        float a=1.f/(f0+c*df), b=1.f/f0;
        float frac=float(4.15e3/dt*(a*a-b*b));
        delays[c]=int(std::nearbyint(dm*frac));
    }
    int rows=N+*std::max_element(delays,delays+C);
    size_t bytes=size_t(rows)*C;
    check(hdr.samples==0 || hdr.samples>=rows, "short observation");
    if (hdr.samples_offset) std::memcpy(&hdr.data[hdr.samples_offset],&rows,sizeof rows);
    gpu(cudaMemcpyToSymbol(lag,delays,sizeof delays));
    auto raw=allocate<byte_t>(bytes);
    std::vector<byte_t> buf(1<<27);
    for(size_t pos=0;pos<bytes;pos+=buf.size()) {
        size_t n=std::min(buf.size(),bytes-pos);
        check(bool(in.read(reinterpret_cast<char*>(buf.data()),n)),"short input payload");
        gpu(cudaMemcpy(raw+pos,buf.data(),n,cudaMemcpyHostToDevice));
    }
    in.close();
    auto actual=allocate<int>(N);
    difference<<<Pairs*32/T,T>>>(raw,actual);
    gpu(cudaGetLastError());
    std::vector<int> samples(Pairs);
    gpu(cudaMemcpy(samples.data(),actual,Pairs*sizeof(int),cudaMemcpyDeviceToHost));
    int center=median(samples);
    for (auto& v:samples) v=std::abs(v-center);
    int mad=median(samples);
    double noise=mad/(.6744897501960817*std::sqrt(2.));
    check(noise>0,"zero MAD");
    std::cout<<std::setprecision(16)<<"dm="<<dm<<" seed="<<seed<<" dt="<<hdr.dt<<" rows="<<rows
             <<" bytes="<<hdr.data.size()+bytes<<" mad="<<mad<<" sigma_sum="<<noise<<" delays=";
    for(int c=0;c<C;++c) std::cout<<(c?",":"")<<delays[c];
    std::cout<<std::endl;
    auto sum=allocate<float>(N), one=allocate<float>(N);
    auto part=allocate<double2>(B);
    auto clips=allocate<u64>(1);
    gpu(cudaMemset(sum,0,N*sizeof(float)));
    gpu(cudaMemset(actual,0,N*sizeof(int)));
    gpu(cudaMemset(clips,0,sizeof(u64)));
    std::vector<double> mus, norms;
    for (auto p:pulses) {
        waveform<false><<<B,T>>>(p,hdr.dt,one,sum,actual,part,0.);
        auto v=reduce_host(part);
        double mu=v.x/N, norm=std::sqrt(v.y-v.x*mu);
        check(norm>0 && std::isfinite(norm),"degenerate pulse shape");
        double scale=p.snr*noise/(C*norm);
        check(scale<1.e5,"unrepresentable amplitude");
        accumulate<<<B,T>>>(one,sum,mu,scale);
        gpu(cudaGetLastError());
        mus.push_back(mu); norms.push_back(norm);
    }
    inject<<<unsigned((bytes+T-1)/T),T>>>(raw,bytes,sum,actual,seed,clips);
    gpu(cudaGetLastError());
    u64 nclip=0;
    gpu(cudaMemcpy(&nclip,clips,sizeof(u64),cudaMemcpyDeviceToHost));
    std::cout<<"clipped="<<nclip<<" clip_fraction="<<double(nclip)/(double(N)*C)<<std::endl;
    std::cout<<"row,freq_hz,snr_requested,profile_mean,profile_norm,per_channel_scale,snr_delta,snr_rounding\n";
    for (size_t i=0;i<pulses.size();++i) {
        auto p=pulses[i];
        waveform<true><<<B,T>>>(p,hdr.dt,one,sum,actual,part,mus[i]);
        auto v=reduce_host(part);
        std::cout<<i<<','<<p.f<<','<<p.snr<<','<<mus[i]<<','<<norms[i]<<','<<p.snr*noise/(C*norms[i])
                 <<','<<v.x/(noise*norms[i])<<','<<v.y/(noise*norms[i])<<'\n';
    }
    save(argv[2],hdr,raw,bytes,buf);
    std::cout<<"OK pulses="<<pulses.size()<<std::endl;
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"injection failed: "<<e.what()<<std::endl;
    return 1;
}
