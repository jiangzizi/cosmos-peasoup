// Exercise the real optimized CPU condition against its unoptimized
// predecessor, especially on both floating-point neighbors of each bound.
#include <cstdio>
#include <stdexcept>
#include <random>
#include <cmath>
#include <algorithm>
#include <vector>
#include <limits>
#include "../ref/x25/include/transforms/distiller.hpp"
struct Check {
  std::vector<bool> unique;
  bool keep_related=false,fractional_harms=true;
  float tolerance=.0001f,max_harm=16.f;
  int size;
  void fast(std::vector<Candidate>& cands,int idx) {
    int ii;
    double upper_tol=1+tolerance,lower_tol=1-tolerance;
    double fundi_freq=cands[idx].freq,freq,ratio;
    #include "../src/ratios.inc"
    throw std::runtime_error("Not on fast path");
  }
  void run(std::vector<Candidate>& a){
    size=int(a.size());
    unique.assign(size,true);
    fast(a,0);
    double lo=1-tolerance,hi=1+tolerance,f0=a[0].freq;
    for(int i=1;i<size;i++) {
      bool keep=true;
      double f=a[i].freq;
      for(int j=1;j<=16;j++) for(int k=1;k<=(1<<a[i].nh);k++) {
        double r=k*f/(j*f0);
        if(r>lo && r<hi)keep=false;
      }
      if(keep!=unique[i])throw std::runtime_error("Fractional distillation mismatch");
    }
  }
};
int main(){
  std::mt19937 rng(161802);
  Check c;
  size_t tests=0;
  for(float tol:{.0001f,.00009999f,.000001f,1e-8f}) {
    c.tolerance=tol;
    for(int i=1;i<=15;i++){
      std::vector<Candidate> a(1);
      double f0=a[0].freq=.1f+(rng()%1000000)*.001f;
      auto add=[&](float f,int h) {a.emplace_back();a.back().freq=f;a.back().nh=h;};
      for(int h=0;h<5;h++){
        for(int j=1;j<=16;j++)for(int k=1;k<=16;k++)for(double d:{1.-double(tol),1.,1.+double(tol)}){
          float f=f0*j/k*d;
          add(f,h);add(std::nextafter(f,0.f),h);add(std::nextafter(f,INFINITY),h);
        }
        for(int r=0;r<1000;r++)add(float(f0*((rng()%2000000)*1e-5)),h);
      }
      c.run(a);tests+=a.size()-1;
    }
  }
  printf("CPU fraction comparisons %zu mismatches 0\n",tests);
}
