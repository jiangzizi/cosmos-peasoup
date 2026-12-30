// Reference and indexed implementations over identical input vectors.
// Include the actual production header; the qualified call to the base
// method below forces the old quadratic scan and its virtual condition.
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include "fast_distiller.hpp"
bool equal(const Candidate& a,const Candidate& b) {
  if(a.dm_idx!=b.dm_idx || a.snr!=b.snr || a.freq!=b.freq ||
     a.assoc.size()!=b.assoc.size())return false;
  for(size_t i=0;i<a.assoc.size();++i)if(!equal(a.assoc[i],b.assoc[i]))return false;
  return true;
}
int main(){
  std::mt19937 gen(1419);
  size_t all=0,checks=0;
  for(float tol:{.0001f,.00001f,.1f,.3f,.0000001f})for(int i=0;i<24;++i) {
    std::vector<Candidate> a;
    float unit=.5f+(gen()%100000)*.001f;
    for(int j=0;j<300;j++){
      Candidate c;
      c.snr=gen()%20;
      c.dm_idx=j;
      c.nh=j%5;
      c.freq=unit*(1+gen()%16);
      if(j%5==0)c.freq*=1-tol;
      if(j%5==1)c.freq*=1+tol;
      if(j%5==2)c.freq=std::nextafter(c.freq*(1+tol),0.f);
      if(j%5==3)c.freq=std::nextafter(c.freq*(1-tol),INFINITY);
      if(j%5==4)c.freq=.0001f*(1+gen()%1000000);
      if(j%7==0)c.assoc.emplace_back(c);
      a.emplace_back(c);
    }
    auto b=a;
    HarmonicDistiller ref(tol,16,true,false),fast(tol,16,true,false);
    auto x=ref.BaseDistiller::distill(a);
    auto y=fast.distill(b);
    if(x.size()!=y.size())throw std::runtime_error("root count");
    for(int j=0;j<x.size();j++){
      if(!equal(x[j],y[j]))throw std::runtime_error("tree order");
      ++checks;
    }
    all+=b.size();
  }
  printf("CPU terminal harmonic comparisons %zu output trees %zu mismatches 0\n",all,checks);
}
