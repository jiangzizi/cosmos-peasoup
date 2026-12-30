// Runtime cross-check of the unmodified production CUDA object. GNU ld wraps
// the host entry only; no instrumentation is inserted into the GPU kernels.
#include <api25.hpp>
#include <cstdio>
#include <cstring>
#include <stdexcept>
using Peaks = std::vector<Peak25>;
using Trials = std::vector<Trial25>;
static_assert(sizeof(Peak25)==16);
bool audited_result(const float*,double,float,float,const Trials&,Ranges25,Peaks&);
bool actual(const float*,double,float,float,const Trials&,Ranges25,Peaks&) asm("__real_" SEARCH_LABEL);
bool both(const float*,double,float,float,const Trials&,Ranges25,Peaks&) asm("__wrap_" SEARCH_LABEL);
bool both(const float *x,double dt,float mean,float sigma,
          const Trials& trials,Ranges25 r,Peaks& hits){
    static thread_local unsigned sequence=0;
    fprintf(stderr,"NATIVE_START sequence=%u n=%zu dt=%a mean=%a sigma=%a\n",sequence,trials.size(),dt,mean,sigma);
    if(!actual(x,dt,mean,sigma,trials,r,hits))
        throw std::runtime_error("Production object rejected this input");
    fprintf(stderr,"NATIVE_STOP sequence=%u n=%zu records=%zu\n",sequence,trials.size(),hits.size());
    Peaks truth;
    if(!audited_result(x,dt,mean,sigma,trials,r,truth))
        throw std::runtime_error("Auditor rejected this input");
    if(truth.size()!=hits.size())throw std::runtime_error("Different number of peaks");
    if(!hits.empty() && std::memcmp(hits.data(),truth.data(),hits.size()*sizeof(Peak25))){
        for(size_t i=0;i<hits.size();++i){
            if(std::memcmp(&hits[i],&truth[i],sizeof(Peak25))){
                const auto &a=hits[i],&b=truth[i];
                fprintf(stderr,"DIFFERENCE sequence=%u index=%zu fast=(%u,%u,%d,%a) auditor=(%u,%u,%d,%a)\n",
                  sequence,i,a.trial,a.fold,a.bin,a.power,b.trial,b.fold,b.bin,b.power);
                break;
            }
        }
        throw std::runtime_error("Different raw-record bytes");
    }
    fprintf(stderr,"NATIVE_VERIFIED sequence=%u n=%zu records=%zu bytes=%zu\n",
        sequence++,trials.size(),hits.size(),hits.size()*sizeof(Peak25));
    return true;
}
