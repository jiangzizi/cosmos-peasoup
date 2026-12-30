// Link the unchanged detector objects with --wrap, intercept only at the
// existing synchronous search25 ABI. A return record is 16 bytes.
#include "api25.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <cstring>
#include <vector>
#include <unistd.h>
#define ARGS const float* series,double dt,float mean,float sigma,const std::vector<Trial25>& bank,Ranges25 ranges,std::vector<Peak25>& records
#define CALL series,dt,mean,sigma,bank,ranges,records
extern "C" bool original(ARGS) asm("__real__Z8search25PKfdffRKSt6vectorI7Trial25SaIS2_EE8Ranges25RS1_I6Peak25SaIS8_EE");
extern "C" bool capture(ARGS) asm("__wrap__Z8search25PKfdffRKSt6vectorI7Trial25SaIS2_EE8Ranges25RS1_I6Peak25SaIS8_EE");
extern "C" bool capture(ARGS){
    static_assert(sizeof(Peak25)==16);
    bool ok=original(CALL);
    auto dir=std::getenv("RAW_DIR");
    if(!ok || !dir)return ok;
    unsigned u,v;
    std::memcpy(&u,&mean,4);std::memcpy(&v,&sigma,4);
    // Identify the DM by its numerical calibration, so the order in which
    // the workers finish does not enter the comparison. Reject collisions.
    char id[80];
    std::snprintf(id,sizeof(id),"/%08x_%08x.raw",u,v);
    std::string path=std::string(dir)+id;
    auto file=std::fopen(path.c_str(),"wbx");
    if(!file)throw std::runtime_error("Failed to create unique raw output");
    if(std::fwrite(records.data(),16,records.size(),file)!=records.size() || std::fclose(file))
        throw std::runtime_error("Short raw dump");
    return true;
}
