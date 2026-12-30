"""Generate Lumen from the pinned X-25 checkout without changing the original."""
import hashlib
from pathlib import Path
import sys
root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
def read(file, sha):
    data=(root / 'src' / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Unexpected X-25 source for {file}')
    return data.decode()

def patch(find, replace):
    global code
    if code.count(find)!=1:
        raise ValueError(f'Ambiguous patch: {find}')
    code=code.replace(find,replace)

code=read('fft25.cu','a48deee7c83653306dae2d234baf36e6509a13470f3a0c4edd230664af688ea3')
patch('unsigned char *upper, unsigned groupSlot) {','unsigned char *upper, unsigned groupSlot, F *zout) {')
p=code.index('  store_power(out, upper, k, normp(lo, left, mean, sigma));')
e=code.index('\n}',p)
code=code[:p]+'''  zout[k]=lo;
  if (offset+l || !k) zout[M-k]=hi;
  if (offset+l==2047) zout[k+1]=lp[rot*G+tid+2];'''+code[e:]
patch('struct Run25 {','#include "lumen.cuh"\nstruct Run25 {\n  lumen::Scratch lumen_data;')
patch('bool use_screen = range.threshold >= 8.0f && !getenv("PS25_NOSCREEN");',
      'bool use_screen = false; // the bound is valid only for the old statistic')
patch('power, off, mean, sigma, upper, halo_slot);','power, off, mean, sigma, upper, halo_slot,b.lumen_data.z);')
patch('peaks25<<<M/256+1,256,0,tail>>>(power,b.hits,i,b.position,nullptr);',
      'lumen::run(b.lumen_data,power,b.hits,i,b.position,mean,sigma,tail);')
(out/'fft25.cu').write_text(code)
code=read('pipeline_multi.cu','c80a9bbf7c1b979541438e2eafff33fc86f375a3d062564a5fe29c10542969a4')
patch('cand_finder.unpack25(trial,records,cursor,kk,d_pspec.get_nbins(),d_pspec.get_bin_width());',
      '''while(cursor<records.size() && records[cursor].trial==kk){
                    auto peak=records[cursor++];
                    float freq=float(double(peak.bin)/(32.*size*tsamp));
                    trial.cands.emplace_back(trial.dm,trial.dm_idx,0,0,trial.n,trial.a1,
                                             trial.phi,0,0,peak.fold,peak.power,freq);
                  }''')
patch('std::cerr<<"FFT25 unsupported configuration, using the complete fallback."<<std::endl;',
      'throw std::runtime_error("Unsupported Lumen configuration or exhausted peak buffer");')
patch('  cands = harm_still.distill(cands);','''  cands = harm_still.distill(cands);
  if(!std::getenv("LUMEN_RAW")){
    // Coincident mid-observation frequencies across different orbit tracks.
    // Suppress only at export, keeping the actual winning orbital parameters.
    std::vector<std::pair<double,double>> keep;
    std::vector<Candidate> filtered;
    double T=args.size*file_owner->get_tsamp();
    for (auto &x: cands){
      double mid=x.freq/(1+x.n*x.a1*std::cos(x.n*T/2-x.phi));
      bool duplicate=false;
      for(auto &p:keep)
        if(std::abs(p.first-mid)<std::max(5./T,2.e-5*mid) && std::abs(p.second-x.dm)<=.75){
          duplicate=true;break;
        }
      if(duplicate)continue;
      keep.emplace_back(mid,x.dm);
      filtered.emplace_back(std::move(x));
      if(filtered.size()>=args.limit) break;
    }
    cands=std::move(filtered);
  }''')
patch('  if (!read_cmdline_options(args,argc,argv)) return 1;', '''  if (!read_cmdline_options(args,argc,argv)) return 1;
  if(args.size!=(1u<<25) || args.nharmonics!=4 || !args.single_precision_harmonic_sums ||
     !(args.min_freq>=.01f && args.min_freq<args.max_freq && args.max_freq<=1600) ||
     args.keplerian_tb_file=="none" || args.no_search || args.min_snr<=0 ||
     args.limit<=0 || args.exact_resampler || std::getenv("PS25_ORIGINAL"))
    throw std::runtime_error("Lumen requires FFT25, FP32 -n 4, nearest circular search");
  std::cerr<<"Lumen v1 energy_only="<<(std::getenv("LUMEN_ENERGY_ONLY")!=nullptr)
           <<" raw="<<(std::getenv("LUMEN_RAW")!=nullptr)<<std::endl;''')
patch('    elliptical_orbit_search = true;', '    throw std::runtime_error("Lumen needs 3-column circular templates");')
patch('#include <utils/output_stats.hpp>', '#include "output_lumen.hpp"')
patch('        if (keplerian_tb) {','''        if(!keplerian_tb || keplerian_tb->get_n().empty()) throw std::runtime_error("Lumen requires -K");
        if (keplerian_tb) {''')
(out/'pipeline_multi.cu').write_text(code)
code=read('../include/utils/output_stats.hpp','f439b799ca603678396031df084e4a0374e1ae477ee5be90faad68810beb979b')
patch('    search_options.append(XML::Element("min_snr",args.min_snr));','''    search_options.append(XML::Element("min_snr",args.min_snr));
    search_options.append(XML::Element("detector",std::string("Lumen-1")));
    search_options.append(XML::Element("snr_field",std::string("ranking_score")));
    search_options.append(XML::Element("nh_field",std::string("log2_seed_depth")));
    search_options.append(XML::Element("energy_only",int(std::getenv("LUMEN_ENERGY_ONLY")!=nullptr)));
    search_options.append(XML::Element("midpoint_clustering",int(!std::getenv("LUMEN_RAW"))));''')
(out/'output_lumen.hpp').write_text(code)
