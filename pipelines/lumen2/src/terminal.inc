// Only applicable to the last, integer-harmonic pass. Keep the original
// score sort, tolerance comparisons, multiplicities and association order.
std::vector<Candidate> distill(std::vector<Candidate>& cands) {
  if (!keep_related || fractional_harms || max_harm!=16.f ||
      !(tolerance>0 && tolerance<1) || cands.size()<128 ||
      std::any_of(cands.begin(),cands.end(),[](const Candidate& x) {
        return !std::isfinite(x.freq) || !(x.freq>0);
      })) return BaseDistiller::distill(cands);
  std::sort(cands.begin(),cands.end(),snr_less_than());
  size=cands.size();
  unique.assign(size,true);
  struct Key {float f; int rank;};
  std::vector<Key> index;
  index.reserve(size);
  for(int i=0;i<size;i++)index.push_back({cands[i].freq,i});
  std::sort(index.begin(),index.end(),[](Key a,Key b){return a.f<b.f;});
  std::vector<int> hits;
  std::vector<Candidate> out;
  const double lo=1-tolerance,hi=1+tolerance;
  for(int i=0;i<size;i++)if(unique[i]){
    hits.clear();
    const double f=cands[i].freq;
    for(int h=1;h<=16;h++){
      double den=h*f;
      auto begin=std::partition_point(index.begin(),index.end(),[&](Key a){return a.f/den<=lo;});
      for(auto it=begin;it!=index.end() && it->f/den<hi;++it)
        if(it->rank>i)hits.push_back(it->rank);
    }
    // A lower-ranked candidate can be related to several roots. Do not
    // filter an already marked child, or move it out while adding it.
    std::sort(hits.begin(),hits.end());
    for(int child:hits){cands[i].append(cands[child]);unique[child]=false;}
    out.push_back(std::move(cands[i]));
  }
  return out;
}
