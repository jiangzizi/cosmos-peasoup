// Only the per-template pass discards the merged candidates. The final
// association pass (which preserves the full tree) uses the original path.
if (!keep_related && fractional_harms && max_harm==16.f &&
    tolerance>0 && tolerance<=.0001f && fundi_freq>0 && std::isfinite(fundi_freq)) {
  struct Fraction { unsigned char j,k; };
  struct Guide {
    Fraction by_ratio[16400]{};
    Guide(){
      // Distinct fractions with numerator and denominator <=16 differ
      // by >=1/240. Each bin covers 1/1024, each possible tolerance band
      // has half-width <=0.001601. Use the exact relevant relative bound
      // and explicitly check that no two reduced fractions share a cell.
      for(int k=1;k<=16;k++) for(int j=1;j<=16;j++){
        double x=1024.*j/k;
        for(int t=int(x*.999899);t<=int(x*1.000101);t++) {
          auto &g=by_ratio[t];
          if(!g.k)g=Fraction{(unsigned char)j,(unsigned char)k};
          else if(g.j*k!=j*g.k) throw std::logic_error("ambiguous fraction bounds");
        }
      }
    }
  };
  static const Guide grid;
  for(ii=idx+1;ii<size;ii++) {
    if(!unique[ii])continue;
    freq=cands[ii].freq;
    double scaled=(freq/fundi_freq)*1024.;
    if(!(scaled>=0 && scaled<16400.))continue;
    auto g=grid.by_ratio[int(scaled)];
    if(!g.k || g.k>(1<<cands[ii].nh))continue;
    // All products here are exact in double: float frequency times an
    // integer <=16. Multiples give the same correctly rounded quotient.
    ratio = g.k*freq/(g.j*fundi_freq);
    if(ratio>lower_tol && ratio<upper_tol)unique[ii]=false;
  }
  return;
}
