"""Build full validation from the selected production source.
Run independent 2^25 FP64 address + cuFFT + FP32 comparisons. No time
is taken from this binary for reporting performance.
"""
from pathlib import Path
import argparse,sys,os
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('out',type=Path)

args=p.parse_args()
src=args.source.read_text()
out=args.out
def edit(s,a,b):
    if s.count(a)!=1:raise ValueError((a,s.count(a)))
    return s.replace(a,b)
def prefix(s,needle,txt):
    return edit(s,needle,txt+needle)
# The audit here materializes the calculated FP32 plane even for points
# omitted in the performance run. Sparse loads always use the same threshold.
src=prefix(src,'static thread_local float *verified_planes = nullptr;', '''static thread_local unsigned char *verified_upper = nullptr;
static thread_local unsigned long long *recon_errors = nullptr;
''')
src=prefix(src,'  audit_instance = &b;', '''  if(!verified_upper) verified_upper=alloc<unsigned char>(size_t(Depth)*(M+1));
  if(!recon_errors) recon_errors=alloc<unsigned long long>(1);
  CK(cudaMemset(recon_errors,0,8));
''')
src=prefix(src,'    // Snapshot every power before', '''    if (!upper) std::abort();
    CK(cudaMemcpyAsync(verified_upper + size_t(i)*(M+1),upper,M+1,cudaMemcpyDeviceToDevice,tail));
''')
if 'emit160<<<' in src:
    if src.count('b.position,cutoff,nullptr);')!=src.count('emit160<<<'):raise ValueError('unexpected call site')
    src=src.replace('b.position,cutoff,nullptr);','b.position,cutoff,recon_errors);')
    if 'certify_envelope<<<' in src:
        if 'unsigned cutoff=envelope?256:32;' not in src or 'power,b.trueQ,nullptr' not in src: raise ValueError('not an exact shadow')
        src=edit(src,'(M+1),upper,M+1,cudaMemcpyDeviceToDevice,tail));','(M+1),b.trueQ,M+1,cudaMemcpyDeviceToDevice,tail));')
    elif 'unsigned write_cutoff=0;' not in src: raise ValueError('inactive snapshot')
# Keep the timed operator unmodified. The separate validation include is derived
# with only memory capture, counter and validation flag changes.
inc=out
inc.write_text(src)
