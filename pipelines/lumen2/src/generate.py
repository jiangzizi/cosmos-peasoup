"""Specialize the audited Lumen 1 source. No edits to the baseline tree."""
from pathlib import Path
from hashlib import sha256
src=Path('ref/work/fft25.cu').read_bytes()
if sha256(src).hexdigest()!='06fce18e2c6cc4fcb89f8d08cb8225ead1be19050788a3f49dce96a5044b752a':
    raise RuntimeError('Expected pinned Lumen 1 work/fft25.cu')
code=src.decode()
def sub(a,b):
    global code
    if code.count(a)!=1: raise ValueError(a)
    code=code.replace(a,b)
def swap(a,b,c):
    global code
    i=code.index(a)
    j=code.index(b,i)
    code=code[:i]+c+code[j:]

sub('constexpr unsigned QMAX = 5000000;', 'constexpr unsigned QMAX = 16000000;')
swap('#include "lumen.cuh"', '  Layout t{};', '''#include <stages.cuh>
struct Run25 {
  int config=getenv("LM_CONFIG")?atoi(getenv("LM_CONFIG")):1;
  F *z=alloc<F>(M+2*L);
  unsigned *queue=alloc<unsigned>(M+2), *tmp=alloc<unsigned>(M+2);
  F *edge=alloc<F>(3*L);
''')
sub('F *space = alloc<F>(L * 1536),', 'F *space = (config&8)?z:alloc<F>(L*1536),')
sub('float *x = alloc<float>(N + 2 * PAD), *power = alloc<float>(M + 1);','float *x = alloc<float>(N + 2 * PAD);')
swap('  unsigned char *codes = nullptr;', '  Run25() {','''  F *predictor=nullptr;
  bool allowed=true;
  unsigned char *anchor19_1=nullptr;
''')
sub('    Codes c(f.post);\n    codes = c.ptr;', '')
swap('    col1=chords::prepare<1>(predictor);','  ~Run25() {','''    anchor19_1=chords::prepare_col19<1>(predictor);
    CK(cudaFuncSetAttribute(lumen::columns,cudaFuncAttributeMaxDynamicSharedMemorySize,68352));
    stream.persist(space, L * 1536 * 8, 1);
  }
''')
swap('    for (auto p : {t.tw, t.inc, t.twiddle, space, middle})','    cudaCtxResetPersistingL2Cache();','''    if(space!=z)cudaFree(space);
    for(auto p:{t.tw,t.inc,t.twiddle,z,middle,edge,predictor})cudaFree(p);
    cudaFree(queue);cudaFree(tmp);cudaFree(anchor19_1);
    cudaFree(rare);cudaFree(invalid);cudaFree(upper);cudaFree(x);cudaFree(t.steps);
    cudaFree(hits.peaks);cudaFree(hits.count);cudaFree(bank);cudaFree(position);
''')
swap('  bool use_screen = false;', '  CK(cudaMemsetAsync(b.position,', '''  if(!(sigma>0.f)||!std::isfinite(sigma)||!std::isfinite(mean))return false;
  float inv=1.3535533905932738f/(mean*mean+sigma*sigma);
''')
swap('  if(envelope){','  advance25<<<1, 1, 0, st>>>', '''  if (direct) {
    for(int c=0;c<L;c+=128){
      orbit_direct<128,8,0,32><<<1024,256,0,st>>>(b.x+PAD,b.space,b.bank,b.t.tw,dt,1./dt,c,b.position);
      orbit_next<128,8,32,true><<<512,512,65536,st>>>(b.space,b.middle,b.t.tw,b.t.twiddle,b.t.inc,c);
    }
  } else {
    pair160<64,32,0,0,1,1>(b.x+PAD,b.middle,b.space,b.t,st,b.position);
  }
  for(int i=0;i<Depth;i++)
    lumen::detect(b.z,b.middle+i*M,b.t.tw,b.predictor,b.anchor19_1,b.edge,
                  b.upper,b.tmp,b.queue,b.hits,i,b.position,inv,st,b.config);
''')
swap('  if(envelope && copy(b.invalid,1)[0])','  const auto total_hits', '')
Path('build/fast.cu').write_text(code)
