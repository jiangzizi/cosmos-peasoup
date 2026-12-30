from pathlib import Path
import hashlib
def verify(p, sha):
    b=Path(p).read_bytes()
    if hashlib.sha256(b).hexdigest()!=sha:raise ValueError(p)
    return b.decode()
x=verify('ref/x25/include/transforms/distiller.hpp','036ad197d750765fc5fb9a58dcee9d53567ca217cf99bafa7c718650cf3162da')
a='    float max_denominator;'
assert x.count(a)==1
Path('build/fast_distiller.hpp').write_text(x.replace(a,a+'\n#include "ratios.inc"'))
main=verify('ref/work/pipeline_multi.cu','496f08b40f2af88fef2573794d14c88c36257f187f67131effb3154c04ebad08')
if main.count('#include <transforms/distiller.hpp>')!=1:raise ValueError('distiller header')
main=main.replace('#include <transforms/distiller.hpp>', '#include "fast_distiller.hpp"')
Path('build/main.cu').write_text(main)
p=Path('build/fast_distiller.hpp')
t=p.read_text()
needle='  HarmonicDistiller(float tol, float max_harm'
if t.count(needle)!=1:raise ValueError('Unexpected HarmonicDistiller definition')
p.write_text(t.replace(needle,'#include "terminal.inc"\n'+needle))
