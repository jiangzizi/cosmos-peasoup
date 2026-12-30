from v3_base import *
from v3_fit import fit
from v3_polish import polish
from mix import streams
import torch as t
def run(mode):
    t.backends.cuda.matmul.allow_tf32=False
    d=D/'harmonic/search'/mode
    rows=read(d/'wide183.csv');bundles={day:streams(day) for day in DAYS}
    out=[];first=[]
    for j,dm in enumerate(DMS):
        q=[r for r in rows if float(r['dm'])==dm]
        if not q:continue
        if (D/'STOP').exists() or (ROOT/'STOP').exists():raise SystemExit(2)
        stamp=d/f'pick{j:02d}.json'
        if stamp.exists():
            p=load(stamp);assert p['sha']==sha(d/'wide183.csv') and p['prog']==sha(__file__)
        else:
            series={day:data(day,mode,j,bundles[day]) for day in DAYS}
            a=[fit(r,series) for r in q]
            p=dict(sha=sha(d/'wide183.csv'),prog=sha(__file__),first=a,second=[polish(r,series) for r in a])
            save(stamp,p)
        out+=p['second'];first+=p['first']
        log(mode,j,len(out),len(rows))
    csvout(d/'fit_wide183.csv',sorted(first,key=lambda v:-v['train']))
    csvout(d/'polish_wide183.csv',sorted(out,key=lambda v:-v['train']))
    log('COMPLETE')
if __name__=='__main__':run(sys.argv[1])
