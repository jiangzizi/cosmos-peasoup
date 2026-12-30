"""Benchmark-only diagnostics on the training split, never used for discovery."""
from arc_base import *
from arc_micro import grid,tracks,power,DF
from mix import streams
from known import phase
import torch as t
OUT=ROOT/'results'/'veil3'
def run(day):
    assert day in DAYS
    a=load(ROOT/'input/known.json')['observations'][day];bank=grid();b=streams(day)
    R=tracks(day,bank).cpu().numpy()
    w,u,v=bank.T;ts=(4*np.arange(19)+5.5/3)*T;tm=timing(day,ts)
    c=OBS['am'+day]['coef'];rate=1+np.polynomial.polynomial.polyval(ts/12000.,np.polynomial.polynomial.polyder(c))/12000.
    rows=[]
    for mode in MODES:
        for name in ('ae','aq'):
            ref=a['labels'][name];f=ref['freq'];k=round(f/DF)
            tar=phase(a,ref,ts+.5)-phase(a,ref,ts-.5)
            angle=w[:,None]*tm
            model=f*rate*(1+u[:,None]*np.cos(angle)+v[:,None]*np.sin(angle))
            delta=np.sqrt(np.mean((model-tar)**2,axis=1))/DF
            ix=np.argmin(delta)
            for dmidx in np.flatnonzero(abs(DMS-ref['dm'])<=.375):
                x=data(day,mode,dmidx,b)
                p=power(x).cpu().numpy().astype('f4')
                for j in range(k-2,k+3):
                    q=p[np.arange(19),j+np.rint(j*R[:,:19,0]).astype(int)]
                    on=R[:,:19,1,None];z=np.hstack([q.sum(1)/np.sqrt(19),(q*on).sum(1)*R[:,19,0,None]])
                    score=z.max(1)
                    ok=(delta<=1.5)&(abs(w-TWOPI/(86400*ref['pb']))<1.1*(bank[-1,0]-bank[0,0])/60)
                    exact=p[np.arange(19),np.rint(tar/DF).astype(int)]
                    best=np.argmax(np.where(ok,score,-np.inf))
                    rows.append(dict(day=day,mode=mode,name=name,k=j,dm=DMS[dmidx],max_score=max(score),nearest=score[ix],
                       best=score[best],best_rank=int((score>=score[best]).sum()),index=best,min_rms=min(delta),
                       exact1=exact[:,0].sum()/np.sqrt(19),exact8=exact[:,1].sum()/np.sqrt(19),winner=int(score.argmax()),
                       f_error=(j*DF-f),best_rms=delta[best]))
            pick=max([r for r in rows if r['mode']==mode and r['name']==name],key=lambda r:r['best'])
            log(pick)
    csvout(OUT/f'probe{day}.csv',rows)
if __name__=='__main__':run(sys.argv[1])
