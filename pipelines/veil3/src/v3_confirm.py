"""Project every candidate once per night, no refit, and keep its signed
segment evidence. Training and held-out masks follow the same clock."""
from v3_base import *
from v3_lock import verify
from mix import streams
import torch as t
def run(day):
    assert day in DAYS
    verify()
    target=D/f'test{day}.npz'
    if target.exists():raise FileExistsError(target)
    rows=read(D/'locked.csv')+read(D/'controls.csv')
    b=streams(day);w=load(ROOT/'results'/day/'response.json')['weights']
    from mix import combined
    s=t.arange(L,device='cuda',dtype=t.float64)*DT
    c=OBS['am'+day]['coef'];v=s/12000.;a=t.full_like(v,c[7])
    for j in range(6,0,-1):a=a*v+c[j]
    u=s+v*a
    sep=0. if day=='13' else SEP
    coefs=[]
    for j,r in enumerate(rows):
        f,om,x,phase=[float(r[k]) for k in ('f','w','x','phase')]
        assert permitted(np.array([f]))[0] or r['lane'] in ('ae','aq')
        idx=int(np.rint((float(r['dm'])-233.5)*4))
        assert float(r['dm'])==DMS[idx]
        signal=combined(b,w[r['mode']],idx)[:L].view(NT,S)[:,GUARD:-GUARD].float()
        z=(u+x*t.sin(om*(u+sep)+phase)).reshape(NT,S)[:,GUARD:-GUARD]
        p=t.exp((-2j*np.pi)*((z*f).remainder(1.)))
        h=int(r['h']);assert 1<=h<=8 and h*f*DT<.5
        output=t.zeros((8,NT),device='cuda',dtype=t.complex128)
        v=signal*p
        for k in range(h):
            output[k]=v.sum(1)
            if k<h-1:v*=p
        coefs.append(output.cpu().numpy())
        if j%25==0:log(day,j,len(rows))
    coeff=np.stack(coefs)
    assert np.isfinite(coeff).all()
    np.savez(target,ids=np.array([r['id'] for r in rows]),coeff=coeff)
    save(target.with_suffix('.json'),dict(utc_end=time.strftime('%FT%TZ',time.gmtime()),sha=sha(target),n=len(rows),
       day=day,lock=sha(D/'lock.json'),targets=sha(D/'locked.csv')))
    log('COMPLETE',day,len(rows))
if __name__=='__main__':run(sys.argv[1])
