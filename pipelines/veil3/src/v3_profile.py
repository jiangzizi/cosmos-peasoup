"""Post-lock harmonic diagnostics only, without any orbit or frequency adjustment."""
from v3_base import *
from mix import combined,streams
from v3_lock import verify
def run(day):
    verify();assert day in DAYS
    import torch as t
    rows=read(D/'locked.csv')+read(D/'controls.csv')
    w=load(ROOT/'results'/day/'response.json')['weights'];b=streams(day)
    s=t.arange(L,device='cuda',dtype=t.float64)*DT
    c=OBS['am'+day]['coef'];v=s/12000.;a=t.full_like(s,c[7])
    for j in range(6,0,-1):a=a*v+c[j]
    u=(s+v*a).view(NT,S)[:,GUARD:-GUARD];sep=0. if day=='13' else SEP
    del s,a,v
    coeff=np.zeros((len(rows),8,NT),dtype='c16')
    for j,r in enumerate(rows):
        f,om,x,p,dm=[float(r[k]) for k in ['f','w','x','phase','dm']]
        i=int(np.rint((dm-233.5)*4))
        y=combined(b,w[r['mode']],i)[:L].view(NT,S)[:,GUARD:-GUARD].double()
        phase=TWOPI*((f*(u+x*t.sin(om*(u+sep)+p))).remainder(1.))
        z=t.complex(t.cos(phase),-t.sin(phase))
        q=y*z
        for h in range(1,min(8,int(.5/DT/f))+1):
            coeff[j,h-1]=q.sum(1).cpu().numpy()
            q*=z
        if j%20==0:log(day,j)
    ref=np.load(D/('test'+day+'.npz'))['coeff']
    er=max(float(np.max(abs(coeff[j,:int(r['h'])]-ref[j,:int(r['h'])]))) for j,r in enumerate(rows))
    assert er<1e-6,er
    np.savez(D/f'profile{day}.npz',ids=[r['id'] for r in rows],coeff=coeff)
    log('COMPLETE',day,'maximum coefficient difference',er)
def summarize():
    rows=read(D/'locked.csv')+read(D/'controls.csv')
    data={d:np.load(D/f'profile{d}.npz') for d in DAYS}
    output=[]
    for i,r in enumerate(rows):
        n=min(8,int(.5/DT/float(r['f'])))
        rec=dict(id=r['id'],h_available=n)
        phase=[];e=[]
        for d in DAYS:
            assert data[d]['ids'][i]==r['id']
            z=data[d]['coeff'][i,:n]
            keep=asmask(r['mask'+d])
            a=z[:,keep].sum(1)
            power=abs(a)**2/(abs(z[:,keep])**2).sum(1)
            phase.append(np.angle(a)-np.arange(1,n+1)*np.angle(z[0,keep&TRAIN].sum()))
            e.append(power)
            for h in range(1,9):rec['P'+d+'_H'+str(h)]=power[h-1] if h<=n else ''
        ang=np.angle(np.exp(1j*(phase[1]-phase[0])),deg=True)
        for h in range(2,9):rec['delta_deg_H'+str(h)]=ang[h-1] if h<=n else ''
        rec['H2plus_max_min']=max(np.minimum(*e)[1:],default='')
        rec['H3plus_max_min']=max(np.minimum(*e)[2:],default='')
        rec['H3plus_aligned_max_min']=max((v for h,v in enumerate(np.minimum(*e)) if h>=2 and abs(ang[h])<=45),default='')
        output.append(rec)
    csvout(D/'harmonics.csv',output)
    log('COMPLETE',len(output))
if __name__=='__main__':
    if sys.argv[1]=='report':summarize()
    else:run(sys.argv[1])
