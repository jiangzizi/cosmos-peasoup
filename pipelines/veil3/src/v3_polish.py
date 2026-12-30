"""Local joint timing fit with up to eight harmonics. Both discovery epochs'
orbital phases remain linked, even when the projected radius moves.
Use only the training segments. Always retain a full-span candidate gate."""
from v3_fit import *
from functools import lru_cache
from mix import streams
@lru_cache(None)
def kernels(h):
    t0=(t.arange(608,dtype=t.float64,device='cuda')+.5)/608.
    bins=t.arange(-16,17,dtype=t.float64,device='cuda')/4.
    return t.exp((-2j*np.pi*h)*t0[:,None]*bins).to(t.complex64)
@lru_cache(None)
def mesh():
    u=t.arange(-4,5,device='cuda',dtype=t.float64)*.10
    return [v.flatten() for v in t.meshgrid(u,u,u,indexing='ij')]
def polish(r,X):
    f,w,x,p=[float(r[k]) for k in ('f','w','x','phase')]
    depth=min(8,int(.5/DT/(f+.001)))
    dx,da,db=mesh()
    rad=(x+dx/f).clamp_min(.00001)
    a=da/max(1.25,f*x);b=db/max(1.25,f*x)
    om=w+(b-a)/SEP
    phase=p+a-(om-w)*.5*SPAN
    alt=any('0' in r['mask'+d] for d in DAYS)
    H=[q for q in (1,2,3,4,6,8) if q<=depth]
    scores=[]
    for day in DAYS:
        sep=0 if day=='13' else SEP
        mid=times(day,608)
        s=mid+sep
        dz=rad[:,None]*t.sin(om[:,None]*s+phase[:,None])-x*t.sin(w*s+p)
        ang=(-TWOPI*f*dz).float()
        rot=t.polar(t.ones_like(ang),ang)
        gates=['1'*76]+([r['mask'+day]] if alt else [])
        mask=t.tensor(np.stack([asmask(g)&TRAIN for g in gates]),device='cuda',dtype=t.float32).repeat_interleave(8,dim=-1)
        inc=t.ones_like(rot);v=[];power=0.
        terms={}
        for h in range(1,max(H)+1):
            if h%2==0:terms[h]=project(X[day],day,f*(h/2),w,x,p)[1]
            else:
                both=project(X[day],day,f*h,w,x,p)
                terms[h]=both
            y=terms[h] if h%2==0 else terms[h][0]
            y=y.reshape(608,-1).sum(1)
            inc=inc*rot
            yy=mask*y
            den=yy.abs().square().sum(1).clamp_min(1.e-9)
            val=t.matmul(inc*yy[:,None,:],kernels(h))
            power=power+val.abs().square()/den[:,None,None]
            if h in H:
                u=v0=t.ones_like(power)
                for j in range(1,h):v0=v0*power/j;u=u+v0
                v.append(power-t.log(u))
        scores.append(t.stack(v))
    joint=combine(*scores)
    ih,ig,j,ik=map(int,np.unravel_index(int(joint.argmax()),tuple(joint.shape)))
    v=dict(r)
    v.update(f=f+(ik-16)/(4*SPAN),w=float(om[j]),x=float(rad[j]),phase=math.remainder(float(phase[j]),TWOPI),
             h=H[ih],train=float(joint[ih,ig,j,ik]),tr13=float(scores[0][ih,ig,j,ik]),
             tr21=float(scores[1][ih,ig,j,ik]),mask13=r['mask13'] if ig else '1'*76,mask21=r['mask21'] if ig else '1'*76,
             first_score=r['train'],first_f=r['f'],first_h=r['h'],polish_models=len(rad))
    return v
def main(m,lane):
    d=D/'search'/m
    assert m in MODES and lane in ('bench','wide')
    items=[r for k in (1,183) for r in read(d/f'fit_{lane}{k}.csv')]
    bundles={day:streams(day) for day in DAYS}
    t.backends.cuda.matmul.allow_tf32=False
    out=[];tick=time.monotonic()
    for j,dm in enumerate(DMS):
        s=[r for r in items if float(r['dm'])==dm]
        if not s:continue
        if (D/'STOP').exists() or (ROOT/'STOP').exists():raise SystemExit(2)
        X={day:data(day,m,j,bundles[day]) for day in DAYS}
        for r in s:out.append(polish(r,X))
        log(m,lane,j,len(out),time.monotonic()-tick)
    for k in (1,183):
        v=sorted([r for r in out if int(r['K'])==k],key=lambda x:-x['train'])
        csvout(d/f'polish_{lane}{k}.csv',v)
        if lane=='bench':
            for name in ('ae','aq'):csvout(d/f'polish_{name}{k}.csv',[r for r in v if r['lane']==name])
    log('COMPLETE')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
