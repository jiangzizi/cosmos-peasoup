"""Train-only refinement. Keep several rival cycle counts and fit a common
circular orbit across epochs. No catalogue-derived ephemeris is accepted."""
from v3_base import *
from mix import streams
import torch as t
from functools import lru_cache
lib=ct.CDLL(str(ROOT/'bin/v3_fold.so'))
lib.project.argtypes=[ct.c_void_p]*3+[ct.c_double]*4
def project(x,day,f,w,axis,phase):
    co=np.array(OBS['am'+day]['coef'],'f8')
    y=t.empty((2,76*128),device='cuda',dtype=t.complex64)
    assert x.is_contiguous() and x.is_cuda and x.numel()==L and x.dtype==t.half
    t.cuda.synchronize()
    err=lib.project(x.data_ptr(),y.data_ptr(),co.ctypes.data,f,w,axis,phase+w*(SEP if day=='21' else 0))
    if err:raise ValueError(err)
    return y
@lru_cache(None)
def times(day,B):
    return t.tensor(timing(day,(np.arange(B)+.5)*SPAN/B),device='cuda')
def combine(a,b):
    return a+b-.65*(a-b).abs()
def spectra(terms,r,day,w,x,phi,gate,bins,nfft,bound,coarse):
    # phase is specified separately for each epoch at its nominal midpoint.
    u=times(day,bins)
    dz=x[:,None]*t.sin(w[:,None]*(u-.5*SPAN)+phi[:,None])
    ph=r['phase']+r['w']*(SEP if day=='21' else 0)
    dz-=r['x']*t.sin(r['w']*u+ph)
    angle=(-TWOPI*r['f']*dz).float()
    rot=t.polar(t.ones_like(angle),angle)
    z=terms.reshape(2,bins,-1).sum(2)
    select=gate.repeat_interleave(bins//76,dim=1)
    # Use an interpolated complex phase, but exact sample masks at boundaries.
    if coarse:
        select=select[:1]
    ans=[]
    for h in [1,2]:
        signal=z[h-1]
        den=(select*signal.abs().square()).sum(1).clamp_min(1.e-13)
        zz=(rot if h==1 else rot.square())*signal*select
        yr=t.fft.fft(zz,n=nfft)
        take=t.arange(-bound,bound+1,device='cuda')*h
        v=yr[:,take].abs().square()/den[:,None]
        if h==1:ans.append(v)
        else:
            e=v+ans[0]
            ans.append(e-t.log1p(e))
    return t.stack(ans)
def coarse(terms,r):
    # Profile over *both* possible initial phases, keeping the orbital
    # frequency, projected radius and spin frequency shared in the first pass.
    device='cuda'
    f,x,w=r['f'],r['x'],r['w']
    dr=min(.0000014/w,.25/f)
    dp=min(.07,.25/(f*x))
    z=t.arange(-5,6,device=device,dtype=t.float64)
    ww=w+z*TWOPI/SEP
    xx=(x+t.arange(-8,9,device=device,dtype=t.float64)*dr).clamp_min(.00005)
    pp=t.arange(-10,11,device=device,dtype=t.float64)*dp
    a,b,c1=t.meshgrid(ww,xx,pp,indexing='ij')
    prof=[];choices=[]
    gate=t.ones((1,76),device=device)
    for day in DAYS:
        chunks=[]
        for i in range(0,a.shape[0],3):
            ss=slice(i,i+3)
            m=spectra(terms[day],r,day,a[ss].flatten(),b[ss].flatten(),r['mid'+day]+c1[ss].flatten(),gate,1216,2432,32,True)
            chunks.append(m.view(2,-1,17,21,65))
        v,ref=t.cat(chunks,dim=1).max(dim=3)
        prof.append(v);choices.append(ref)
    rank=combine(*prof)
    # Keep two peaks per orbital cycle, then the 16 best distinct hypotheses.
    peak=rank.amax((0,3))
    inds=peak.topk(2,dim=1).indices
    allk=t.arange(11,device=device)[:,None].expand_as(inds).flatten()
    jj=inds.flatten()
    ix=peak[allk,jj].argsort(descending=True)[:16]
    ii,jj=allk[ix],jj[ix]
    kk=rank[:,ii,jj,:].permute(1,0,2).reshape(len(ii),-1).argmax(1)
    h,l=kk//65,kk%65
    p1,p2=[pp[v[h,ii,jj,l]]+r['mid'+day] for day,v in zip(DAYS,choices)]
    return xx[jj],p1,p2,r['turns']+ii-5,dr,dp
def fine(terms,r,initial):
    x,p1,p2,cycles,dr,dp=initial
    # Reimpose the exact phase relation with fractional phase corrections.
    u=t.arange(-1,2,dtype=t.float64,device='cuda')
    l,m,n=t.meshgrid(u,u,u,indexing='ij')
    axis=(x[:,None]+l.flatten()*dr*.5).clamp_min(.00005).flatten()
    a=(p1[:,None]+m.flatten()*dp*.5).flatten()
    b=(p2[:,None]+n.flatten()*dp*.5).flatten()
    w=(TWOPI*cycles.repeat_interleave(27).double()+b-a)/SEP
    train=t.tensor(TRAIN,device='cuda')
    vals=[];ms=[]
    for day,ph in zip(DAYS,[a,b]):
        tmid=t.tensor(center_times(day)-.5*SPAN,device='cuda')
        gate=t.sin(w[:,None]*tmid+ph[:,None])>=-.54
        gate=t.where(((gate&train).sum(1)<24)[:,None],True,gate)
        mask=t.cat([t.ones_like(gate),gate]);ms.append(mask)
        q=spectra(terms[day],r,day,w.repeat(2),axis.repeat(2),ph.repeat(2),mask.float(),2432,9728,56,False)
        vals.append(q)
    z=combine(*vals)
    h,j,k=np.unravel_index(int(z.argmax()),tuple(z.shape))
    h,j,k=map(int,(h,j,k));key=j%len(axis)
    masks=[fmtmask(v[j].cpu().numpy()) for v in ms]
    freq=r['f']+(k-56)/(4*SPAN)
    om=float(w[key]);rad=float(axis[key]);phase=math.remainder(float(a[key])-om*.5*SPAN,TWOPI)
    return dict(f=freq,dm=r['dm'],w=om,x=rad,phase=phase,h=h+1,mask13=masks[0],mask21=masks[1],train=float(z[h,j,k]),
          tr13=float(vals[0][h,j,k]),tr21=float(vals[1][h,j,k]),templates=len(w))
def fit(row,series):
    r={k:float(v) for k,v in row.items() if k not in ('id','lane','mode')}
    terms={day:project(series[day],day,r['f'],r['w'],r['x'],r['phase']) for day in DAYS}
    if not all(t.count_nonzero(v.reshape(2,76,128)[:,TEST]).item()==0 for v in terms.values()):raise ValueError('test contamination')
    v=fine(terms,r,coarse(terms,r))
    return dict(id=row['id'],mode=row['mode'],lane=row['lane'],K=row['K'],coarse=r['coarse'],**v)
def run(m,lane):
    assert m in MODES and lane in ('bench','wide')
    d=D/'search'/m
    bundles={day:streams(day) for day in DAYS};out=[]
    a=[r for k in (1,183) for r in read(d/f'{lane}{k}.csv')]
    stamp=time.monotonic()
    for j,dm in enumerate(DMS):
        todo=[r for r in a if float(r['dm'])==dm]
        if not todo:continue
        if (D/'STOP').exists() or (ROOT/'STOP').exists():raise SystemExit('pause')
        series={day:data(day,m,j,bundles[day]) for day in DAYS}
        for r in todo:out.append(fit(r,series))
        log(m,lane,j,len(out),round(time.monotonic()-stamp,3))
    for k in (1,183):
        rows=sorted([r for r in out if int(r['K'])==k],key=lambda r:-r['train'])
        csvout(d/f'fit_{lane}{k}.csv',rows)
        if lane=='bench':
            for name in ('ae','aq'):csvout(d/f'fit_{name}{k}.csv',[r for r in rows if r['lane']==name])
    log('COMPLETE')
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
