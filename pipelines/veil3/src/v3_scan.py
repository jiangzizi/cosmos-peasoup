from v3_base import *
from arc_micro import tracks,power
from mix import streams
import torch as t,ctypes as ct
KERNEL=ROOT/'bin/v3_paths.so'
lib=ct.CDLL(str(KERNEL))
ptr=ct.c_void_p;I=ct.c_int
lib.emit.argtypes=[ptr,I,ptr,ptr,I,I,ptr,ptr]
lib.match.argtypes=[ptr,ptr,ptr,ptr,ptr,I,ptr]
def calculate(ps,rs,bounds,info,lo,n,want_all=False):
    a=t.empty((2,183,n),dtype=t.int64,device='cuda')
    b=t.empty((2,n),dtype=t.int64,device='cuda')
    c=t.empty((9,n),dtype=t.int64,device='cuda')
    t.cuda.synchronize()
    for k in (0,1):
        assert ps[k].shape==(19,WIDTH,2) and ps[k].is_contiguous()
        if lib.emit(ps[k].data_ptr(),WIDTH,rs[k].data_ptr(),bounds.data_ptr(),lo,n,a[k].data_ptr(),b[k].data_ptr()):
            raise RuntimeError('emit')
    if lib.match(a[0].data_ptr(),a[1].data_ptr(),b[0].data_ptr(),b[1].data_ptr(),info.data_ptr(),n,c.data_ptr()):
        raise RuntimeError('match')
    t.cuda.synchronize()
    if want_all:return c.cpu().numpy().view('u8'),a.cpu().numpy().view('u8'),b.cpu().numpy().view('u8')
    return c
def selftest(R,bounds,info):
    # Independently verify all 183 maxima and the joint winners at a random
    # probe frequency, with exactly the same floating point bin rounding.
    lo=LO+20000;npk=11;ix=6
    rnd=np.random.default_rng(237399)
    ps=[]
    for d in DAYS:
        p=t.zeros((19,WIDTH,2),dtype=t.half,device='cuda')
        p[:,lo-200:lo+200]=t.tensor(rnd.normal(size=(19,400,2)),device='cuda')
        ps.append(p)
    c,a,b=calculate(ps,R,bounds,info,lo,npk,True)
    cuts=bounds.cpu().numpy()
    for d in range(2):
        model=R[d].cpu().numpy();k=lo+ix
        q=ps[d][:,lo-200:lo+200].float().cpu().numpy()[np.arange(19),200+ix+np.rint(k*model[:,:19,0]).astype(int)]
        z=np.concatenate([q.sum(1)*.229415733871,(q*model[:,:19,1,None]).sum(1)*model[:,19,0,None]],1)
        idx=(a[d,:,ix].astype('u4')>>2)
        assert np.all((idx>=cuts[:-1])&(idx<cuts[1:]))
        exp=np.array([z[i:j].max() for i,j in zip(cuts,cuts[1:])])
        assert np.allclose(exp,z[idx].max(1),atol=1e-5)
        assert np.array_equal(a[d].max(0),b[d])
    v=info.cpu().numpy()
    def decode(q):
        u=(q>>32).astype('u4');val=(u^np.where(u>>31,0x80000000,0xffffffff).astype('u4')).view('f4')
        return val,(q.astype('u4')>>2).astype(int)
    for h in range(9):
        x,i=decode(a[0,h*3:,ix] if h<8 else b[0,ix:ix+1])
        best=0.
        for dk in [-1,0,1]:
            y,j=decode(a[1,:,ix+dk] if h<8 else b[1,ix+dk:ix+dk+1])
            da=np.abs((v[i,None]>>4)-(v[j]>>4));dr=np.abs((v[i,None]&15)-(v[j]&15))
            ok=(da<=1)&(dr<=2)
            if h<8:ok&=((v[i,None]>>4)%8==h)
            s=np.minimum(x[:,None],y)+.68*np.maximum(x[:,None],y)-.12*abs(dk)-.14*da-.1*dr
            best=max(best,s[ok].max(initial=0))
        assert abs(best-unpack(c[h,ix:ix+1])[0][0])<1e-5,(h,best)
    log('183 orbital strata / 8 joint classes / top1 CPU crosscheck OK')
def run(m,stop):
    assert m in MODES
    d=D/'search'/m;d.mkdir(exist_ok=True,parents=True)
    g=grid();inf,bds=layout(g);info=t.tensor(inf,device='cuda');b=t.tensor(bds,device='cuda')
    R=[tracks(day,g) for day in DAYS]
    selftest(R,b,info)
    cache=[streams(day) for day in DAYS]
    np.save(d/'grid.npy',g)
    meta=dict(mode=m,models=len(g),grid=sha(d/'grid.npy'),kernel=sha(KERNEL),program=sha(__file__),
        base=sha(ROOT/'src/v3_base.py'),df=DF,freqs=HI-LO+1,strata=183)
    recs=[]
    for j in range(stop):
        if (ROOT/'STOP').exists() or (D/'STOP').exists():raise SystemExit(2)
        path=d/f'dm{j:02d}.npz';stamp=path.with_suffix('.json')
        if stamp.exists():
            r=load(stamp);assert sha(path)==r['sha'] and all(r[k]==v for k,v in meta.items())
        else:
            start=time.monotonic()
            ps=[power(data(day,m,j,x)) for day,x in zip(DAYS,cache)]
            c=calculate(ps,R,b,info,LO,HI-LO+1)
            n=c.shape[1]
            # Archive one result per 8 frequency cells for each joint class;
            # no threshold per epoch or per joint score prior to this step.
            z=t.nn.functional.pad(c,(0,(-n)%8)).reshape(9,-1,8)
            mx,ix=z.max(-1)
            val=mx.cpu().numpy().view('u8');ids=ix.byte().cpu().numpy()
            np.savez(path,code=val,ix=ids)
            r=dict(**meta,dm=DMS[j],sha=sha(path),seconds=time.monotonic()-start,counts=(val>0).sum(1).tolist())
            save(stamp,r)
        recs.append(r);log(m,j,round(r['seconds'],2),r['counts'][-1])
    if stop==len(DMS):save(d/'complete.json',dict(**meta,days=list(DAYS),dm_trials=stop,seconds=sum(r['seconds'] for r in recs)))
    log('COMPLETE')
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else len(DMS))
