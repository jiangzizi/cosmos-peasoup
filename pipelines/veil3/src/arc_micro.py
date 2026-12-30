"""Low projected-velocity supplement using coherent blocks of four short spans.
Same sampling split as the first phase and an oversampled fundamental comb."""
from arc_base import *
from mix import streams
import torch as t
NF=8*S;DF=1/(2*NF*DT);LO=math.ceil(35/DF);HI=math.floor(580/DF)
WIDTH=((HI+4096)//1024+1)*1024
KERNEL=ROOT/'bin/arc_micro.so'
lib=ct.CDLL(str(KERNEL))
lib.scan.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
def grid():
    out=[]
    for i,w in enumerate(np.linspace(TWOPI/(12*3600),TWOPI/(1.25*3600),61)):
        for j in range(1,10):
            r=.000004*j;n=round(6.28*j)
            a=TWOPI*(np.arange(n)/n+(.381966*i+.13962*j)%1)
            out.extend(np.column_stack([np.full(n,w),r*np.cos(a),r*np.sin(a)]).tolist())
    return np.asarray(out)
def tracks(day,v):
    tm=(np.arange(19)*4+(0.5+1.5+3.5)/3)*T
    u=timing(day,tm)
    rate=np.polynomial.polynomial.polyval(tm/12000.,np.polynomial.polynomial.polyder(OBS['am'+day]['coef']))/12000.
    w,a,b=v.T;ang=w[:,None]*u
    sn=np.sin(ang);cs=np.cos(ang)
    d=(a[:,None]*sn-b[:,None]*cs)
    visible=d>=-.54*np.hypot(a,b)[:,None]
    visible[visible.sum(1)<9]=True
    y=np.zeros((len(v),20,2),dtype='f4')
    y[:,:19,0]=rate+(1+rate)*(a[:,None]*cs+b[:,None]*sn)
    y[:,:19,1]=visible;y[:,19,0]=1/np.sqrt(visible.sum(1))
    return t.tensor(y,device='cuda')
def power(x):
    out=[];ix=t.arange(WIDTH,device='cuda')
    for v in x.reshape(19,4*S).split(4):
        z=t.fft.rfft(v.float(),n=NF)[:,:NF//2];p=z.abs().square().view(len(v),-1,1024)
        den=t.minimum(p,10*p.mean(2,keepdim=True)).mean(2,keepdim=True)
        p=(p/den.clamp_min(1.e-12)).clamp_(max=10).sub_(1.).reshape(len(v),-1)
        f=p[:,(ix+1)//2]
        comb=f.clone();norm=t.ones(WIDTH,device='cuda')
        for h,weight in enumerate([1.,.95,.90,.83,.76,.69,.62],2):
            n=min(WIDTH,(NF-2)//h+1)
            comb[:,:n]+=weight*p[:,(ix[:n]*h+1)//2]
            norm[:n]+=weight*weight
        out.append(t.stack([f,comb*norm.rsqrt()],2).half())
    return t.cat(out)
def scan(p,v):
    assert p.is_contiguous() and p.shape==(19,WIDTH,2) and v.shape[1:]==(20,2)
    out=t.empty(WIDTH,dtype=t.int64,device='cuda')
    t.cuda.synchronize()
    err=lib.scan(p.data_ptr(),WIDTH,v.data_ptr(),len(v),LO,HI,out.data_ptr())
    if err:raise ValueError(err)
    y=out.cpu().numpy()
    k=np.flatnonzero(y);code=y[k]&0xffffffff
    return np.column_stack([(y[k]>>32).astype('u4').view('f4'),k,code>>2,code&3]).astype('f4')
def run(day):
    assert day in DAYS
    bank=grid();r=tracks(day,bank)
    k=round(252/DF);i=len(bank)//3
    p=t.zeros((19,WIDTH,2),device='cuda',dtype=t.float16)
    p[t.arange(19,device='cuda'),k+(r[i,:19,0]*k).round().long(),1]=4.*r[i,:19,1].half()
    z=scan(p,r);hit=z[z[:,0].argmax()];assert hit[1]==k and int(hit[3])%2==1 and hit[0]>11.
    log('injection',day,len(bank),hit.tolist());del p
    b=streams(day)
    for mode in MODES:
        d=D/'micro'/mode/day;d.mkdir(parents=True,exist_ok=True)
        np.save(d/'grid.npy',bank)
        base=dict(day=day,mode=mode,models=len(bank),df=DF,segments=57,grid=sha(d/'grid.npy'),kernel=sha(KERNEL),
           src=sha(__file__),common=sha(ROOT/'src/arc_base.py'),response=sha(ROOT/'results'/day/'response.json'))
        rep=[]
        for j,dm in enumerate(DMS):
            if (D/'STOP').exists() or (ROOT/'STOP').exists():raise SystemExit(2)
            p=d/f'dm{j:02d}.npy';ok=p.with_suffix('.json')
            if ok.exists():
                m=load(ok);assert all(m[k]==v for k,v in base.items()) and m['sha']==sha(p)
            else:
                tick=time.monotonic();x=data(day,mode,j,b)
                if j==0:
                    assert float(x.reshape(NT,S)[t.tensor(TEST,device='cuda')].abs().sum())==0.
                z=scan(power(x),r)
                assert np.isfinite(z).all() and np.max(z[:,2])<len(bank)
                np.save(p,z);m=dict(**base,dm=dm,rows=len(z),sha=sha(p),seconds=time.monotonic()-tick)
                save(ok,m)
            rep.append(m);log(mode,day,j,m['rows'],round(m['seconds'],3))
        save(d/'complete.json',dict(**base,trials=len(bank)*len(DMS),rows=sum(z['rows'] for z in rep),seconds=sum(z['seconds'] for z in rep)))
    log('COMPLETE')
if __name__=='__main__':run(sys.argv[1])
