"""Same coincidence logic on a denser low-speed grid with a narrower
physical veto and harmonic depth matching the new search."""
from arc_base import *
def mask(f,dm,h):
    assert np.all(f[1:]>=f[:-1])
    cat=load(ROOT/'input/known.json')['catalog']
    fs=1/DT/1.0000865;hit=np.zeros(len(f),bool)
    for name,s in cat.items():
        v=TWOPI*s['x']/max(1.,86400*s['pb'])*np.sqrt((1+s['e'])/(1-s['e']))
        broad=name in ('A','C','I','N','M','O','L','R','K','G','F','E','ar','ab')
        for k in range(1,33):
            a=abs((k*s['f']+.5*fs)%fs-.5*fs)
            for q in range(1,9):
                if a/q<30 or a/q>590:continue
                w=(k*s['f']*(v+(.00103 if name=='al' else .000028))+.005*k)/q+.00004*a/q+.003
                l,r=np.searchsorted(f,[a/q-w,a/q+w])
                if r>l:
                    hit[l:r]|=((abs(dm[l:r]-s['dm'])<2.25) | broad)&(h[l:r]>=q)
    for step in (10.,12.5,16.,50.,60.):hit|=abs(np.rint(f/step)*step-f)<(.014+.00014*f)
    return hit|~permitted(f)
DF=1/(16*T);DW=(TWOPI/(3600*1.25)-TWOPI/(3600*12))/60
def gather(d):
    conf=load(d/'complete.json')
    assert sha(d/'grid.npy')==conf['grid']
    grid=np.load(d/'grid.npy')
    rows=[];tot=0
    for j,dm in enumerate(DMS):
        p=d/f'dm{j:02d}.npy';m=load(p.with_suffix('.json'))
        assert m['sha']==sha(p) and m['grid']==conf['grid'] and m['dm']==dm
        a=np.load(p);tot+=len(a)
        v=a[a[:,0]>=7.1].astype('f8')
        v[:,1]*=DF
        rows.append(np.column_stack([v,np.full(len(v),dm)]))
    assert tot==conf['rows']
    y=np.concatenate(rows);y=y[y[:,1].argsort(kind='stable')]
    w,x,z=grid[y[:,2].astype('i8')].T
    strength=np.hypot(x,z)
    h=np.where(y[:,3].astype(int)%2==1,8,1)
    bad=mask(y[:,1],y[:,4],h)
    return np.column_stack([y,w,strength,x,z,bad])
def pair(a,b,shift=0.):
    f=a[:,1];g=b[:,1]+shift
    lo=np.searchsorted(g,f-2.1*DF);hi=np.searchsorted(g,f+2.1*DF)
    n=hi-lo;i=np.repeat(np.arange(len(f)),n)
    j=np.repeat(lo-np.cumsum(n)+n,n)+np.arange(len(i))
    valid=(abs(a[i,4]-b[j,4])<=.5)&(abs(a[i,5]-b[j,5])<1.1*DW)&(abs(a[i,6]-b[j,6])<.0000081)
    i,j=i[valid],j[valid]
    score=np.minimum(a[i,0],b[j,0])+.45*np.maximum(a[i,0],b[j,0])-.25*abs(a[i,4]-b[j,4])-.115*abs(f[i]-g[j])/DF-.16*abs(a[i,5]-b[j,5])/DW-.095*abs(a[i,6]-b[j,6])/.000004
    return i,j,score
def entries(a,b,shift=0.,limit=288):
    i,j,score=pair(a,b,shift)
    out=[]
    for k in np.argsort(-score,kind='stable'):
        x=a[i[k]];y=b[j[k]]
        if any(abs(x[1]-r['f13'])<.008 for r in out):continue
        out.append(dict(rank=len(out)+1,coarse=score[k],f13=x[1],f21=y[1]+shift,p13=x[0],p21=y[0],dm13=x[4],dm21=y[4],
                        cos13=x[7],cos21=y[7],sin13=x[8],sin21=y[8],w13=x[5],w21=y[5],type13=int(x[3]),type21=int(y[3]),veto13=int(x[9]),veto21=int(y[9])))
        if len(out)>=limit:break
    return out,len(i)
def run(mode):
    d=D/'micro'/mode
    while not all((d/day/'complete.json').exists() for day in DAYS):
        if (D/'STOP').exists():raise SystemExit(2)
        time.sleep(3)
    A,B=[gather(d/day) for day in DAYS]
    a,b=A[A[:,9]==0],B[B[:,9]==0]
    q,n=entries(a,b)
    before,npre=entries(A,B,limit=300)
    csvout(d/'unmasked.csv',before)
    rng=np.random.default_rng(357525)
    null=[]
    for off in rng.choice(np.arange(600,8150),64,replace=False)*rng.choice([-1,1],64)*DF:
        _,__,s=pair(a,b,off);null.append(dict(shift=off,n=len(s),max_score=max(s,default=0.)))
    csvout(d/'null.csv',null)
    csvout(d/'seeds.csv',q)
    m=dict(pre=[len(A),len(B)],after=[len(a),len(b)],pairs=n,unmasked=npre,selected=len(q),
           null_ge=int(sum(z['max_score']>=q[0]['coarse'] for z in null)),top=q[0],sha=sha(d/'seeds.csv'))
    save(d/'matched.json',m);log(mode,m)
if __name__=='__main__':run(sys.argv[1])
