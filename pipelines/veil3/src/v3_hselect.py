"""Tile-balanced search for coherent harmonic trains. Every tile is treated alike."""
from v3_select import *
def run(mode):
    d=D/'harmonic/search'/mode
    while not (d/'complete.json').exists():
        if (D/'STOP').exists():raise SystemExit(2)
        time.sleep(2)
    cfg=load(d/'complete.json');g=np.load(d/'grid.npy')
    assert cfg['grid']==sha(d/'grid.npy')
    old=[float(r['f']) for r in read(ROOT/'results/arc/micro/combined.csv')]
    old.extend(float(r['f']) for r in read(ROOT/'results/veil/gate/top.csv'))
    # Restrict reranking load uniformly in frequency rather than imposing
    # one global threshold. Downselection follows the two-night join.
    bins=[];log0=time.monotonic()
    for j,dm in enumerate(DMS):
        p=d/f'dm{j:02d}.npz'
        m=load(p.with_suffix('.json'));assert m['sha']==sha(p) and m['dm']==dm
        z=np.load(p);u=z['code'][:8];ix=z['ix'][:8]
        size=40 # 320 frequency bins = 0.12456 Hz
        nn=u.shape[1];r=np.pad(u,((0,0),(0,(-nn)%size))).reshape(8,-1,size)
        top=r.argmax(2)
        v=top+size*np.arange(r.shape[1])[None,:]
        a,b=np.indices(v.shape);good=v<nn
        y=u[a[good],v[good]]
        s,left,right,dk=unpack(y)
        k=LO+8*v[good]+ix[a[good],v[good]]
        freq=(k+.5*dk)*DF
        order=np.argsort(freq,kind='stable');sf=freq[order]
        bad=mask(sf,np.full(len(sf),dm),np.full(len(sf),8))
        for fs in old:
            l,h=np.searchsorted(sf,[fs-.010,fs+.010]);bad[l:h]=True
        for step in (10.,12.5,16.,25.,50.,60.):bad|=abs(sf-np.rint(sf/step)*step)<.03+.00017*sf
        data=np.column_stack([s,left,right,k,dk,np.full(len(k),dm)])[order[~bad]]
        bins.append(data)
    x=np.vstack(bins)
    # At most four representatives from one Hz. Avoid identical DM copies.
    chosen=[];counts=Counter();uniq=set()
    for num in np.argsort(-x[:,0],kind='stable'):
        s,i,j,k,dk,dm=x[num];freq=(k+.5*dk)*DF
        key=int(freq)
        ident=(round(freq/.004),int(i)//283,round(dm))
        if counts[key]>=4 or ident in uniq:continue
        uniq.add(ident);counts[key]+=1
        chosen.append(dict(id=f'H{mode}_183_{len(chosen)+1}',mode=mode,lane='harmonic',K=183,coarse=s,
               **param(g,int(i),int(j),int(k),int(dk),dm)))
        if len(chosen)>=1536:break
    csvout(d/'wide183.csv',chosen)
    log('BALANCED',mode,len(x),len(chosen),len(counts),'bands',time.monotonic()-log0)
if __name__=='__main__':run(sys.argv[1])
