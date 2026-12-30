"""Two identical ranking budgets. Known *frequency tiles* are restricted
benchmark diagnostics; the science queue uses the entire frequency range."""
from v3_base import *
from arc_micro_join import mask
from collections import Counter
def param(g,i,j,fk,dk,dm):
    f13=fk*DF;f21=(fk+dk)*DF
    a=g[i];b=g[j]
    w=(a[0]+b[0])*.5
    p=math.atan2(-a[2],a[1])+a[0]*SPAN*.5
    q=math.atan2(-b[2],b[1])+b[0]*SPAN*.5
    n=round((w*SEP+p-q)/TWOPI)
    om=(TWOPI*n+q-p)/SEP
    return dict(f=(f13+f21)*.5,dm=dm,w=om,x=.5*(math.hypot(*a[1:])+math.hypot(*b[1:]))/om,
                phase=math.remainder(p-om*SPAN*.5,TWOPI),template13=i,template21=j,f13=f13,f21=f21,mid13=p,mid21=q,turns=n)
def run(mode):
    assert mode in MODES
    d=D/'search'/mode
    meta=load(d/'complete.json')
    assert sha(d/'grid.npy')==meta['grid']
    g=np.load(d/'grid.npy')
    # 32-bin tiles anchored to the search origin. All DMs are included.
    refs=load(ROOT/'input/known.json')['observations']['13']['labels']
    tiles={name:(round(refs[name]['freq']/DF)-LO)//32 for name in ('ae','aq')}
    old=[float(r['f']) for r in read(ROOT/'results/arc/micro/combined.csv')]
    old.extend(float(r['f']) for r in read(ROOT/'results/veil/gate/top.csv'))
    wide={1:[],183:[]};local={(m,q):[] for m in (1,183) for q in tiles}
    counts={};t0=time.monotonic()
    for di,dm in enumerate(DMS):
        p=d/f'dm{di:02d}.npz'
        r=load(p.with_suffix('.json'));assert r['dm']==dm and sha(p)==r['sha'] and r['kernel']==meta['kernel']
        z=np.load(p);v=z['code'];ix=z['ix']
        assert ix.max()<8
        score,i,j,dk=unpack(v)
        k=LO+8*np.arange(v.shape[1])[None,:]+ix
        assert ((k<=HI)|(v==0)).all()
        for K,sl in [(1,slice(8,9)),(183,slice(0,8))]:
            for name,l in tiles.items():
                reg=(sl,slice(l*4,l*4+4))
                for s,a,b,f,o in zip(*(q[reg].ravel() for q in [score,i,j,k,dk])):
                    if s>0:local[K,name].append((float(s),int(a),int(b),int(f),int(o),float(dm)))
            ss=score[sl].ravel()
            # Keep the top 35k joint rows per DM before catalogue triage.
            pick=np.argpartition(-ss,34999)[:35000];pick=pick[ss[pick]>0]
            a,b,f,o=[arr[sl].ravel()[pick] for arr in [i,j,k,dk]]
            y=np.column_stack([ss[pick],a,b,f,o,np.full(len(a),dm)])
            freq=(f+.5*o)*DF
            order=np.argsort(freq,kind='stable')
            fq=freq[order]
            veto=mask(fq,np.full(len(fq),dm),np.full(len(fq),8))
            for val in old:
                l,h=np.searchsorted(fq,[val-.010,val+.010]);veto[l:h]=True
            for step in (10.,12.5,16.,25.,50.,60.):veto|=abs(fq-np.rint(fq/step)*step)<.03+.00017*fq
            y=y[order[~veto]]
            if len(y):wide[K].extend(y[np.argsort(-y[:,0],kind='stable')[:900]].tolist())
    for K in [1,183]:
        rows=[];n=Counter()
        for s,a,b,k,off,dm in sorted(wide[K],reverse=True):
            freq=(k+.5*off)*DF
            if not permitted(np.array([freq]))[0]:continue
            cell=int((k-LO)//32)
            # Up to three different orbits per local frequency neighbourhood
            # survive even here; do not collapse until after coherent fitting.
            if n[cell]>=3 or n[cell//80,'band']>=10:continue
            n[cell]+=1;n[cell//80,'band']+=1
            rows.append(dict(id=f'W{mode}_{K}_{len(rows)+1}',mode=mode,lane='wide',K=K,coarse=s,
                 **param(g,int(a),int(b),int(k),int(off),dm)))
            if len(rows)>=384:break
        assert len(rows)==384
        csvout(d/f'wide{K}.csv',rows)
        diag=[]
        for name,l in tiles.items():
            items=sorted(local[K,name],reverse=True)
            budget=min(64,len(local[1,name]),len(local[183,name]))
            counts[f'{name}_K{K}']=dict(available=len(items),budget=budget,tile=[(LO+32*l)*DF,(LO+32*l+32)*DF])
            for rank,(s,a,b,k,o,dm) in enumerate(items[:budget],1):
                diag.append(dict(id=f'B{mode}_{K}_{name}_{rank}',mode=mode,lane=name,K=K,coarse=s,**param(g,a,b,k,o,dm)))
        csvout(d/f'bench{K}.csv',diag)
        log(mode,K,len(rows),len(diag),rows[0])
    save(d/'budget.json',counts);log(counts,'s',time.monotonic()-t0)
if __name__=='__main__':run(sys.argv[1])
