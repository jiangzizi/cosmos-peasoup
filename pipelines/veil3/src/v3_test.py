"""Family-calibrated score for fixed train profiles in preselected times."""
from v3_base import *
from v3_lock import verify
SEED=3700044;B=262144
def projection(x,train,test,h):
    template=x[:h,train].sum(axis=1)
    assert test.sum()>=1
    v=(template.conj()@x[:h,TEST]).real*test[TEST]
    scale=np.linalg.norm(v);assert scale>0
    return v/scale
def evaluate():
    verify()
    science=read(D/'locked.csv');rows=science+read(D/'controls.csv')
    n=len(science)
    rec=[dict(r) for r in rows]
    weights=[]
    for day in DAYS:
        p=D/f'test{day}.npz';m=load(p.with_suffix('.json'))
        assert m['sha']==sha(p) and m['lock']==sha(D/'lock.json')
        a=np.load(p,allow_pickle=False);z=a['coeff']
        assert list(a['ids'])==[r['id'] for r in rows]
        tmp=[]
        for r,x in zip(rec,z):
            gate=asmask(r['mask'+day]);h=int(r['h']);train=TRAIN&gate;test=TEST&gate
            assert train.sum()>=24 and test.sum()>=8 and not (train&test).any()
            weight=projection(x,train,test,h)
            tmp.append(weight)
            r['n_test'+day]=int(test.sum());r['z'+day]=float(weight.sum())
        weights.append(np.array(tmp))
    def statistic(u,v):return (u+v-.50*np.abs(u-v))/np.sqrt(2.)
    z=statistic(*[w.sum(1) for w in weights])
    rng=np.random.default_rng(SEED)
    peak=[];per=np.zeros(len(rows),'i8');by=[[],[]]
    for i in range(0,B,4096):
        sign=2.*rng.integers(0,2,size=(2,4096,19),dtype='i1')-1.
        if i==0:sign[:,0,:]=1
        terms=[s@w.T for s,w in zip(sign,weights)]
        score=statistic(*terms)
        if i==0:
            assert np.allclose(score[0],z,atol=1.e-12);z=score[0].copy()
        per+=(score>=z[None,:]-1.e-12).sum(0)
        peak.append(score[:,:n].max(1))
        for j in range(2):by[j].append(score[:,j*48:(j+1)*48].max(1))
    null=np.concatenate(peak);mode_null=[np.concatenate(x) for x in by]
    for i,r in enumerate(rec):
        r.update(test_stat=float(z[i]),individual_ge=int(per[i]),individual_p=per[i]/B,
                 family_ge=int(sum(null>=z[i]-1.e-12)) if i<n else '',family_p=float(np.mean(null>=z[i]-1.e-12)) if i<n else '')
    for r in rec[n:]:
        for k in rec[0]:r.setdefault(k,'')
    csvout(D/'tested.csv',sorted(rec[:n],key=lambda a:-a['test_stat']))
    csvout(D/'positives.csv',[{k:r[k] for k in rec[0]} for r in rec[n:]])
    np.savez(D/'randomization.npz',maxima=null,m34=mode_null[0],m40=mode_null[1],projection=np.array(weights),ids=a['ids'])
    result=dict(seed=SEED,masks=B,n=n,best_id=rec[np.argmax(z[:n])]['id'],stat=float(max(z[:n])),ge=int(sum(null>=null[0]-1.e-12)),p=float(np.mean(null>=null[0]-1.e-12)),
        test_count_by_mode={m:int(sum(u>=u[0]-1.e-12)) for m,u in zip(MODES,mode_null)},
        quantiles=np.quantile(null,[.5,.9,.95,.99,.999]).tolist(),control_names=[r['id'] for r in rec[n:]],
        source=sha(D/'locked.csv'),randomization=sha(D/'randomization.npz'))
    save(D/'score.json',result);log(result)
if __name__=='__main__':evaluate()
