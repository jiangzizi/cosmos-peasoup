"""Full GPU archive validation, including the exact single-trajectory comparator."""
from v3_base import *
from v3_lock import verify
def run():
    verify();results=[];old={}
    for k in KEYS:
        a=load(D/(k+'.cache.json'))
        assert a['sha256']==OBS[k]['sha256'] and a['cache_sha256']==load(ROOT/'results'/(k+'.cache.json'))['cache_sha256']
        assert a['cache_sha256']==sha(CACHE/(k+'.npy'))
        assert '_202504'+k[-2:]+'_' in a['file']
        old[k]={n:a[n] for n in ['file','sha256','cache_sha256','channels']}
    for lane in ('search','harmonic/search'):
        for m in MODES:
            d=D/lane/m
            meta=load(d/'complete.json')
            g=np.load(d/'grid.npy');st,_=layout(g)
            assert np.array_equal(grid(),g) and meta['grid']==sha(d/'grid.npy')
            assert meta['kernel']==sha(ROOT/'bin/v3_paths.so') and meta['program']==sha(ROOT/'src/v3_scan.py')
            assert meta['base']==sha(ROOT/'src/v3_base.py')
            counts=np.zeros(9,'i8');tested=0;n1=0;n183=0
            for j,dm in enumerate(DMS):
                p=d/f'dm{j:02d}.npz';z=np.load(p);a=load(p.with_suffix('.json'))
                assert a['sha']==sha(p) and a['dm']==dm and a['grid']==meta['grid'] and a['kernel']==meta['kernel']
                q=z['code'];offset=z['ix']
                assert list((q!=0).sum(1))==a['counts'] and offset.max()<=7
                counts+=np.asarray(a['counts'])
                for l in range(9):
                    s,x,y,delta=unpack(q[l]);valid=s>0
                    assert x.max()<len(g) and y.max()<len(g)
                    assert np.all(abs((st[x]>>4)-(st[y]>>4))<=1)
                    assert np.all(abs((st[x]&15)-(st[y]&15))<=2)
                    if l<8:assert (((st[x[valid]]>>4)%8)==l).all()
                    assert np.all(abs(delta[valid])<=1)
                    k=LO+np.arange(len(offset[l]))*8+offset[l]
                    assert k[valid].max()<=HI and (k+delta)[valid].max()<=HI and (k+delta)[valid].min()>=LO
                # A joint pair of two global daily winners is always one of
                # the 183-stratum options. Its score cannot exceed that endpoint.
                full=unpack(q[:8].max(0))[0];one=unpack(q[8])[0]
                assert np.all(full>=one)
                tested+=len(one);n1+=np.count_nonzero(one);n183+=np.count_nonzero(full)
            results.append(dict(lane=lane,mode=m,dm=44,models=len(g),bins=meta['freqs'],strata=183,
                dm_frequency_blocks=tested,paired_K1=int(n1),paired_K183=int(n183),counts=counts.tolist(),core_s=meta['seconds']))
            log(results[-1])
    save(D/'integrity.json',dict(inputs=old,checks=results,blocks=176,lock=sha(D/'lock.json'),
            compiled={k:sha(ROOT/'bin'/k) for k in ['v3_paths.so','v3_fold.so','dedisp.so']}))
if __name__=='__main__':run()
