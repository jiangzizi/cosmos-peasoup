"""Count how much search volume precedes the benchmark tile winners.
These are unmasked, unrefined coarse tuples, not independent source ranks."""
from v3_base import *
def run():
    rows=[]
    for m in MODES:
        d=D/'search'/m
        targets=[read(d/f'polish_{name}183.csv')[0] for name in ('ae','aq')]
        totals=[dict(larger=0,not_lower=0,frequency_blocks=0,total=0) for r in targets]
        budgets=load(d/'budget.json')
        bands=[budgets[r['lane']+'_K183']['tile'] for r in targets]
        extracts=[[],[]]
        for j in range(44):
            p=d/f'dm{j:02d}.npz'
            assert sha(p)==load(p.with_suffix('.json'))['sha']
            z=np.load(p);code=z['code'];ix=z['ix']
            power=unpack(code[:8])[0]
            for v,r,band,subset in zip(totals,targets,bands,extracts):
                score=float(r['coarse'])
                v['larger']+=int((power>score).sum());v['not_lower']+=int((power>=score).sum())
                v['frequency_blocks']+=int((power.max(0)>=score).sum());v['total']+=int((power>0).sum())
                start=round(band[0]/DF-LO)//8
                subset.append(np.stack((code[:,start:start+4],ix[:,start:start+4])))
        for v,r,tr in zip(totals,targets,extracts):
            assert v['not_lower']>v['larger']
            rows.append(dict(mode=m,target=r['lane'],winner=r['id'],score=float(r['coarse']),**v))
            np.save(d/('tile_'+r['lane']+'.npy'),np.array(tr,dtype='u8'))
    csvout(D/'unmasked_counts.csv',rows);log(rows)
if __name__=='__main__':run()
