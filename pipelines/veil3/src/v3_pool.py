"""Prioritize compact projected-velocity candidates on the training split."""
from v3_base import *
def run():
    pool=[];controls=[];stages={}
    prior=[float(r['f']) for r in read(ROOT/'results/arc/micro/combined.csv')+read(ROOT/'results/veil/gate/top.csv')]
    for m in MODES:
        for lane,k,budget in [('wide',183,88),('harmonic',183,112),('wide',1,48)]:
            p=(D/'harmonic' if lane=='harmonic' else D)/'search'/m/f'polish_wide{k}.csv'
            a=read(p);seen=[]
            for r in a:
                f=float(r['f'])
                if not permitted(np.array([f]))[0] or min(abs(f-x) for x in prior)<.008:continue
                if min(float(r['tr13']),float(r['tr21']))<4.5:continue
                if min(np.count_nonzero(asmask(r['mask'+d])&TEST) for d in DAYS)<8:continue
                if any(abs(f-x)<.006 for x in seen):continue
                seen.append(f);pool.append(r)
                if len(seen)>=budget:break
            stages[m+'_'+lane+'_'+str(k)]=dict(training=len(a),eligible_top=len(seen),sha=sha(p))
        for k in [1,183]:
            for s in ['ae','aq']:
                controls.append(read(D/'search'/m/f'polish_{s}{k}.csv')[0])
    assert not set(r['id'] for r in pool).intersection(set(v['id'] for v in controls))
    assert len({r['id'] for r in pool})==len(pool)
    csvout(D/'controls.csv',controls);csvout(D/'pool.csv',pool)
    save(D/'pool.json',dict(sha=sha(D/'pool.csv'),stages=stages,n=len(pool),controls=len(controls)))
    log(len(pool),len(controls),stages)
if __name__=='__main__':run()
