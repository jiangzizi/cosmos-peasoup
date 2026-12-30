"""Prioritization on training segments and immutable test inputs."""
from v3_base import *
import datetime
def files():
    return [D/x for x in ('pool.csv','controls.csv','channels_train_13.csv','channels_train_21.csv','selection.csv','locked.csv','protocol.md','alias.csv','relations.csv')]+[ROOT/'src'/k for k in ('v3_base.py','arc_base.py','v3_lock.py','v3_confirm.py','v3_channels.py','v3_test.py','v3_paths.cu','v3_scan.py','v3_fit.py','v3_fold.cu','v3_hselect.py','v3_select.py','v3_harm.py','v3_polish.py','v3_pool.py','v3_hfit.py')]
def verify():
    m=load(D/'lock.json')
    assert all(sha(p)==m['hashes'][str(p.relative_to(ROOT))] for p in files())
    assert len(read(D/'locked.csv'))==96
def main():
    assert not any((D/k).exists() for k in ('lock.json','test13.npz','test21.npz'))
    a={r['id']:r for r in read(D/'alias.csv')}
    details={k:[] for k in a}
    for r in read(D/'relations.csv'):details[r['id']].append(r)
    raw=[{u['id']:u for u in read(D/f'channels_train_{d}.csv')} for d in DAYS]
    out=[]
    for row in read(D/'pool.csv'):
        k=row['id'];x,y=[v[k] for v in raw]
        flag=set(v['flag'] for v in details[k] if int(v['q'])<=int(row['h']))
        n=int(x['near'])+int(y['near'])
        gap=abs(float(x['peak_dm'])-float(y['peak_dm']))
        penalty=3*bool(flag&{'short_both','short_one'})+1.*bool(flag&{'missing_phase'})+6.*('comb_proximity' in a[k]['rfi'])
        rms=min(float(x['at_dm']),float(y['at_dm']))
        merit=float(row['train'])+2*n+1.5*(gap<=.25)+.30*(int(x['positive'])+int(y['positive'])-6)+.13*min(18.,rms)-penalty
        reject=bool(flag&{'direct','harmonic','alias','single_night'}) or not permitted(np.array([float(row['f'])]))[0]
        out.append(dict(**row,priority=merit,near_count=n,dm_gap=gap,veto=int(reject),association=' '.join(sorted(flag))))
    used=[];sel=[]
    for m in MODES:
        seen=[]
        for lane,k,budget in [('wide',183,20),('harmonic',183,20),('wide',1,8)]:
            ordered=sorted([r for r in out if r['mode']==m and r['lane']==lane and int(r['K'])==k and not r['veto']],key=lambda r:-r['priority'])
            choices=[]
            for r in ordered:
                if any(abs(float(r['f'])-f)<.006 for f in seen):continue
                choices.append(r);seen.append(float(r['f']))
                if len(choices)==budget:break
            assert len(choices)==budget
            sel+=choices
    assert len(sel)==len(set(r['id'] for r in sel))==96
    csvout(D/'selection.csv',out);csvout(D/'locked.csv',sel)
    q=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),n=96,controls=8,
       hashes={str(p.relative_to(ROOT)):sha(p) for p in files()})
    save(D/'lock.json',q);verify()
    log('locked',q['utc'],sha(D/'lock.json'))
if __name__=='__main__':main()
