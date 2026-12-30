"""Identify track overlaps after blind generation. Preserve all tiers."""
from common import *
from collections import Counter
from known import classify
import csv,sys
def csvout(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def evaluate(day):
    assert day in ('13','21')
    d=ROOT/'results'/day
    tracks=json.loads((d/'tracks.json').read_text())
    info=json.loads((d/'tracks.audit.json').read_text())
    assert info['input_sha256']==sha(d/'peaks.npy') and info['output_sha256']==sha(d/'tracks.json')
    a=np.load(d/'peaks.npy',mmap_mode='r')
    members=np.unique([i for t in tracks for i in t['indices']])
    hit=classify(day,a[members])
    lookup=dict(zip(members,hit))
    rows=[];candidate=[];control=[]
    controls=set()
    for j,t in enumerate(tracks):
        ids=t['indices'];ann=[lookup[i] for i in ids];w=a[ids]
        agree=Counter(r['source'] for r in ann if r['domain'] in ('direct','harmonic'))
        direct=Counter(r['source'] for r in ann if r['domain']=='direct')
        near=Counter(r['source'] for r in ann if r['domain']=='near')
        broad=Counter(r['source'] for r in ann if r['domain']=='broad')
        m=len(ids)
        ident,length=agree.most_common(1)[0] if agree else ('',0)
        name,count=direct.most_common(1)[0] if direct else ('',0)
        explained=(length>=max(1,(m+1)//2))
        status=('direct' if count>=max(1,(m+1)//2) else 'harmonic') if explained else ('partial' if agree else 'near' if near else 'broad' if broad else 'unresolved')
        if not ident:ident=(near or broad).most_common(1)[0][0] if (near or broad) else ''
        base=float(t['raw_score']);priority=float(t['score'])
        # Discount aliases of strong families and extremely similar DM replicas.
        # These affect follow-up order only. All rows are archived below.
        f=float(t['f0'])
        line=min(abs(f-round(f/k)*k) for k in (50,60))
        if line<.015:priority*=.4
        if status=='partial':priority*=.4
        if status=='near':priority*=.62
        if status=='broad':priority*=.87
        if t['kind']=='single':priority*=.2
        row=dict(day=day,rank=j+1,kind=t['kind'],status=status,closest=ident,matched_windows=length,
             direct=name,direct_windows=count,nwindows=m,priority=priority,blind_rank_score=t['score'],raw_score=base,
             f0=f,B=t['B'],C=t['C'],omega=t['omega'],orbit_h=t['pb_s']/3600 if t['pb_s'] else '',
             delay_s=t['x_s'] or '',dm=t['dm'],dm_span=float(np.ptp(w[:,6])),window_s=t['window_s'],
             min_score=min(w[:,0]),max_score=max(w[:,0]),fit_bins=t['fit_rms_bins'],fit_drift=t['fit_rms_drift'],
             family=t['family'],relation=' '.join(r['domain']+':'+r['source'] for r in ann),
             indices=' '.join(map(str,ids)))
        rows.append(row)
        if count>=2 and name not in controls:
            controls.add(name)
            if name in ('ar','A','O','N','I','ae','at','aq','M','P','C','G','L'): control.append(j)
        if not explained and m>=2:candidate.append(j)
    csvout(d/'classified.csv',rows)
    audit=dict(input=info,ranked_members=len(members),domains=dict(Counter(x['domain'] for x in hit)),
          direct_2plus=sorted(controls),status=dict(Counter(x['status'] for x in rows)),total=len(rows))
    save(d/'classification.json',audit)
    short=[];freq=[];selected=[]
    def append(j,tag):
        t=tracks[j];w=a[t['indices']]
        if len(w)>4:
            w=w[np.linspace(0,len(w)-1,4).round().astype(int)]
        short.append(dict(day=int(day),id=f'{day}_{j+1}_{tag}',windows=w.tolist()))
    for j in control:append(j,'known'+rows[j]['direct'])
    for j in sorted(candidate,key=lambda j:-rows[j]['priority']):
        r=rows[j]
        if any(abs(f-r['f0'])<max(.008,.0004*f) for f in freq):continue
        if r['kind']=='constant' and sum(rows[k]['kind']=='constant' for k in selected)>10:continue
        if r['kind']=='pair' and sum(rows[k]['kind']=='pair' for k in selected)>18:continue
        append(j,'test');freq.append(r['f0']);selected.append(j)
        if len(freq)>=48:break
    save(d/'shortlist.json',short)
    csvout(d/'followup.csv',[rows[j] for j in selected])
    log('DONE',audit,len(short))
if __name__=='__main__':
    selected=[]
    evaluate(sys.argv[1])
