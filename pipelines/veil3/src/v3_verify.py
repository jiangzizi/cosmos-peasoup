"""CPU-only verification of the archived Veil 3 ranking and signed tests.

Run python3 -B src/v3_verify.py in the distribution. Requires Python and NumPy.
No GPU imports, raw intensities or auxiliary observing epochs are accessed.
"""
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT/'results/veil3'
SHA_LOCK = '577c86a259081dbe1d0acfe11341d0b9757e5d60bb2091794504aedfa7a87b9a'
LOCK = {'results/veil3/'+f for f in ('pool.csv','controls.csv','channels_train_13.csv',
        'channels_train_21.csv','selection.csv','locked.csv','protocol.md','alias.csv','relations.csv')}
LOCK.update({'src/'+f for f in ('v3_base.py','arc_base.py','v3_lock.py','v3_confirm.py','v3_channels.py',
    'v3_test.py','v3_paths.cu','v3_scan.py','v3_fit.py','v3_fold.cu','v3_hselect.py',
    'v3_select.py','v3_harm.py','v3_polish.py','v3_pool.py','v3_hfit.py')})
DAYS=('13','21')
MODES=('34','40')
BUDGET=(('wide','183',20),('harmonic','183',20),('wide','1',8))
TRAIN=[i for i in range(76) if i%4!=2]
HELD=list(range(2,76,4))
N=96
B=262144
SEED=3700044


def require(test,msg):
    if not test:
        raise ValueError(msg)


def digest(p):
    require(not p.is_symlink() and p.resolve()==p,'bad path: '+p.name)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name):
    return json.loads((D/name).read_text())


def rows(name):
    with (D/name).open(newline='') as f:
        return list(csv.DictReader(f))


def utc(s):
    t=datetime.fromisoformat(s.replace('Z','+00:00'))
    require(t.utcoffset() is not None,'timezone missing')
    return t


def visible(row,d):
    txt=row['mask'+d]
    require(len(txt)==76 and set(txt)<={'0','1'},'visibility mask')
    return np.array([s=='1' for s in txt])


def permitted(freq):
    fs=1/.000306242990654/1.0000865
    for k in range(1,9):
        folded=abs(math.remainder(201.60562838257442*k,fs))
        for h in range(1,5):
            f=folded/h
            if abs(freq-f)<.012+.00045*f:
                return False
    return True


def channel_audit(day,stage,events):
    """Independently check temporal support and recover in-DM power from coefficients."""
    name=f'channels_{stage}_{day}'
    path=D/(name+'.npz')
    records=rows(name+'.csv')
    ids=[r['id'] for r in events]
    require(ids==[r['id'] for r in records],name+' IDs')
    require(all(r['stage']==stage and r['day']==day for r in records),name+' stage')
    with np.load(path,allow_pickle=False) as a:
        require(a['ids'].tolist()==ids,name+' archive IDs')
        grid,curves=a['grid'],a['curves']
        support,z,c=a['owner'],a['time'],a['coeff']
    depth=np.array([int(r['h']) for r in events])
    require(np.array_equal(support,np.repeat(np.arange(len(events)),depth)),name+' harmonic coverage')
    require(z.shape==(len(support),76) and c.shape==(len(support),128),name+' dimensions')
    keep=np.isin(np.arange(76),TRAIN if stage=='train' else HELD)
    target=np.stack([visible(r,day)&keep for r in events])
    require(np.array_equal(abs(z)>0,target[support]) and np.array_equal(np.any(abs(z)>0,axis=0),keep),name+' time masks')
    require(np.allclose(c.sum(1),z.sum(1),rtol=1.e-10,atol=1.e-8),name+' channel sums')
    require(np.array_equal(grid,np.arange(-2400,2401)/8) and curves.shape==(len(events),len(grid)),name+' DM grid')
    require(np.array_equal(grid[curves.argmax(1)],np.array([float(r['peak_dm']) for r in records])),name+' peak DM')
    require(np.allclose(curves.max(1),[float(r['peak']) for r in records],rtol=1.e-6),name+' peak')
    powers=abs(c.sum(1))**2/np.sum(abs(c)**2,1)
    offset=0
    for r,line,h in zip(events,records,depth):
        expected=math.fsum(powers[offset:offset+h])
        require(abs(expected-float(line['at_dm']))<1.e-9 and float(r['dm'])==float(line['dm']),name+' power')
        parts=c[offset].reshape(4,32).sum(1)
        positive=int(np.count_nonzero((parts*parts.sum().conjugate()).real>0.))
        require(positive==int(line['positive']),name+' signed subbands')
        near=abs(float(line['peak_dm'])-float(r['dm']))<=.75 and expected>2*float(line['at_zero'])
        require(near==bool(int(line['near'])),name+' near')
        offset+=h
    return dict(sha256=digest(path),n=len(events),vectors=len(z),segments=int(sum(keep)),near=sum(int(r['near']) for r in records))


def selection():
    pool=rows('pool.csv')
    sel=rows('selection.csv')
    require(len(pool)==len(sel)==496 and len(set(r['id'] for r in pool))==496,'training pool')
    by_id=lambda a:{r['id']:r for r in a}
    aliases=by_id(rows('alias.csv'))
    spectra=[by_id(rows(f'channels_train_{d}.csv')) for d in DAYS]
    details=defaultdict(list)
    for row in rows('relations.csv'):
        details[row['id']].append(row)
    require(set(details)==set(aliases)==set(by_id(pool)),'associations')
    for raw,r in zip(pool,sel):
        require(all(r[k]==v for k,v in raw.items()),'pool record changed')
        uid=r['id'];a,b=[p[uid] for p in spectra]
        flag={q['flag'] for q in details[uid] if int(q['q'])<=int(r['h'])}
        gap=abs(float(a['peak_dm'])-float(b['peak_dm']))
        near=sum(int(p['near']) for p in [a,b])
        penalty=(3 if flag.intersection({'short_one','short_both'}) else 0)
        penalty+=int('missing_phase' in flag)+6*int('comb_proximity' in aliases[uid]['rfi'])
        score=math.fsum([float(r['train']),2*near,1.5*(gap<=.25),.3*(int(a['positive'])+int(b['positive'])-6),
                         .13*min(18.,float(a['at_dm']),float(b['at_dm'])),-penalty])
        veto=not permitted(float(r['f'])) or bool(flag.intersection({'single_night','alias','direct','harmonic'}))
        require(veto==bool(int(r['veto'])) and flag==set(r['association'].split()),'veto '+uid)
        require(near==int(r['near_count']) and gap==float(r['dm_gap']) and abs(score-float(r['priority']))<1.e-10,'priority '+uid)
    locked=[]
    for m in MODES:
        taken=[]
        for route,k,limit in BUDGET:
            eligible=[r for r in sel if r['mode']==m and r['K']==k and r['lane']==route and int(r['veto'])==0]
            got=0
            for r in sorted(eligible,key=lambda q:-float(q['priority'])):
                f=float(r['f'])
                if any(abs(f-x)<.006 for x in taken):continue
                taken.append(f);locked.append(r);got+=1
                if got==limit:break
            require(got==limit,'route budget')
    require(locked==rows('locked.csv'),'ranking replay')
    controls=rows('controls.csv')
    require([(r['mode'],r['K'],r['lane']) for r in controls]==[(m,k,s) for m in MODES for k in ('1','183') for s in ('ae','aq')],'controls')
    return pool,locked,controls


def project(z,r,d):
    v=visible(r,d);h=int(r['h'])
    require(1<=h<=8 and h*float(r['f'])*.000306242990654<.5 and not z[h:].any(),'harmonics')
    require(sum(v[TRAIN])>=24 and sum(v[HELD])>=8,'segments')
    # Resolve the complex inner product as 2h real components.
    q=np.vstack([z[:h].real,z[:h].imag])
    template=[math.fsum(row[j] for j in TRAIN if v[j]) for row in q]
    proj=[math.fsum(a*row[j] for a,row in zip(template,q)) if v[j] else 0. for j in HELD]
    length=math.hypot(*proj);require(length>0 and math.isfinite(length),'template amplitude')
    return np.array(proj)/length


def statistic(x,y):
    return (np.maximum(x,y)+3*np.minimum(x,y))/math.sqrt(8.)


def audit():
    require(digest(D/'lock.json')==SHA_LOCK,'wrong run')
    lock=load('lock.json')
    require(set(lock['hashes'])==LOCK and (lock['n'],lock['controls'])==(96,8),'manifest')
    for f,h in lock['hashes'].items():
        require(digest(ROOT/f)==h,'hash '+f)
    pool,science,controls=selection()
    events=science+controls
    ids=[r['id'] for r in events]
    require(len(ids)==len(set(ids))==104,'duplicate ids')
    require(not set(TRAIN)&set(HELD) and len(TRAIN)==57 and len(HELD)==19,'split')
    epochs={};weights=[]
    for d in DAYS:
        obs=load('test'+d+'.json')
        coeff=D/('test'+d+'.npz')
        require(obs['day']==d and obs['n']==len(ids) and obs['lock']==SHA_LOCK and obs['targets']==digest(D/'locked.csv') and obs['sha']==digest(coeff),'test metadata')
        log=(D/('confirm'+d+'.log')).read_text().splitlines()
        require(log[0].split()[2:]==[d,'0','104'] and log[-1].endswith('COMPLETE '+d+' 104'),'test log')
        first=datetime.strptime(log[0][:19],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone(timedelta(hours=8)))
        require(utc(lock['utc'])<first<=utc(obs['utc_end']),'test order')
        with np.load(coeff,allow_pickle=False) as a:
            require(a['ids'].tolist()==ids,'test order and controls')
            z=a['coeff']
        require(z.shape==(104,8,76) and np.isfinite(z).all(),'test arrays')
        weights.append(np.stack([project(row,r,d) for row,r in zip(z,events)]))
        epochs[d]=dict(held_sha256=digest(coeff),first_log=first.isoformat(),end=obs['utc_end'],
                       train=channel_audit(d,'train',pool+controls),test=channel_audit(d,'test',events))
    w=np.stack(weights)
    obs=np.array([[math.fsum(row) for row in a] for a in w])
    measured=statistic(*obs)
    modes=np.asarray([r['mode'] for r in science])
    maxima=np.zeros((3,B));count=np.zeros(len(events),dtype=np.int64)
    # Match the recorded PCG64 stream in 4096-pattern blocks. Sum only the
    # negative terms first, then subtract twice this mass from the observation.
    rng=np.random.Generator(np.random.PCG64(SEED))
    bits=rng.integers(0,2,size=(64,2,4096,19),dtype=np.int8)
    bits[0,:,0,:]=1
    negative=bits.swapaxes(0,1).reshape(2,B,19)==0
    require(not np.array_equal(*negative),'dates must use independent signs')
    for i in range(0,B,8192):
        ix=slice(i,i+8192)
        stat=statistic(*(obs[j]-2*np.einsum('bi,ni->bn',negative[j,ix],w[j]) for j in range(2)))
        count+=np.count_nonzero(stat>=measured-1.e-12,axis=0)
        maxima[0,ix]=stat[:,:N].max(1)
        for k,m in enumerate(MODES,1):maxima[k,ix]=stat[:,:N][:,modes==m].max(1)
    family=B-np.searchsorted(np.sort(maxima[0]),measured[:N]-1.e-12,side='left')
    ref=load('score.json')
    best=int(measured[:N].argmax())
    require((ref['seed'],ref['masks'],ref['n'])==(SEED,B,N) and ref['source']==digest(D/'locked.csv'),'score inputs')
    require(ref['best_id']==ids[best] and ref['control_names']==ids[N:] and abs(measured[best]-ref['stat'])<1.e-10,'winner')
    require(ref['ge']==family[best] and ref['p']==family[best]/B,'primary count')
    for k,m in enumerate(MODES,1):
        require(np.count_nonzero(maxima[k]>=maxima[k,0]-1.e-12)==ref['test_count_by_mode'][m],'mode count')
    require(np.allclose(np.quantile(maxima[0],[.5,.9,.95,.99,.999]),ref['quantiles'],rtol=0,atol=1.e-10),'quantiles')
    npz=D/'randomization.npz';require(digest(npz)==ref['randomization'],'null digest')
    with np.load(npz,allow_pickle=False) as x:
        require(x['ids'].tolist()==ids,'projection ids')
        dproj=float(abs(x['projection']-w).max())
        dnull=float(abs(np.stack([x[k] for k in ('maxima','m34','m40')])-maxima).max())
    require(max(dproj,dnull)<1.e-10,'null values')
    rows_out=rows('tested.csv')+rows('positives.csv')
    require([r['id'] for r in rows_out]==[ids[k] for k in np.argsort(-measured[:N])]+ids[N:],'ranking')
    lookup={r['id']:r for r in rows_out}
    details=[];delta=0.
    for i,event in enumerate(events):
        r=lookup[ids[i]]
        require(all(r[k]==v for k,v in event.items()),'test parameter change')
        for j,d in enumerate(DAYS):
            require(int(r['n_test'+d])==sum(visible(r,d)[HELD]),'holdout length')
            delta=max(delta,abs(float(r['z'+d])-obs[j,i]))
        delta=max(delta,abs(float(r['test_stat'])-measured[i]))
        require(int(r['individual_ge'])==count[i] and float(r['individual_p'])==count[i]/B,'individual count')
        details.append(dict(id=ids[i],z13=float(obs[0,i]),z21=float(obs[1,i]),score=float(measured[i]),
                            individual_ge=int(count[i]),individual_p=count[i]/B))
        if i<N:
            require(int(r['family_ge'])==family[i] and float(r['family_p'])==family[i]/B,'family count')
            details[-1].update(family_ge=int(family[i]),family_p=family[i]/B)
        else:require(not r['family_ge'] and not r['family_p'],'control in science family')
    require(delta<1.e-10,'test statistics')
    return dict(verified=True,lock_sha256=SHA_LOCK,locked_utc=lock['utc'],verified_locked_hashes=len(LOCK),epochs=epochs,
        pool=len(pool),n=N,controls=len(controls),seed=SEED,patterns=B,train=TRAIN,test=HELD,
        max_abs_error=dict(projections=dproj,scores_and_z=float(delta),all_randomization_maxima=dnull),
        best=details[best],passes=bool(family[best]/B<=.01 and min(obs[:,best])>0),rows=details,
        scope='Internal offline replay from archived coefficients and logs. Timing is recorded order only. No independent new epoch, raw intensity replay or all-frequency benchmark recovery claim.')


if __name__=='__main__':
    result=audit()
    (D/'independent.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('verified','max_abs_error','best','passes')}))
