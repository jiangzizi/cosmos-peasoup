"""Offline screen of Arc candidates against the 49 Terzan 5 timing entries.

python3 -B src/arc_alias.py input.csv output.csv [--details weak.csv]
Required columns: id,f,dm,w,x,phase (Hz, pc cm^-3, rad/s, light seconds, rad).
Optional mask13,mask21: 76 binary digits in observation order, one per
2**19 samples. An absent/blank mask includes all 76 segments.

Check p*source - sign*q*candidate - k*station_sample_index in cycles. The
time argument T is TDB seconds from the am13 reference. The candidate phase
is f*(T+x*sin(w*T+phase)), modulo an arbitrary spin phase per observation.
No DM veto is used. The same p,q,k,sign and source must work on both nights.
The threshold 0.70 is a triage convention on coherent amplitude. This is
a compatibility test, with no claim about flux, identification or significance.

coh13,coh21 are masked amplitude fractions, short13,short21 the largest
single active segment. The summary selects the strongest common explanation;
--details retains all close or overlapping candidates and the nearest relation.
Blank coherence means missing timing data. Envelope overlap alone is weak
evidence. RFI checks only address fixed station-frequency and mains combs.
"""
from pathlib import Path
import argparse, csv, json, math
from functools import lru_cache
import numpy as np
import known

ROOT=Path(__file__).resolve().parents[1]
DAYS=('13','21')
OBS=json.loads((ROOT/'input/observations.json').read_text())
CAT=known.reference('13')[1]
DT=float(OBS['am13']['tsamp'])
FS=1./DT
NS=76*2**19
SEG=2**19
TAU=2*math.pi
TOL=.70
BASIC=('id','f','dm','w','x','phase')
for d in DAYS:
    m=OBS['am'+d]
    if m['file']!=known.FILES[d] or float(m['tsamp'])!=DT or m['ref_tdb']!=known.reference(d)[0]['ref_tdb']:
        raise ValueError('Observation metadata mismatch')


@lru_cache(None)
def timing(day,name):
    obs=known.reference(day)[0]
    cat=CAT[name]
    if name in obs['labels']:
        ref=obs['labels'][name]
        return ref,'file_'+ref['model']
    if cat['pb'] and not ('TASC' in cat or 'T0' in cat):
        return None,'phase_unknown'
    dt=(obs['ref_tdb']-cat.get('PEPOCH',obs['ref_tdb']))*86400.
    f=cat.get('F0',cat['f'])+sum(cat.get('F'+str(i),0.)*dt**i/math.factorial(i) for i in (1,2,3))
    if cat['pb']:
        return dict(cat,freq=f,model='known',dmcat=cat['dm']),'catalog_orbit'
    return dict(cat,freq=f,model='single'),'catalog_single'


@lru_cache(None)
def samples(day,step):
    obs=OBS['am'+day]
    i=np.arange(0,NS+1,step,dtype='f8')
    t=i*DT
    clock=t+np.polynomial.polynomial.polyval(t/12000.,obs['coef'])-obs['coef'][0]
    rate=1.+np.polynomial.polynomial.polyval(t/12000.,np.polynomial.polynomial.polyder(obs['coef']))/12000.
    sep=(obs['ref_tdb']-OBS['am13']['ref_tdb'])*86400.
    return i,t,clock,rate,sep


@lru_cache(maxsize=128)
def reference_phase(day,name,step):
    ref=timing(day,name)[0]
    return known.phase(known.reference(day)[0],ref,samples(day,step)[1]) if ref is not None else None


def parse(row):
    if not set(BASIC).issubset(row) or not str(row['id']).strip():
        raise ValueError('Expected id,f,dm,w,x,phase')
    r={k:float(row[k]) for k in BASIC[1:]}
    if (not all(math.isfinite(z) for z in r.values()) or not 0<r['f']<=FS*.5 or
            min(r['w'],r['x'])<0 or r['w']*r['x']>=.1):
        raise ValueError('Invalid candidate '+str(row['id']))
    r['id']=str(row['id'])
    mask={}
    for d in DAYS:
        s=(row.get('mask'+d) or '').strip() or '1'*76
        if len(s)!=76 or set(s)-set('01') or '1' not in s:
            raise ValueError('Expected 76 binary digits with an active segment')
        mask[d]=np.array(list(s))=='1'
    return r,mask


def track(day,r,step):
    i,t,z,rate,sep=samples(day,step)
    angle=r['w']*(z+sep)+r['phase']
    ph=r['f']*(z+r['x']*np.sin(angle))
    freq=r['f']*rate*(1.+r['x']*r['w']*np.cos(angle))
    return ph,freq


def envelope(day,r,mask):
    step=1024
    _,freq=track(day,r,step)
    f=freq[:-1].reshape(76,-1)[mask]
    guard=1.e-5+r['f']*1.001*r['x']*r['w']**2*step*DT
    return float(f.min()-guard),float(f.max()+guard)


@lru_cache(None)
def bound(day,name):
    c=CAT[name];ref=timing(day,name)[0]
    width=max(.005,c['f']*(.001 if name=='al' else .00002))
    v=0.
    if c['pb']:
        v=1.002*TAU*c['x']/(c['pb']*86400.)*math.sqrt((1+c['e'])/(1-c['e']))
    rate=samples(day,1024)[3]
    lo=(c['f']-width)*(rate.min()-1e-9)/(1.+v)
    hi=(c['f']+width)*(rate.max()+1e-9)/(1.-v)
    if ref is not None:
        f=np.diff(reference_phase(day,name,1024))/(DT*1024)
        lo=min(lo,f.min()-.0005);hi=max(hi,f.max()+.0005)
    return lo,hi


@lru_cache(None)
def bank(pmax,qmax):
    names=list(CAT)
    n,p,q,sg=np.meshgrid(np.arange(len(names)),np.arange(1,pmax+1),
                         np.arange(1,qmax+1),[-1,1],indexing='ij')
    n,p,q,sg=[z.ravel() for z in (n,p,q,sg)]
    freq=np.asarray([CAT[name]['f'] for name in names])[n]
    env={d:np.array([bound(d,name) for name in names])[n].T for d in DAYS}
    return names,n,p,q,sg,freq,env


def integral(ph,step,active):
    # Piecewise linear phase. Sum all sampled phasors in each piece by
    # the geometric-series identity, retaining the sampling image.
    increment=np.diff(ph)/step
    increment-=np.rint(increment)
    mid=ph[:-1]+(.5*(step-1))*increment
    y=np.exp(1j*TAU*mid)*np.sinc(step*increment)/np.sinc(increment)
    block=y.reshape(76,-1).mean(1)
    return float(abs(block[active].mean())),float(max(abs(block[active]))),float(abs(block.mean()))


def tag(z):
    if z['coh_both']!='' and z['coh_both']>=TOL:
        if z['k']!=0:return 'alias'
        return 'direct' if z['p']==z['q']==1 and z['sign']==1 else 'harmonic'
    if z['strongest_night']>=TOL:return 'single_night'
    if z['short_both']!='' and z['short_both']>=TOL:return 'short_both'
    if z['strongest_segment']>=TOL:return 'short_one'
    if z['missing_phase'] and z['overlap_both']:return 'missing_phase'
    if z['overlap_both']:return 'envelope_only'
    if min(z['gap13'],z['gap21'])==0:return 'envelope_one'
    return 'no_overlap'


def order(z):
    # Coherent aliases rank above short-window and band-only risks.
    tier=('direct','harmonic','alias','single_night','short_both','short_one',
          'missing_phase','envelope_only','envelope_one','no_overlap').index(z['flag'])
    measure=z['coh_both'] if tier<3 else z['strongest_night'] if tier==3 else z['short_both'] if tier==4 else z['strongest_segment'] if tier==5 else -max(z['gap13'],z['gap21'])
    return tier,-round(float(measure),7),z['p']+z['q'],abs(z['k']),z['source']


def audit(row,pmax=32,qmax=4):
    r,mask=parse(row)
    names,n,p,q,sg,freq,env=bank(pmax,qmax)
    gaps={};trials={};bands={}
    k=np.rint((p*freq*1.0000865-sg*q*r['f'])/FS).astype(int)
    for d in DAYS:
        lo,hi=bands[d]=envelope(d,r,mask[d])
        al,ah=env[d]
        a=sg*(p*al-k*FS)/q;b=sg*(p*ah-k*FS)/q
        gaps[d]=np.maximum(0.,np.maximum(np.minimum(a,b)-hi,lo-np.maximum(a,b)))
    # Keep all overlaps and every relation approaching within 0.1 Hz in
    # the harmonic domain. Always preserve the closest two-date match.
    common_gap=np.maximum(gaps['13'],gaps['21'])
    nearest=int(common_gap.argmin())
    chosen=np.minimum(gaps['13'],gaps['21'])*q<=.1
    chosen[nearest]=True
    detail=[]
    for ix in np.flatnonzero(chosen):
        source=names[n[ix]]
        a,b,j,s=[int(u[ix]) for u in (p,q,k,sg)]
        ent=dict(source=source,p=a,q=b,k=j,sign=s,catalog_dm=CAT[source]['dm'],
                 ddm=abs(r['dm']-CAT[source]['dm']),gap13=gaps['13'][ix],gap21=gaps['21'][ix],
                 overlap_both=int(common_gap[ix]==0),missing_phase='',above_nyquist=int(b*r['f']>FS/2))
        for d in DAYS:
            ref,typ=timing(d,source)
            ent['model'+d]=typ
            ent['fit_ddm'+d]=abs(r['dm']-ref.get('dm',CAT[source]['dm'])) if ref else ''
            ent['coh'+d]=ent['short'+d]=ent['full'+d]=''
            ent['step'+d]=''
            if ref is None:
                ent['missing_phase']+=' '+d
                continue
            for step in (1024,256):
                if (d,step) not in trials:trials[d,step]=track(d,r,step)[0]
                residual=a*reference_phase(d,source,step)-s*b*trials[d,step]-j*samples(d,step)[0]
                v=integral(residual,step,mask[d])
                ent['coh'+d],ent['short'+d],ent['full'+d]=v
                ent['step'+d]=step
                if max(v)<.2:break
        ent['missing_phase']=ent['missing_phase'].strip()
        for key in ['coh','short','full']:
            ent[key+'_both']=min(ent[key+'13'],ent[key+'21']) if not ent['missing_phase'] else ''
        ent['strongest_night']=max([ent['coh'+d] or 0 for d in DAYS])
        ent['strongest_segment']=max([ent['short'+d] or 0 for d in DAYS])
        ent['flag']=tag(ent)
        detail.append(ent)
    detail.sort(key=order)
    # Frequency support diagnostics only. A station line in both epochs
    # requires overlapping station intervals. Partial overlap is insufficient.
    gap=max(0.,max(bands[d][0] for d in DAYS)-min(bands[d][1] for d in DAYS))
    comb=[]
    for spacing in (50.,60.):
        for h in range(1,qmax+1):
            best=math.inf
            for d in DAYS:
                l,u=bands[d];f0=spacing*max(1,round(.5*(l+u)*h/spacing))
                best=min(best,max(0.,f0-u*h,l*h-f0))
            comb.append((best,int(spacing),h))
    dist,spacing,h=min(comb)
    rfi=[]
    if gap==0:rfi.append('station_overlap')
    if dist<.035:rfi.append('comb_proximity')
    explain=[v for v in detail if v['flag'] in ('direct','harmonic','alias')]
    common=[v for v in detail if v['overlap_both']]
    missing=sorted({v['source'] for v in common if v['missing_phase']})
    result=dict(**r,**detail[0],relations=len(detail),overlap_count=len(common),
                phase_missing_overlap=' '.join(missing),strong_count=len(explain),
                strongest_both=max((v['coh_both'] for v in detail if v['coh_both']!=''),default=''),
                min_gap_hz=float(common_gap[nearest]),nearest=names[n[nearest]],
                station_gap_hz=gap,rfi=' '.join(rfi),comb_gap_hz=dist,comb_spacing=spacing,comb_q=h,
                margin_hz=.1,pmax=pmax,qmax=qmax,models=len(names),
                active13=int(mask['13'].sum()),active21=int(mask['21'].sum()))
    for d in DAYS:result['station_low'+d],result['station_high'+d]=bands[d]
    return result,[dict(id=r['id'],**v) for v in detail]


def test():
    # Catalogue C has an identical fitted spin in both files.
    f=timing('13','C')[0]['freq'];active=np.ones(76,bool)
    row=dict(id='synthetic',f=f,dm=200,w=0,x=0,phase=1.2)
    a,_=audit(row)
    assert a['flag']=='direct' and a['source']=='C' and a['coh_both']>.999999 and a['ddm']>25
    b,_=audit(dict(row,f=2*f,mask13='0011'*19))
    assert b['flag']=='harmonic' and (b['p'],b['q'])==(2,1) and b['coh_both']>.999999
    c,_=audit(dict(row,f=f/3,mask21='1010'*19))
    assert c['flag']=='harmonic' and (c['p'],c['q'])==(1,3) and c['coh_both']>.999999
    d,_=audit(dict(row,f=CAT['J']['f']))
    assert 'J' in d['phase_missing_overlap'].split()
    for step in [1024,256]:
        n=samples('13',step)[0]
        for nu in (.000213,1.75,124.987):
            val=integral(n*nu*DT,step,active)
            assert abs(val[0]-abs(np.sinc(nu*DT*NS)/np.sinc(nu*DT)))<1e-9
        # Synthetic upper sampling image with sign = -1 and k = 1.
        src=(FS-311.)/7
        n1=7*src*DT*n+311.*DT*n-n
        assert integral(n1,step,active)[0]>.999999
    print('ok: direct, harmonic, subharmonic, missing-phase overlap, masks, sample image, geometric integration')


def write(path,rows):
    if not rows:raise ValueError('Empty candidate file')
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path,nargs='?');cli.add_argument('output',type=Path,nargs='?')
    cli.add_argument('--details',type=Path);cli.add_argument('--self-test',action='store_true')
    cli.add_argument('--pmax',type=int,default=32,choices=(32,64,128))
    cli.add_argument('--qmax',type=int,default=4,choices=(4,6,8))
    o=cli.parse_args()
    if o.self_test:test();return
    if o.input is None or o.output is None:cli.error('Input and output CSVs required')
    paths=[p.resolve() for p in (o.input,o.output,o.details) if p is not None]
    if len(set(paths))!=len(paths) or any('validation' in p.parts or p.suffix.lower()!='.csv' for p in paths):
        cli.error('Use distinct discovery CSV paths')
    with o.input.open(newline='',encoding='utf-8-sig') as fp:rows=list(csv.DictReader(fp))
    result=[];detail=[]
    for row in rows:
        a,z=audit(row,o.pmax,o.qmax);result.append(a);detail.extend(z)
    write(o.output,result)
    if o.details:write(o.details,detail)
    print('Candidates',len(result),'phase relations',len(detail))


if __name__=='__main__':main()
