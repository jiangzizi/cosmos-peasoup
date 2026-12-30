"""Offline Terzan 5 confusion audit for the two 00037 pointings.

python3 src/known.py 13 peaks.npy --out known13.csv
Input [power, f_Hz, nh, a_m/s2, Nsample, start_sample, DM], station time
and f-dot = -a f/c. Returns one annotated row per input in original order.
Do not feed the catalogue into the blind search or turn flags into vetoes.

p, q, alias, sign denote q f_trial ~ sign (p f_source - alias f_sample).
The alias operation precedes time warping. rho measures the coherence of
that observed harmonic. rho_base uses the same phase in fundamental units.
Only direct and harmonic require a per-epoch trajectory, |DM error|<=.75
and harmonic coherence >=.70. Other flags are deliberately permissive.
A missing flag is not evidence that a source is new. NumPy only.
"""
import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

TAU = 2*np.pi
C = 299792458.
DAY = 86400.
DATA = Path(__file__).resolve().parents[1]/'input'/'known.json'
DOMAINS = ['unlinked','frequency_only','broad','near','harmonic','direct']
FIELDS = ['row','domain','source','p','q','alias','sign','rho','rho_base','ddm',
          'delta_bins','pred_hz','ref_dm','ref_adj','n_strong','strong_families']
FILES = {'13':'am_20250413_040524_cfbf00037.fil','21':'am_20250421_013409_cfbf00037.fil'}

@lru_cache(None)
def reference(day):
    if day not in FILES:
        raise ValueError('Expected day 13 or 21')
    data=json.loads(DATA.read_text())
    obs=data['observations'][day]
    cat=data['catalog']
    if obs['file']!=FILES[day] or len(cat)!=49 or len(obs['labels'])!=dict(zip(FILES,[27,28]))[day]:
        raise ValueError('Wrong observation or incomplete catalogue')
    return obs,cat

def predict(obs, ref, t):
    """Reference timing used by recall26/src/reference.py and channels.py."""
    span=(39931904//512)*512*float(obs['tsamp'])
    if ref['model']=='single':
        return np.zeros_like(t)
    if ref['model']=='accel':
        return -0.5*ref['accel']/C*(t-span/2)**2
    w=TAU/(ref['pb']*DAY)
    dt=np.zeros_like(t)
    if ref['model']=='circular':
        for _ in range(4):
            dt=-ref['x']*np.sin((t-span/2+dt)*w+ref['phi'])
        return dt
    if ref['model']!='known':
        raise ValueError(ref['model'])
    asc='TASC' in ref
    t0=((obs['ref_tdb']-ref['TASC' if asc else 'T0'])*DAY
         -4148.808*ref['dmcat']/1708.5517578125**2)
    om=np.deg2rad(ref.get('OM',0)+ref.get('OMDOT',0)*t0/31557600)
    if asc and 'EPS1' in ref:
        om=np.arctan2(ref['EPS1'],ref['EPS2'])
    e=ref['e']
    for _ in range(4):
        v=t0+t+dt
        if 'FB0' in ref:
            m=TAU*v*(ref['FB0']+v*(ref.get('FB1',0)/2+v*(ref.get('FB2',0)/6+v*ref.get('FB3',0)/24)))
        else:
            pd=ref.get('PBDOT',0)
            if abs(pd)>1e-6:pd*=1e-12
            m=w*v-.5*TAU*pd*(w*v/TAU)**2
        if asc:m-=om
        E=m.copy()
        for _ in range(9):
            E-=(E-e*np.sin(E)-m)/(1-e*np.cos(E))
        dt=(-ref['x']*((np.cos(E)-e)*np.sin(om)+np.sqrt(1-e*e)*np.sin(E)*np.cos(om))
            -ref.get('GAMMA',0)*np.sin(E))
    return dt

def phase(obs,ref,t):
    z=t+np.polynomial.polynomial.polyval(t/12000.,obs['coef'])
    return ref['freq']*(z+predict(obs,ref,z))

def _coherence(obs,ref,start,dur,f,acc,p,q,alias,sign,points=256):
    # Caller passes one-dimensional arrays, all of the same length.
    # Integrate each linear phase segment analytically. Resolve large
    # drifts adaptively; never mistake a rapidly rotating phasor for DC.
    u=dur[:,None]*np.linspace(0.,1.,points+1)
    t=start[:,None]+u+(.5/C)*acc[:,None]*(u-.5*dur[:,None])**2
    phi=phase(obs,ref,t)
    r=sign[:,None]*(p[:,None]*(phi-phi[:,:1])-alias[:,None]*(t-t[:,:1])/float(obs['tsamp']))
    r-=q[:,None]*f[:,None]*u
    delta=np.diff(r,axis=1)
    mid=r[:,:-1]+delta*.5
    def integrate(z,d):
        return np.abs(np.mean(np.sinc(d)*np.exp(1j*TAU*z),axis=1))
    rho=integrate(mid,delta)
    base=integrate(mid/q[:,None],delta/q[:,None])
    # Demand small segment curvature; integrate shorter intervals for
    # rapidly evolving binaries. Downgrade unresolved tracks at the cap.
    refine=np.max(np.abs(np.diff(delta,axis=1)),axis=1)>.01
    if np.any(refine):
        if points>=4096:
            rho[refine]=base[refine]=0.
        else:
            sub=(z[refine] for z in (start,dur,f,acc,p,q,alias,sign))
            rho[refine],base[refine]=_coherence(obs,ref,*sub,points=points*2)
    return rho,base

def _screen(day,arr):
    obs,cat=reference(day)
    DT=float(obs['tsamp']);fs=1/DT
    _,freq,nh,acc,n,start,dm=arr.T
    dur=n*DT;start=start*DT
    if not np.isfinite(arr).all() or np.any((freq<=0)|(freq>fs*.5)) or np.any(~np.isin(nh,np.arange(1,17))) or np.any((n<1)|(start<0)|(start+dur>39940063*DT+1.e-6)):
        raise ValueError('Bad f/nh/start/N/DM or nonfinite value')
    if np.any(n!=np.rint(n)) or np.any(np.abs(start/DT-np.rint(start/DT))>1.e-6):
        raise ValueError('Window boundaries must use integer samples')
    length=len(arr)
    if not length:return []
    order=np.argsort(freq)
    sorted_f=freq[order]
    fields=np.zeros((length,11),float)
    quality=np.zeros(length)
    strong=[[] for _ in range(length)]
    names=['']+list(cat)
    A=.125*acc/C*dur**2
    left=start+A;right=left+dur
    # A constant-acceleration resampler has equal endpoint offsets.
    rate=1+(np.polynomial.polynomial.polyval(right/12000,obs['coef'])-
            np.polynomial.polynomial.polyval(left/12000,obs['coef']))/dur
    b0=(np.min(rate)+np.max(rate))*.5
    span=np.max(np.abs(rate-b0))
    max_q=int(nh.max())
    for num,name in enumerate(names[1:],1):
        s=cat[name];ref=obs['labels'].get(name)
        pb,x,e=s['pb'],s['x'],s['e']
        vmax=(TAU*abs(x)/(pb*DAY)*np.sqrt((1+e)/(1-e))) if pb else 0.
        # Include rounding of published spin frequencies; Ter5al has only
        # a coarse period in this snapshot. These are diagnostic widths.
        uncertainty=max(.005,s['f']*(.001 if name=='al' else .00002))
        width=s['f']*(1.001*vmax+span)+uncertainty
        f0=s['f']*b0
        if ref:
            fr=(phase(obs,ref,right)-phase(obs,ref,left))/dur
            width=max(width,np.max(np.abs(fr-f0))+1.e-6)
        # Fold to the sampled band, then allow all subharmonics that
        # occur in the actual search. Reduce only a common p,q,alias.
        P,Q=np.meshgrid(np.arange(1,33),np.arange(1,max_q+1))
        P=P.ravel();Q=Q.ravel()
        aliases=np.rint(P*f0/fs).astype(int)
        keep=np.gcd(np.gcd(P,Q),abs(aliases))==1
        P,Q,aliases=P[keep],Q[keep],aliases[keep]
        center=np.abs(P*f0-aliases*fs)/Q
        half=width*P/Q+3/dur.min()
        lo=np.searchsorted(sorted_f,center-half)
        hi=np.searchsorted(sorted_f,center+half,side='right')
        count=hi-lo
        if not count.sum():continue
        ids=np.repeat(np.arange(len(P)),count)
        ii=order[np.repeat(lo-np.cumsum(count)+count,count)+np.arange(count.sum())]
        p=P[ids];q=Q[ids]
        eligible=(q<=nh[ii])&(q*freq[ii]<=fs*.5+1/dur[ii])
        ii=ii[eligible];p=p[eligible];q=q[eligible]
        if not len(ii):continue
        test=fr[ii] if ref else s['f']*rate[ii]
        alias=np.rint(p*test/fs).astype(int)
        signed=p*test-alias*fs
        sign=np.where(signed>=0,1,-1)
        expected=np.abs(signed)/q
        off=(freq[ii]-expected)*dur[ii]
        # Exact branch uses the epoch fit; the loose envelope is always
        # centered on the catalogue and retains all orbital phases.
        broad_center=abs((p*s['f']*rate[ii]+fs/2)%fs-fs/2)/q
        dist=abs(freq[ii]-broad_center)/(width*p/q+3/dur[ii])
        source_dm=ref['dm'] if ref else s['dm']
        ddm=abs(dm[ii]-source_dm)
        catdm=abs(dm[ii]-s['dm'])
        broad=dist<=1.
        kind=np.where(broad,np.where(np.minimum(ddm,catdm)<=2.,2,1),0)
        rho=np.full(len(ii),np.nan)
        base=rho.copy()
        if ref:
            eligible=np.flatnonzero(abs(off)<=3.)
            for j in range(0,len(eligible),128):
                ix=eligible[j:j+128];v=ii[ix]
                rho[ix],base[ix]=_coherence(obs,ref,start[v],dur[v],freq[v],acc[v],p[ix],q[ix],alias[ix],sign[ix])
            near=(rho>=.5)|(base>=.5)|((abs(off)<=1)&(ddm<=1.5))
            kind[near]=3
            match=(rho>=.7)&(base>=.7)&(ddm<=.75)
            direct=(p==1)&(q==1)&(alias==0)
            kind[match]=4
            kind[match & direct]=5
            for t in np.flatnonzero(match):
                strong[ii[t]].append(f'{name}*{p[t]}/{q[t]}@{alias[t]}:{sign[t]}')
        merit=kind*10.+np.nan_to_num(rho,nan=0.)+1/(1+ddm)+.5/(1+dist)+.1/(p+q)
        selected=(kind>0)&(merit>quality[ii])
        if not np.any(selected):continue
        cand=np.flatnonzero(selected)
        # For repeated candidate indices retain the strongest explanation.
        vals=np.lexsort((-merit[cand],ii[cand]))
        sort=cand[vals];k=sort[np.r_[True,np.diff(ii[sort])!=0]]
        pos=ii[k];quality[pos]=merit[k]
        fields[pos]=np.column_stack([kind[k],np.full(len(k),num),p[k],q[k],alias[k],
            sign[k],rho[k],base[k],ddm[k],off[k],expected[k]])
    result=[]
    for i,item in enumerate(fields):
        code,num,p,q,alias,sign=map(int,item[:6])
        row=dict.fromkeys(FIELDS,'')
        name=names[num]
        row.update(row=i,domain=DOMAINS[code],source=name,n_strong=len(strong[i]),strong_families=' '.join(strong[i]))
        if name:
            r=obs['labels'].get(name,{})
            row.update(p=p,q=q,alias=alias,sign=sign,ddm=float(item[8]),delta_bins=float(item[9]),
                       pred_hz=float(item[10]),ref_dm=r.get('dm',cat[name]['dm']),ref_adj=r.get('adj',''))
            if np.isfinite(item[6]):row.update(rho=float(item[6]),rho_base=float(item[7]))
        result.append(row)
    return result

def classify(day,array):
    """Rows of annotations; row is zero-based and preserves input order."""
    day=str(day)
    reference(day)
    a=np.asarray(array,dtype=float)
    if a.ndim!=2 or a.shape[1]!=7:raise ValueError('Expected Nx7 input')
    return _screen(day,a)

if __name__=='__main__':
    from collections import Counter
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('day',choices=['13','21'])
    cli.add_argument('peaks',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.out.resolve() in (args.peaks.resolve(),DATA.resolve()):cli.error('Invalid output path')
    a=np.load(args.peaks,allow_pickle=False)
    records=classify(args.day,a)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=FIELDS)
        w.writeheader();w.writerows(records)
    print(json.dumps(dict(rows=len(records),domains=dict(Counter(r['domain'] for r in records)))))
