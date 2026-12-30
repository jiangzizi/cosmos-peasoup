"""Post-ranking V3 benchmark. No candidate generation, parameter fitting or intensity access.

python3 -B src/v3_benchmark.py ranks.csv report-prefix --stage final
python3 -B src/v3_benchmark.py --self-test
Ranks are one-based input order within mode (34 or 40). A candidate must have
one common circular timing model across both epochs. Stage names label the
input only. Both the coarse and final tests are always recorded. Output CSV
retains all matches and the nearest track per source/direction with and
without the DM gate. Only --self-test constructs any reference-like trial.
"""
import argparse,csv,hashlib,json,math
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import DT,N,OBS,ROOT
from known import reference,phase

DAYS=('13','21')
TARGETS=('ae','aq')
MODES=('34','40')
S=2**19
GUARD=8192
LEN=S-2*GUARD
TRAIN=np.flatnonzero(np.arange(76)%4!=2)
CENTERS=(TRAIN+.5)*S*DT
TAU=2*np.pi
C=299792458.
SEP=(OBS['am21']['ref_tdb']-OBS['am13']['ref_tdb'])*86400.
DEFAULT_DF=1./(16*S*DT)
DEFAULT_DW=(TAU/(1.25*3600)-TAU/(12*3600))/60
CUTOFF=.70
DMTOL=.75
HEAD=('id','mode','f','dm','w','x','phase')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def refdata(day,name):
    if day not in DAYS or name not in TARGETS:raise ValueError('unknown benchmark target')
    obs=reference(day)[0];r=obs['labels'][name]
    m=OBS['am'+day]
    if not (float(obs['tsamp'])==DT and obs['coef']==m['coef'] and obs['ref_tdb']==m['ref_tdb']):
        raise ValueError('inconsistent clock')
    if r['model']=='circular':
        w=TAU/(r['pb']*86400.)
    elif r['model']=='known' and not any(r.get(k,0) for k in ['e','FB1','FB2','FB3','OM','OMDOT','GAMMA']):
        w=TAU*r['FB0']
    else:raise ValueError('unsupported timing model for bound')
    return obs,r,w

def timebase(day,t):
    coef=OBS['am'+day]['coef']
    return t+np.polynomial.polynomial.polyval(t/12000.,coef)-coef[0]

@lru_cache(None)
def instantaneous(day,name):
    obs,ref,_=refdata(day,name)
    # Symmetric one-second finite difference of the per-epoch reference.
    v=phase(obs,ref,CENTERS+.5)-phase(obs,ref,CENTERS-.5)
    du=1+np.polynomial.polynomial.polyval(CENTERS/12000.,np.polynomial.polynomial.polyder(obs['coef']))/12000
    return v,timebase(day,CENTERS)+(SEP if day=='21' else 0.),du

def screen(day,name,a):
    """Return station-frequency RMS, DM offset and conservative amplitude bound.

    Summation by parts on exp(2pi i phase): if each sample-to-sample phase
    increment is >=s from any integer, the geometric sum is bounded by
    csc(pi*s) plus the total variation of 1/(exp(2pi i increment)-1).
    The bound is used only to skip demonstrable non-matches.
    """
    obs,ref,wr=refdata(day,name);f,dm,w,x,p=a.T
    v,t,du=instantaneous(day,name)
    rv=w*x
    trial=f[:,None]*(1+rv[:,None]*np.cos(w[:,None]*t+p[:,None]))*du
    rms=np.sqrt(np.mean((trial-v)**2,axis=1))
    fr=ref['freq'];rr=wr*ref['x']
    co=obs['coef']
    b1=np.polynomial.polynomial.polyval(1.1,np.abs(np.polynomial.polynomial.polyder(co)))/12000.
    b2=np.polynomial.polynomial.polyval(1.1,np.abs(np.polynomial.polynomial.polyder(co,2)))/12000.**2
    # Fixed-point circular reference delay has |D'|<=rr/(1-rr),
    # |D''|<=wr*rr/(1-rr)^3, also for the finite iterations in known.py.
    spread=f*rv+fr*rr/(1-rr)
    upper=abs(f-fr)+spread
    second=(f*w*rv+fr*wr*rr/(1-rr)**3)*(1+b1)**2+b2*upper
    s=np.minimum((abs(f-fr)-spread)*DT*(1-b1),1-upper*DT*(1+b1))
    z=np.sin(np.pi*np.clip(s,1.e-15,.5))
    bound=np.where(s>0,np.minimum(1.,1./(LEN*z)+.5*np.pi*DT*DT*second/(z*z)),1.)
    return rms,np.abs(dm-ref['dm']),bound,second

@lru_cache(None)
def knots(day,name,step):
    obs,ref,_=refdata(day,name)
    if LEN%step:raise ValueError('bad integration grid')
    t=(TRAIN[:,None]*S+GUARD+np.arange(0,LEN+1,step))*DT
    return timebase(day,t),phase(obs,ref,t)

def overlap(day,name,model,second):
    """Mean phasor over all 57 disjoint guarded segments with ONE phase per night.
    Analytical sum of the samples on each piecewise-linear phase interval.
    The interpolation error bound uses max |phase''| times width^2/8.
    """
    f,_,w,x,p=model
    sep=SEP if day=='21' else 0.
    for step in [4096,1024,256,64,16,4,1]:
        limit=TAU*second*(step*DT)**2/8 if step>1 else 0.
        if limit>5.e-5:continue
        if step>=64:
            t,base=knots(day,name,step)
            resid=f*(t+x*np.sin((t+sep)*w+p))-base
            d=np.diff(resid,axis=1)/step
            mid=(resid[:,:-1]+.5*(step-1)*d)%1.
            amp=float(abs(np.mean(np.exp(1j*TAU*mid)*np.sinc(step*d)/np.sinc(d))))
        else:
            # Only needed for an exceptional near-threshold or very curved model.
            obs,ref,_=refdata(day,name);total=0j
            for j in TRAIN:
                s=(j*S+GUARD+np.arange(LEN))*DT
                t=timebase(day,s)
                total+=np.exp(1j*TAU*(f*(t+x*np.sin((t+sep)*w+p))-phase(obs,ref,s))).sum()
            amp=float(abs(total)/(LEN*len(TRAIN)));limit=0.;step=1
        if abs(amp-CUTOFF)>limit+1.e-8 or step==1:return amp,step,limit
    raise RuntimeError('coherence did not converge')

def metrics(name,rec,rank,row,values,df,dw):
    model=np.array([float(rec[k]) for k in HEAD[2:]])
    f,dm,w,x,p=model
    r=refdata('13',name)[1];wr=refdata('13',name)[2]
    result=dict(id=rec['id'],mode=rec['mode'],rank=int(rank),input_row=int(row),source=name,
                f=f,dm=dm,w=w,x=x,phase=p,period_h=TAU/w/3600 if w else '',
                dperiod_s=TAU/w-TAU/wr if w else '',dx_s=x-r['x'],dw_rad_per_s=w-wr,
                cycle_slip=(w-wr)*SEP/TAU,rate_ok=int(abs(w-wr)<=1.1*dw))
    for day,(rms,ddm,bound,second) in zip(DAYS,values):
        amp,step,error=overlap(day,name,model,second)
        if amp>bound+error+1.e-7:raise ValueError('amplitude bound violated')
        result.update({k+day:v for k,v in dict(rms_hz=rms,rms_bins=rms/df,
                equiv_rms_m_per_s=rms*C/r['freq'],ddm=ddm,coh=amp,sample_step=step,interp_bound=error).items()})
    result['min_coh']=min(result['coh13'],result['coh21'])
    result['max_rms_bins']=max(result['rms_bins13'],result['rms_bins21'])
    result['dm_ok']=int(max(result['ddm13'],result['ddm21'])<=DMTOL)
    result['coarse']=int(result['dm_ok'] and result['max_rms_bins']<=1.5)
    result['coarse_rate']=int(result['coarse'] and result['rate_ok'])
    result['final']=int(result['dm_ok'] and result['min_coh']>=CUTOFF)
    result['final_same_turn']=int(result['final'] and abs(result['cycle_slip'])<.5)
    return result

def score(rows,df,dw):
    ranks={k:0 for k in MODES}
    nearest={};selected={};n=0;evals=0
    for block in iter_batch(rows):
        modes=np.array([r['mode'] for r in block])
        a=np.asarray([[float(r[k]) for k in HEAD[2:]] for r in block])
        if not np.isfinite(a).all() or np.any(a[:,0]<=0) or np.any(a[:,0]>=.5/DT) or np.any(a[:,2:4]<0) or np.any(a[:,2]*a[:,3]>=.1):
            raise ValueError('bad parameter table')
        br=[]
        for r in block:
            if not r['id'] or r['mode'] not in MODES:raise ValueError('missing ID or invalid mode')
            ranks[r['mode']]+=1;br.append(ranks[r['mode']])
        for name in TARGETS:
            v=[screen(d,name,a) for d in DAYS]
            rms=np.maximum(v[0][0],v[1][0])/df
            dm=np.maximum(v[0][1],v[1][1])
            upper=np.minimum(v[0][2],v[1][2])
            maybe=(dm<=DMTOL)&((rms<=1.5)|(upper>=CUTOFF-1.e-7))
            todo=set(np.flatnonzero(maybe).tolist())
            for mode in MODES:
                for key,inds in [('all',modes==mode),('dm',(modes==mode)&(dm<=DMTOL))]:
                    j=np.flatnonzero(inds)
                    if not len(j):continue
                    i=j[rms[j].argmin()];tag=(mode,name,key)
                    if tag not in nearest or rms[i]<nearest[tag][0]:
                        nearest[tag]=(rms[i],(name,n+i+1))
                        todo.add(i)
            for i in sorted(todo):
                m=metrics(name,block[i],br[i],n+i+1,[[x[i].item() for x in day] for day in v],df,dw)
                evals+=1
                selected[name,n+i+1]=m
        n+=len(block)
    final=[]
    for key,m in selected.items():
        for kind in ['all','dm']:
            m['nearest_'+kind]=int(nearest.get((m['mode'],m['source'],kind),(None,None))[1]==key)
        if any(m[k] for k in ['coarse','final','nearest_all','nearest_dm']):final.append(m)
    return sorted(final,key=lambda a:(a['mode'],a['source'],a['rank'])),ranks,evals

def iter_batch(rows):
    block=[]
    for r in rows:
        block.append(r)
        if len(block)==4096:yield block;block=[]
    if block:yield block

def summary(out,ranks):
    report={}
    for mode in MODES:
        if not ranks[mode]:continue
        group={}
        for name in TARGETS:
            a=[z for z in out if z['mode']==mode and z['source']==name]
            v={}
            for k in ['coarse','coarse_rate','final','final_same_turn','nearest_all','nearest_dm']:
                matches=[q for q in a if q[k]]
                v[k]={'n':len(matches),'first_rank':matches[0]['rank'] if matches else None,
                      'first_id':matches[0]['id'] if matches else None}
            group[name]=v
        report[mode]=group
    return report

def old_comparison():
    path=ROOT/'results/arc/micro'
    out=[]
    for d in DAYS:
        with (path/('binary_'+d+'.csv')).open() as fi:
            for r in csv.DictReader(fi):
                if r['name'] in TARGETS:
                    if r['day']!=d or r['mode'] not in MODES:raise ValueError('bad V2 data')
                    out.append({k:r[k] for k in ['day','name','mode','coarse_max','correct_rate_max','correct_rate_above']})
    if len(out)!=8:raise ValueError('incomplete V2 diagnostics')
    return out

def self_test():
    mock=[]
    for name in TARGETS:
        ra=refdata('13',name)[1];rb=refdata('21',name)[1]
        w=refdata('13',name)[2]
        if name=='ae':
            # Reconcile two reference phases in this synthetic check only.
            w+=math.remainder(rb['phi']-ra['phi']-w*SEP,TAU)/SEP
            p=ra['phi']-w*(N*DT/2)+np.pi
        else:
            p=w*((OBS['am13']['ref_tdb']-ra['T0'])*86400.-4148.808*ra['dmcat']/1708.5517578125**2)+np.pi
        trial=dict(id=name,mode='34',f=.5*(ra['freq']+rb['freq']),dm=ra['dm'],w=w,x=ra['x'],phase=p%TAU)
        mock.extend([trial,dict(trial,id='bad_dm',dm=ra['dm']+.751),dict(trial,id='wrong_night',w=w+np.pi/SEP),
                     dict(trial,id='one_turn',w=w+TAU/SEP),dict(trial,id='far',f=trial['f']+25.,mode='40')])
        for d in DAYS:
            a=np.array([[trial[k] for k in HEAD[2:]]]);s=screen(d,name,a)
            q,_,_=overlap(d,name,a[0],s[-1][0])
            if q<.99:raise AssertionError((name,d,q))
    result,ranks,_=score(mock,DEFAULT_DF,DEFAULT_DW)
    if {q['id'] for q in result if q['final_same_turn']}!=set(TARGETS):raise AssertionError('synthetic direct')
    if {(q['source'],q['id']) for q in result if q['final']}!={('ae','ae'),('aq','aq'),('aq','one_turn')}:raise AssertionError('synthetic alias')
    if any(q['id']=='wrong_night' and q['final'] for q in result):raise AssertionError('cross-night shift')
    if ranks!={'34':8,'40':2}:raise AssertionError('ranks')
    print(json.dumps([dict(name=q['source'],coh13=q['coh13'],coh21=q['coh21'],rank=q['rank']) for q in result if q['final']]))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',nargs='?',type=Path);cli.add_argument('output_prefix',nargs='?',type=Path)
    cli.add_argument('--stage',choices=['coarse','final'],default='final')
    cli.add_argument('--df',type=float,default=DEFAULT_DF);cli.add_argument('--dw',type=float,default=DEFAULT_DW)
    cli.add_argument('--self-test',action='store_true')
    opt=cli.parse_args()
    if opt.self_test:self_test();return
    if not opt.input or not opt.output_prefix or not (opt.df>0 and opt.dw>0):cli.error('requires input and output_prefix, df and dw positive')
    path=opt.input.resolve();dest=opt.output_prefix.resolve()
    out=Path(str(dest)+'.csv');rec=Path(str(dest)+'.json')
    if path.suffix!='.csv' or any('validation' in p.parts or '20250430' in str(p) for p in (path,dest)) or path in (out,rec):
        cli.error('use distinct discovery CSV and output prefix')
    with path.open(encoding='utf-8-sig',newline='') as fi:
        data=csv.DictReader(fi)
        if not set(HEAD)<=set(data.fieldnames or ()):cli.error('missing CSV fields')
        rows,ranks,evals=score(data,opt.df,opt.dw)
    if not rows:raise ValueError('empty candidates')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as fo:
        w=csv.DictWriter(fo,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    info=dict(stage=opt.stage,input_sha256=digest(path),output_sha256=digest(out),program_sha256=digest(Path(__file__)),
              reference_sha256=digest(ROOT/'input/known.json'),rows=ranks,overlaps_evaluated=evals,df=opt.df,dw=opt.dw,
              targets=summary(rows,ranks),prior_v2=old_comparison(),
              rules=['Ranks use CSV order within each mode. Both thresholds are reported for any input stage.',
              'Coarse RMS is per-night, equally weighted at the 57 active short-segment centres in station frequency. Maximum <=1.5 Fourier bins and per-day DM error <=0.75.',
              'coarse_rate additionally requires angular orbital-rate error <=1.1 dw. V2 counts are per-day, different 19-block scoring, not strict final matches.',
              'Final needs fundamental coherence >=0.70 and DM offset <=0.75 on BOTH nights on the same row. No orbital phase reset or fitted timing parameters. Constant spin phase free each night.',
              'All 57 training segments on each date use 507904 retained samples. The coarse and final flags measure timing associations, not flux detection or discovery significance.',
              'cycle_slip is angular-rate error times epoch spacing / (2*pi). final_same_turn adds |cycle_slip|<0.5. This diagnostic cannot determine orbit uniqueness.',
              'Nearest means minimum of the worst-night RMS across all rows or across DM-compatible rows. Equivalent velocities use station frequency divided by reference spin frequency.'])
    rec.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:info[k] for k in ['stage','rows','targets']}))
if __name__=='__main__':main()
