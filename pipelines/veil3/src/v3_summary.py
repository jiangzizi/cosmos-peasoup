"""Reconstruct performance and candidate tables from archived records only."""
import json,csv,math,hashlib,numpy as np
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parents[1]
D=P/'results/veil3';R=P/'report/veil3'
def get(p):return json.loads(p.read_text())
def read(p):return list(csv.DictReader(p.open()))
def write(p,a):
    with p.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def by(name):return {r['id']:r for r in read(D/(name+'.csv'))}
def run():
    B=get(R/'benchmark.json');audit=get(D/'independent.json')
    assert audit['verified'] and B['verified'] and B['csv_sha256']==sha(R/'benchmark.csv')
    verify=get(D/'integrity.json');assert verify['blocks']==176
    for p,h in B['input_sha256'].items():assert sha(P/p)==h,p
    winners=by('positives')
    checks=[];trace=[]
    for mode in ('34','40'):
        p=D/'search'/mode
        for target in ('ae','aq'):
            b=get(p/'budget.json')[target+'_K1']['budget']
            a=np.load(p/f'tile_{target}.npy',allow_pickle=False)
            assert a.shape==(44,2,9,4)
            g=np.load(p/'grid.npy')
            for k in (1,183):
                l=get(p/'budget.json')[target+'_K'+str(k)]['tile'][0]
                candidates=[]
                df=1/(16*(2**19)*.000306242990654)
                for j,(code,ix) in enumerate(a):
                    for lane in ([8] if k==1 else range(8)):
                        for column in range(4):
                            val=int(code[lane,column])
                            if not val:continue
                            level=np.array([val>>32],dtype='u4').view('f4')[0]
                            candidates.append((float(level),val&32767,(val>>15)&32767,round(l/df)+8*column+int(ix[lane,column]),((val>>30)&3)-1,233.5+.25*j))
                saved=[r for r in read(p/f'bench{k}.csv')if r['lane']==target]
                assert len(saved)==b
                for r,(s,i,j,f,off,dm) in zip(saved,sorted(candidates,reverse=True)[:b],strict=True):
                    assert float(r['coarse'])==s and int(r['template13'])==i and int(r['template21'])==j
                    assert round(float(r['f13'])/df)==f and round(float(r['f21'])/df)==f+off and float(r['dm'])==dm
            m=next(r for r in read(R/'benchmark.csv') if r['K']=='183' and r['mode']==mode and r['target']==target and r['stage']=='polish')
            rows=[r for r in read(p/'trace.csv') if r['source']==target];trace.extend(rows)
            test=winners[m['top_id']];assert len(rows)==2 and all(r['id']==test['id'] for r in rows)
            checks.append(dict(mode='VLA'+mode,source='Ter5'+target,day13_rank=rows[0]['daily_rank'],day21_rank=rows[1]['daily_rank'],pair_rank=rows[0]['seed_rank'],budget=b,
               final_rank=m['final_first_rank'],f_hz=m['top_f'],dm=m['top_dm'],h=m['top_h'],orbital_h=m['top_period_h'],delta_period_s=m['top_dperiod_s'],
               coherence13=round(float(m['top_coh13']),12),coherence21=round(float(m['top_coh21']),12),same_cycle=m['final_same_turn_first_rank']=='1',test_stat=test['test_stat'],individual_p=test['individual_p']))
    write(R/'recoveries.csv',checks);write(R/'trace.csv',trace)
    src=read(D/'tested.csv');coefs={};alias=by('alias128');har=by('harmonics')
    sp={(r['id'],r['day']):r for r in read(D/'spatial.csv')if r['split']=='test'}
    raw={(s,d):by('channels_'+s+'_'+d)for s in ('train','test') for d in ('13','21')}
    out=[];keys={}
    for i,x in enumerate(src):
        r=x['id'];m=x['mode']
        par=tuple(float(x[k]) for k in ['f','w','x','phase','dm','h'])+(x['mask13'],x['mask21'])
        keys.setdefault(par,len(keys)+1)
        v=dict(rank=i+1,id=r,model_id=keys[par],direction='VLA'+m,lane=x['lane'],K=x['K'],
              f_hz=x['f'],spin_ms=1000/float(x['f']),dm=x['dm'],orbital_h=math.tau/3600/float(x['w']),x_light_sec=x['x'],
              omega=x['w'],phase=x['phase'],h=x['h'],train=x['train'],z13=x['z13'],z21=x['z21'],test_stat=x['test_stat'],
              single_p=x['individual_p'],corrected_p=x['family_p'])
        for d in ['13','21']:
            for s in ['train','test']:
                q=raw[s,d][r];v[s+'_peak_dm'+d]=q['peak_dm'];v[s+'_DMpass'+d]=q['near'];v[s+'_at_dm'+d]=q['at_dm'];v[s+'_at_zero'+d]=q['at_zero']
            v['phase_rank'+d]=sp[r,d]['phase_rank'+m]
            v['mask'+d]=x['mask'+d]
        v.update(overlap_flag=alias[r]['flag'],strong_matches=alias[r]['strong_count'],rfi_risk=alias[r]['rfi'],H2plus_max_min=har[r]['H2plus_max_min'])
        out.append(v)
    write(R/'candidates.csv',out)
    picked=[]
    for v in out:
        if not any(abs(float(r['f_hz'])-float(v['f_hz']))<.008 for r in picked):picked.append(v)
        if len(picked)==10:break
    write(R/'top10.csv',[{k:v[k]for k in list(v)[:20]}for v in picked])
    parts=[]
    for v in verify['checks']:
        m=v['mode'];p=D/v['lane']/m
        for k in ([1,183] if v['lane']=='search' else [183]):
            rows=read(p/f'polish_wide{k}.csv')
            parts.append(dict(direction=m,lane=v['lane'],K=k,paired_blocks=v['paired_K'+str(k)],all_blocks=v['dm_frequency_blocks'],
                fits=len(rows),locked=sum(r['mode']==m and r['K']==str(k) and r['lane']==rows[0]['lane'] for r in src)))
    write(R/'coverage.csv',parts)
    summary=dict(primary=get(D/'score.json'),science_rows=len(out),distinct_models=len(keys),positive_both=sum(min(float(r['z13']),float(r['z21']))>0 for r in out),
           fits=sum(r['fits'] for r in parts),train_dm_both=sum(r['train_DMpass13']==r['train_DMpass21']=='1' for r in out),
           test_dm_both=sum(r['test_DMpass13']==r['test_DMpass21']=='1' for r in out),n_strong_alias=sum(int(r['strong_matches'])>0 for r in out),
           paired_not_day_winners=sum(not int(r['won_single']) for r in trace),
           median_spatial_overlap={d:float(np.median([float(r['overlap'])for (k,day),r in sp.items() if day==d])) for d in ('13','21')},
           checked_proposals=504,source_tiles=2,lock=audit['lock_sha256'])
    assert summary['fits']==4583 and len(out)==96 and sum(v['locked'] for v in parts)==96
    (R/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in summary.items() if k!='primary'})
if __name__=='__main__':run()
