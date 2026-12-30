"""Post-search, equal-budget V3 benchmark on two known-frequency tiles.

Run python3 -B src/v3_bench_report.py. Outputs report/veil3/benchmark.csv
and report/veil3/benchmark.json. No candidate generation or sky search.
All ranks are within one mode, one target tile, one K and one stage.
"""
from pathlib import Path
from collections import Counter
import csv, json, math
import numpy as np
import v3_benchmark as B

ROOT=B.ROOT
D=ROOT/'results/veil3/search'
DEST=ROOT/'report/veil3'
KS=(1,183)
STAGES=('coarse','fit','polish')
FLAGS=('coarse','coarse_rate','final','final_same_turn')
HASH={}


def expect(ok,why):
    if not ok:raise ValueError(why)


def record(path):
    expect(path.is_file() and not path.is_symlink() and path.resolve()==path,'unexpected path '+str(path))
    HASH[str(path.relative_to(ROOT))]=B.digest(path)
    return path


def table(p):
    with record(p).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def verify_table(rows,stage,mode,name,k,budget,tile,previous):
    expect(len(rows)==budget>0, 'unequal or empty budget')
    ids=[r['id'] for r in rows]
    prefix=f'B{mode}_{k}_{name}_'
    wanted=[prefix+str(i) for i in range(1,budget+1)]
    expect(ids==wanted if stage=='coarse' else sorted(ids)==sorted(wanted),'unexpected candidate IDs')
    previous_score=math.inf
    for r in rows:
        expect((r['mode'],r['lane'],int(r['K']))==(mode,name,k),'mode/target/K mixup')
        val=float(r['coarse' if stage=='coarse' else 'train'])
        expect(math.isfinite(val) and val<=previous_score,'unsorted scores')
        previous_score=val
        if stage=='coarse':
            # Tile selection uses f13. The second epoch can be displaced by one bin.
            x=float(r['f13']);y=float(r['f21'])
            expect(tile[0]<=x<tile[1] and abs(x-y)<=B.DEFAULT_DF+1e-10,'frequency selection')
            expect(abs(.5*(x+y)-float(r['f']))<=1e-10,'wrong seed frequency')
        else:
            old=previous[r['id']]
            expect((float(r['coarse']),float(r['dm']))==(float(old['coarse']),float(old['dm'])),'changed lineage or DM')
            if stage=='polish':
                expect(all(float(r['first_'+a])==float(old[b]) for a,b in [('score','train'),('f','f'),('h','h')]),'changed first fit')


def all_metrics(rows,mode,name):
    # Re-evaluate even the rows screened out by the benchmark accelerator.
    # Cross-check the complete match sets with the official evaluator.
    result,ranks,_=B.score(rows,B.DEFAULT_DF,B.DEFAULT_DW)
    expect(ranks[mode]==len(rows),'candidate count')
    subset=[r for r in result if r['source']==name]
    a=np.array([[float(r[k]) for k in B.HEAD[2:]] for r in rows])
    values=[B.screen(d,name,a) for d in B.DAYS]
    full=[]
    for i,r in enumerate(rows):
        v=[[q[i].item() for q in s] for s in values]
        x=B.metrics(name,r,i+1,i+1,v,B.DEFAULT_DF,B.DEFAULT_DW)
        full.append(dict(x,score=float(r.get('train',r['coarse'])),h=int(r['h']) if 'h' in r else None))
    for flag in FLAGS:
        expect([x['id'] for x in subset if x[flag]]==[x['id'] for x in full if x[flag]],'screening changed '+flag)
    return full


def brief(r):
    if r is None:return None
    out={k:r[k] for k in ('id','rank','score','h','f','dm','period_h','x','phase','dperiod_s','dx_s','cycle_slip',
         'rms_bins13','rms_bins21','max_rms_bins','coh13','coh21','min_coh','ddm13','ddm21','dm_ok',*FLAGS)}
    out['coarse_rank']=int(r['id'].split('_')[-1])
    return out


def stage_report(a):
    d=[x for x in a if x['dm_ok']]
    out=dict(top=brief(a[0]),nearest=brief(min(a,key=lambda x:x['max_rms_bins'])),
        nearest_dm=brief(min(d,key=lambda x:x['max_rms_bins'],default=None)),
        max_min_coh_dm=brief(max(d,key=lambda x:x['min_coh'],default=None)))
    for flag in FLAGS:
        hits=[brief(x) for x in a if x[flag]]
        out[flag]=dict(n=len(hits),first=hits[0] if hits else None,hits=hits)
    return out


def flatten(m,name,k,budget,tile,stage,out):
    r=dict(mode=m,target=name,K=k,stage=stage,budget=budget['budget'],available=budget['available'],
           tile_lo_hz=tile[0],tile_hi_hz_exclusive=tile[1])
    keys=['rank','id','max_rms_bins','coh13','coh21','min_coh','ddm13','ddm21','dperiod_s','dx_s','cycle_slip']
    for prefix in ['top','nearest','nearest_dm','max_min_coh_dm']:
        for key in keys+(['score','coarse_rank','f','dm','h','period_h','x'] if prefix=='top' else []):
            r[prefix+'_'+key]=(out[prefix] or {}).get(key)
    for flag in FLAGS:
        r[flag+'_n']=out[flag]['n']
        for key in ('rank','id','coarse_rank','coh13','coh21','min_coh','dperiod_s','dx_s','cycle_slip','ddm13','ddm21'):
            r[flag+'_first_'+key]=(out[flag]['first'] or {}).get(key)
    return r


def aggregate(rows):
    res={}
    for k in KS:
        stages={}
        for st in STAGES:
            group=[r for r in rows if r['K']==k and r['stage']==st]
            expect(len(group)==4 and sum(r['budget'] for r in group)>0,'bad source-mode budget')
            metrics={}
            for flag in FLAGS:
                hits=[r for r in group if r[flag+'_n']]
                metrics[flag]=dict(mode_source_matches=len(hits),mode_source_total=4,
                    distinct_sources=len(set(r['target'] for r in hits)),distinct_total=2,
                    matched=[r['mode']+'_'+r['target'] for r in hits],
                    matched_rows=sum(r[flag+'_n'] for r in hits),
                    top1_matches=sum(r[flag+'_first_rank']==1 for r in hits))
            stages[st]=dict(rows=sum(r['budget'] for r in group),**metrics)
        res[str(k)]=stages
    return res


def run():
    HASH.clear()
    for p in [Path(__file__).resolve(),ROOT/'src/v3_benchmark.py',ROOT/'src/known.py',ROOT/'src/common.py',
              ROOT/'input/known.json',ROOT/'input/observations.json',
              *[ROOT/'results/arc/micro'/('binary_'+d+'.csv') for d in B.DAYS]]:
        record(p)
    out=[];detail={}
    for mode in B.MODES:
        path=D/mode
        bud=json.loads(record(path/'budget.json').read_text())
        b={k:table(path/f'bench{k}.csv') for k in KS}
        for k in KS:
            expect(Counter(r['lane'] for r in b[k])==Counter({s:bud[f'{s}_K{k}']['budget'] for s in B.TARGETS}),'bench coverage')
        for name in B.TARGETS:
            configs=[bud[f'{name}_K{k}'] for k in KS]
            allowance=min(64,*(q['available'] for q in configs))
            tile=configs[0]['tile']
            expected=B.refdata('13',name)[1]['freq']
            expect(tile[0]<=expected<tile[1] and abs(tile[1]-tile[0]-32*B.DEFAULT_DF)<1e-10,'target tile geometry')
            for k,config in zip(KS,configs):
                expect(config['budget']==allowance and config['tile']==tile,'budgets or tiles unequal across K')
                tag=f'{mode}_{name}_K{k}'
                item=dict(**config,stages={})
                prev={}
                for stage in STAGES:
                    rows=[r for r in b[k] if r['lane']==name] if stage=='coarse' else table(path/f'{stage}_{name}{k}.csv')
                    verify_table(rows,stage,mode,name,k,allowance,tile,prev)
                    summary=stage_report(all_metrics(rows,mode,name))
                    item['stages'][stage]=summary
                    out.append(flatten(mode,name,k,config,tile,stage,summary))
                    prev={r['id']:r for r in rows}
                detail[tag]=item
    counts=aggregate(out)
    prior=B.old_comparison()
    info=dict(scope='Known-frequency tiles of 32 bins each. Diagnostic model matching only. No global-rank or full-band recall claim.',
       rules=['Every rank is local to one direction, source tile, K and stage. All three stages retain the same IDs. K=1 and K=183 use the same row budgets within a tile.',
              'Coarse requires both nights RMS <=1.5 bins and both DM errors <=0.75. coarse_rate also imposes orbital-rate error <=1.1 DW.',
              'Final requires both guarded training-segment amplitude coherences >=0.70 and both DM errors <=0.75. final_same_turn adds absolute cycle slip <0.5.',
              'The top row is highest by input score. Nearest minimizes worst-night RMS. max_min_coh_dm maximizes the smaller coherence among DM-compatible rows.',
              'Signed errors are trial minus reference. The orbital timing is shared, with one arbitrary constant spin phase per night.',
              'V2 legacy day-specific summaries are diagnostics only. Its shorter frequency path check differs from these 57-segment, two-night metrics.',
              'Directions reuse measurements and count as two modes, not independent observations.'],
        days=B.DAYS,df_hz=B.DEFAULT_DF,dw_rad_per_s=B.DEFAULT_DW,guard=B.GUARD,training_segments=len(B.TRAIN),
        verified=True,input_sha256=HASH,measurements=detail,counts=counts,prior_v2=prior,
        prior_v2_rate_above=sum(int(q['correct_rate_above']) for q in prior),prior_v2_mode_source_days=len(prior))
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'benchmark.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    info['csv_sha256']=B.digest(DEST/'benchmark.csv')
    (DEST/'benchmark.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    for k,stages in counts.items():
        for stage,block in stages.items():
            print(k,stage,'rows',block['rows'],*(key+'='+str(block[key]['mode_source_matches']) for key in FLAGS))
    return info

if __name__=='__main__':run()
