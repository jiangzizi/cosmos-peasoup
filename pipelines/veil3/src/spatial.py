"""CPU same-epoch follow-up for fixed 00037 short-window peaks.

python3 -B src/spatial.py shortlist.json --out results/spatial [--include-ac]
Input is a JSON list of {day:13 or 21,id:...,windows:[[power,f_Hz,h,a,N,start,DM],...]}.
Use the fixed observing-frame frequency, not a barycentric frequency.
The default trajectory inverts the time warp of segment.cu.
Outputs are diagnostics, not independent detections or calibrated p-values.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from decimal import Decimal
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
META = BASE / 'input/spatial.json'
DATA = json.loads(META.read_text())
KEYS = ('am13', 'am21', 'at13', 'at21', 'ac13', 'ac21', 'n21')
FILES = DATA['beams']
DT, C, NS = .000306242990654, 299792458., 39931904
DM0, NDM, STEP = 233.5, 44, .25
DELAY = 4148.808*((1708.5517578125 - np.arange(128)*6.6875)**-2 - 1708.5517578125**-2)/DT
RAW = {'am': BASE/'input', 'at': BASE.parent/'core37x44',
       'ac': BASE.parents[1]/'datasets/Table6_Sheet2_nearest_beams_20261210',
       'n': BASE.parents[1]/'datasets/peasoup/0012'}
CACHE = Path(os.environ.get('ORBIT_CACHE', '/dev/shm/lumen_orbit'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def beams(day, include_ac=False):
    if day not in (13, 21):
        raise ValueError('Only the 13 and 21 April discovery epochs are accepted')
    return ['am'+str(day), 'at'+str(day)] + (['n21'] if day == 21 else []) + (['ac'+str(day)] if include_ac else [])


def lag(source, key):
    if source not in ('am13', 'am21') or key not in KEYS or source[-2:] != key[-2:]:
        raise ValueError('Use simultaneous beams')
    return float((Decimal(FILES[source]['mjd']) - Decimal(FILES[key]['mjd'])) *
                 86400 / Decimal(FILES[source]['tsamp']))


def angular_distances(key):
    def sep(p):
        a = math.radians(float(FILES[key]['ra'])-p['ra_deg'])
        b, d = map(math.radians,(float(FILES[key]['dec']),p['dec_deg']))
        return 7200 * math.degrees(math.asin(math.sqrt(math.sin((b-d)/2)**2 +
                                                     math.cos(b)*math.cos(d)*math.sin(a/2)**2)))
    return {name:round(sep(p),4) for name,p in DATA['targets'].items()}


def dedisperse(raw, scale, start, n, dm):
    """Fallback when the expected DM row is absent. CPU linear interpolation."""
    d = np.asarray(DELAY*dm, dtype=np.float32)
    k = d.astype(int)
    weight = np.asarray(d-k, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    for pos in range(0,n,32768):
        size = min(32768,n-pos)
        first = start + pos
        buf = np.array(raw[first:first+size+int(k.max())+1].T, dtype=np.float32, order='C')
        if buf.shape != (128,size+int(k.max())+1):
            raise ValueError('Dedispersion reads past end of observation')
        buf -= buf.mean(1)[:,None]
        buf *= scale[:,None]
        np.clip(buf,-5.,5.,out=buf)
        block = out[pos:pos+size]
        for c,shift in enumerate(k):
            v = buf[c,shift:shift+size+1]
            block += v[:-1] + (v[1:]-v[:-1])*weight[c]
    out -= out.mean()
    sd = out.std()
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError('Invalid dedispersed samples')
    np.clip(out/sd,-6.,6.,out=out)
    return out


class Store:
    def __init__(self, cache=CACHE, force_raw=False, verify=False):
        self.cache, self.force_raw, self.verify = Path(cache),force_raw,verify
        self.opened, self.info = {}, {}

    def open(self, key):
        if key in self.opened:
            return
        if key not in KEYS:
            raise ValueError('Unrecognized beam')
        meta = FILES[key]
        if ('_202504'+key[-2:]+'_') not in meta['file'] or Path(meta['file']).name != meta['file']:
            raise ValueError('Inconsistent observation name')
        p = self.cache / (key+'.npy')
        expected = None
        if p.is_symlink() and not self.force_raw:
            raise ValueError('Expected an ordinary observation-specific cache')
        if not self.force_raw and p.is_file():
            note = p.with_suffix('.json')
            if note.is_file():
                rec = json.loads(note.read_text())
                if (rec['key']!=key or rec['file']!=meta['file'] or rec['sha256']!=meta['sha256']
                    or rec['dms']!=[DM0+i*STEP for i in range(NDM)] or rec['samples']!=NS
                    or rec['dtype']!='float16' or abs(rec['dt']-DT)>1e-15):
                    raise ValueError(f'Unexpected metadata in {note}')
                expected = rec['cache_sha256']
            a = np.load(p, mmap_mode='r', allow_pickle=False)
            if a.shape!=(NDM, NS) or a.dtype!=np.float16:
                raise ValueError(f'Invalid cache dimensions in {p} ({a.shape}, {a.dtype})')
            source = 'float16_cache'
            self.opened[key] = (a,None)
        else:
            p = RAW[key[:-2]]/meta['file']
            if p.is_symlink():
                raise ValueError('Expected a regular filterbank file')
            expected = meta['sha256']
            with p.open('rb') as f:
                header = f.read(meta['header'])
            if p.stat().st_size != int(meta['size']) or hashlib.sha256(header).hexdigest()!=meta['header_sha256']:
                raise ValueError(f'Header or size mismatch {p}')
            raw = np.memmap(p,dtype='u1',mode='r',offset=meta['header'],shape=(39940063,128))
            std = raw[:500000].std(axis=0)
            if (std>8).sum()<64:
                raise ValueError('Too few usable channels')
            scale = np.asarray(np.where(std>8,1./np.maximum(8.,std),0.), dtype=np.float32)
            self.opened[key] = (raw,scale)
            source = 'cpu_linear_raw'
        sha = digest(p) if self.verify else None
        if self.verify and expected is not None and sha!=expected:
            raise ValueError(f'SHA mismatch {p}')
        self.info[key] = dict(input=str(p),method=source,sha256=sha,bytes=p.stat().st_size,
                              recorded_sha256=expected,mjd=meta['mjd'],
                              target_separation_arcsec=angular_distances(key))

    def get(self, key, row, start, n):
        if not (0<=row<NDM and start>=0 and n>0 and start+n<=NS):
            raise ValueError('Outside the DM or sample range')
        self.open(key)
        x,scale = self.opened[key]
        if scale is not None:
            return dedisperse(x,scale,start,n,DM0+STEP*row)
        v = x[row,start:start+n]
        if not np.isfinite(v).all() or not np.any(v):
            raise ValueError(f'Invalid DM row {key} {row}')
        return v


def select(windows):
    # Only disjoint intervals supply evidence to the joint statistic.
    # Earliest finish maximizes their number, independent of any peer data.
    work = []
    for idx,r in enumerate(windows):
        if len(r)!=7 or not np.isfinite(np.asarray(r,dtype=float)).all():
            raise ValueError('Expected seven finite numbers per window')
        power,f,h,a,n,start,dm = map(float,r)
        if not (int(h)==h and 1<=h<=16 and f>0 and f*h<.5/DT):
            raise ValueError(f'Invalid fundamental or harmonic count {f} {h}')
        if not (int(n)==n and n>=65536 and int(start)==start and 0<=start<=NS-n):
            raise ValueError(f'Invalid sample range {start} {n}')
        if not DM0<=dm<=DM0+(NDM-1)*STEP:
            raise ValueError('Outside the DM grid')
        work.append((int(start+n),int(start),idx,(power,f,int(h),a,int(n),int(start),dm)))
    end=0
    chosen=[]
    for stop,start,idx,w in sorted(work):
        if start>=end:
            chosen.append((idx,w))
            end=stop
    if not chosen:
        raise ValueError('No windows')
    return chosen


def coefficients(signals, f, hmax, a, lo, n, model, radius):
    """Fixed phase demodulation, then FFT of time-block sums for sidebands.

    The centre is the direct sum over the jointly valid samples. Frequency
    controls are offsets on the observing time axis. For offsets at harmonic
    h, take h times the same signed number of neighbouring fundamental bins.
    """
    m=len(signals)
    usable=len(signals[0])
    # At least 24 phase bins per fastest control cycle when n permits.
    width=max(1,usable//(24*radius*hmax))
    nb=(usable+width-1)//width
    partial=np.zeros((m,hmax,nb),dtype=np.complex128)
    stride=max(1,262144//width)
    for first in range(0,nb,stride):
        j=first*width
        k=min(usable,(first+stride)*width)
        t=(np.arange(j,k)+lo-.5*n)*DT
        u=t
        for _ in range(4 if model=='inverse' else 1):
            u=t-.5*(a/C)*u*u
        ph=np.exp((-2j*np.pi*f)*u)
        y=np.stack([x[j:k] for x in signals]).astype(np.float32)*ph
        for h in range(hmax):
            count=(k-j+width-1)//width
            v=y if k-j==count*width else np.pad(y,((0,0),(0,count*width-(k-j))))
            partial[:,h,first:first+count]=v.reshape(m,count,width).sum(axis=2)
            if h+1<hmax:
                y*=ph
    bins=np.arange(-radius,radius+1)
    spectra=np.stack([np.fft.fft(partial[:,h],axis=1)[:,bins*(h+1)] for h in range(hmax)],axis=1)
    if not np.all(np.isfinite(spectra)):
        raise ValueError('Nonfinite phasor')
    return spectra,nb,width


def scores(z):
    p=np.abs(z)**2
    med=np.median(p[:,np.arange(p.shape[1])!=p.shape[1]//2],axis=1)
    if not np.all(np.isfinite(med)) or np.any(med<=0):
        raise ValueError('Degenerate sidebands')
    s=np.sum(p/med[:,None],axis=0)
    return s/np.median(np.delete(s,len(s)//2))


def relation(src, other, fit, check):
    x,y=src[:,fit],other[:,fit]
    cr=(y*x.conj()).sum(1)
    xx=(abs(x)**2).sum(1);yy=(abs(y)**2).sum(1)
    if np.any(xx<=0) or np.any(yy<=0):
        raise ValueError('No variance to estimate beam correlation')
    beta=cr/xx
    rho=abs(cr)/np.sqrt(xx*yy)
    residual=other[:,check]-beta[:,None]*src[:,check]
    values=np.array([scores(src[:,check]),scores(other[:,check]),scores(residual)])
    return values,beta,rho


def metric(v):
    center=v[len(v)//2]
    return dict(rank=int((v>=center).sum()),ratio=float(center))


def summarize(s):
    return {name:metric(v) for name,v in zip(('source','raw','residual'),s)}


def evaluate(item, store, include_ac=False, model='inverse', radius=1024):
    day=item['day']
    if model not in ('inverse','quadratic') or radius<64 or radius%2:
        raise ValueError('Invalid model or sideband radius')
    names=beams(day,include_ac)
    source=names[0]
    signed=np.arange(-radius,radius+1)
    fit=(signed%2==0)&(abs(signed)>16)
    check=(signed%2!=0)|(signed==0)
    delays=[lag(source,k) for k in names]
    offsets=list(map(round,delays))
    if any(abs(x-y)>.01 for x,y in zip(offsets,delays)):
        raise ValueError('Unexpected fractional inter-beam offset')
    selected=select(item['windows'])
    tracks={k:[] for k in names[1:]}
    windows=[]
    for idx,(power,f,h,a,n,start,dm) in selected:
        lo=max(0,-start-min(offsets))
        hi=min(n,NS-start-max(offsets))
        if hi-lo<n-512 or hi-lo<=2*radius*h:
            raise ValueError('Insufficient common time in the requested windows')
        i=round((dm-DM0)/STEP)
        sig=[store.get(k,i,start+shift+lo,hi-lo) for k,shift in zip(names,offsets)]
        Z,bins,width=coefficients(sig,f,h,a,lo,n,model,radius)
        win=dict(index=idx,start=start,n=n,f=f,h=h,accel=a,dm=dm,used_dm=DM0+i*STEP,
                 common_start=start+lo,valid=hi-lo,seed_power=power,
                 bin_width_hz=1/(bins*width*DT),samples_per_bin=width,peers={})
        for peer,v in zip(names[1:],Z[1:]):
            s,beta,rho=relation(Z[0],v,fit,check)
            tracks[peer].append(s)
            win['peers'][peer]=dict(**summarize(s),rho_abs=rho.tolist(),
                 beta=[[float(b.real),float(b.imag)] for b in beta])
        windows.append(win)
    peers=[]
    for beam in names[1:]:
        v=np.stack(tracks[beam])
        # Min assesses recurrence. Sum permits intermittent signals.
        joint=summarize(np.min(v,axis=0)) if len(v)>=2 else None
        avg=summarize(np.mean(v,axis=0))
        peers.append(dict(beam=beam,offset_samples=offsets[names.index(beam)],
            exact_offset=delays[names.index(beam)],weakest=joint,mean=avg,
            median_rho=float(np.median([a for w in windows for a in w['peers'][beam]['rho_abs']]))))
    return dict(day=day,id=item['id'],source=source,model=model,positions=int(check.sum()),
                fit_positions=int(fit.sum()),input_windows=len(item['windows']),windows=windows,peers=peers)


def flat(result):
    for p in result['peers']:
        key=p['beam']
        row=dict(id=result['id'],day=result['day'],source=result['source'],beam=key,
                 sample_offset=p['offset_samples'],input_windows=result['input_windows'],
                 disjoint_windows=len(result['windows']),positions=result['positions'],median_rho=p['median_rho'])
        for name in ('source','raw','residual'):
            row[name+'_window_ranks']=' '.join(str(w['peers'][key][name]['rank']) for w in result['windows'])
            for k in ('weakest','mean'):
                row[name+'_'+k+'_rank']=p[k][name]['rank'] if p[k] else None
                row[name+'_'+k+'_ratio']=p[k][name]['ratio'] if p[k] else None
        yield row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('shortlist',type=Path)
    ap.add_argument('--out',type=Path,default=BASE/'results/spatial')
    ap.add_argument('--cache',type=Path,default=CACHE)
    ap.add_argument('--include-ac',action='store_true')
    ap.add_argument('--raw',action='store_true')
    ap.add_argument('--verify',action='store_true',help='Also hash mapped input files in full')
    ap.add_argument('--model',choices=('inverse','quadratic'),default='inverse')
    ap.add_argument('--radius',type=int,default=1024)
    opt=ap.parse_args()
    items=json.loads(opt.shortlist.read_text())
    if not isinstance(items,list) or not items:
        ap.error('Expected a nonempty JSON array')
    for it in items:
        beams(it['day'])
        select(it['windows'])
    if len({(it['day'],str(it['id'])) for it in items})!=len(items):
        ap.error('Expected distinct IDs within each day')
    opt.out.mkdir(exist_ok=True,parents=True)
    for file in ('summary.csv','windows.jsonl','audit.json'):
        if (opt.out/file).exists():ap.error('Select new --out directory')
    store=Store(opt.cache,opt.raw,opt.verify)
    with (opt.out/'summary.csv').open('x',newline='') as f, (opt.out/'windows.jsonl').open('x') as g:
        writer=None
        for item in items:
            r=evaluate(item,store,opt.include_ac,opt.model,opt.radius)
            print(json.dumps(r,allow_nan=False),file=g,flush=True)
            for row in flat(r):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
                print(row['id'],row['beam'],'before',row['raw_weakest_rank'],'after',row['residual_weakest_rank'],'of',row['positions'],flush=True)
            f.flush()
    meta=dict(candidates=len(items),inputs=store.info,shortlist_sha256=digest(opt.shortlist),
              metadata_sha256=digest(META),source_sha256=digest(Path(__file__)),
              outputs={f:digest(opt.out/f) for f in ('summary.csv','windows.jsonl')},
              model=opt.model,radius=opt.radius,dm_grid=[DM0,STEP,NDM],
              interpretation='Same-day diagnostics only. A conditional fit can subtract a real source. Angular distances are not gains or positions.')
    (opt.out/'audit.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
