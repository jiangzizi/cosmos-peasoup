"""Spatial diagnostics at exactly one supplied two-epoch model per candidate.

Usage: ORBIT_CACHE=... python -Bu src/arc_space.py INPUT.csv OUTPUT.csv
       python -B src/arc_space.py --test  # metadata and simulation only

INPUT has id,f,dm,w,x,phase,mask13,mask21 and optionally h (default 1).
Each 76-character binary mask is used as supplied. First and last 8192
samples of each segment are excluded in every beam. The train and test
selections are intersected separately with those visible segments, with
index 2 mod 4 held out. Each output row describes one epoch and split.

The 34/40 priors are intensity patterns, calibrated only approximately.
Use rank37, rank34, rank40 for directed power. extra_rank34/40 compare
in-phase evidence confined to peers after conditioning out primary noise.
phase_rank34/40 fix that comparison to the training primary phasor and
are defined on test rows only. info34/40 is the extra information relative
to the primary alone under each assumed pattern. A small info or a high
overlap makes the spatial diagnosis weak. High wrong34/40 suggests excess
power outside the pattern. Ranks include the central bin (one is best);
all are local diagnostics after selection, not localization or p-values.
A real source common to all beams can also be removed by regression.
"""
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
from common import ROOT, OBS, DT, DMS, N, cached, log
from spatial import lag

SEG = 1 << 19
NUM = 76
GUARD = 8192
VALID = SEG - 2 * GUARD
STRIDE = 64
BINS = VALID // STRIDE
K = 384
AXIS = np.arange(-K, K + 1)
FIT = (AXIS % 2 == 0) & (abs(AXIS) >= 8)
CHECK = (AXIS % 2 == 1) | (AXIS == 0)
ZERO = int(np.count_nonzero(CHECK) // 2)
DAYS = ('13', '21')
TARGETS = ('34', '40')
HELD = np.arange(NUM) % 4 == 2
assert VALID % STRIDE == 0 and 8 * K < BINS // 2
assert NUM * SEG <= N and np.count_nonzero(HELD) == 19
assert AXIS[CHECK][ZERO] == 0


def response(day):
    if day not in DAYS:
        raise ValueError('Unsupported observation')
    b = ['am'+day, 'at'+day] + (['n21'] if day == '21' else []) + ['ac'+day]
    meta = json.loads((ROOT/'results'/day/'response.json').read_text())
    offset = [round(lag(b[0], k)) for k in b]
    if b != meta['beams'] or offset != meta['interbeam_offsets']:
        raise ValueError('Beam order or time offset changed')
    if any(abs(lag(b[0], k) - j) >= .001 or abs(j) >= GUARD
           for k, j in zip(b, offset)):
        raise ValueError('Unaligned beams')
    for k in b:
        if '_202504'+day+'_' not in OBS[k]['file']:
            raise ValueError('Observation mismatch')
    return meta


def validate(row):
    f, dm, w, x, phase, h = [float(row.get(k, 1) if k == 'h' else row[k])
                             for k in ('f','dm','w','x','phase','h')]
    if not np.isfinite([f,dm,w,x,phase,h]).all() or h not in (1., 2., 3., 4., 5., 6., 7., 8.):
        raise ValueError('Bad timing parameters or harmonic depth')
    if not 0 < f*h < .5/DT or w < 0 or x < 0:
        raise ValueError('Outside supported range')
    ds = np.flatnonzero(np.abs(DMS-dm) < 1.e-7)
    if len(ds) != 1:
        raise ValueError('DM must be an exact cached trial, got '+str(dm))
    for d in DAYS:
        s = row['mask'+d]
        if len(s) != NUM or set(s) - set('01'):
            raise ValueError('Expected 76 binary visibility flags')
    return f, int(ds[0]), w, x, phase, int(h)


def phasor(module, seconds, day, f, w, x, phase):
    """Complex demodulation. Constant carrier origin is arbitrary per day."""
    m = OBS['am'+day]
    sep = (float(m['ref_tdb'])-float(OBS['am13']['ref_tdb']))*86400.
    v = seconds/12000.
    a = m['coef'][-1]
    for c in m['coef'][-2:0:-1]:
        a = a*v+c
    u = seconds+v*a
    z = u+x*module.sin(w*(u+sep)+phase)
    return module.exp((-2j*np.pi)*((f*z+(f*sep)%1.)%1.))


def selections(row, day):
    visible = np.fromiter((c=='1' for c in row['mask'+day]), dtype=bool)
    return (visible & ~HELD, visible & HELD)


def sidebands(bins):
    # bins: depth x beams x VALID/STRIDE. Periodic DFT in each retained
    # segment is identical to summing the same within-segment offset bin.
    # The center has no block approximation. A control uses h*k for h*f.
    return np.array([np.fft.fft(k, axis=-1)[:, AXIS*(i+1)]
                     for i, k in enumerate(bins)])


def measure(row, day, meta, cache):
    import torch as t
    f, di, w, x, phase, h = validate(row)
    segments = selections(row, day)
    keys = meta['beams']
    sums = t.zeros((2,h,len(keys),BINS),device='cuda',dtype=t.complex128)
    with t.inference_mode():
        for i in range(0,NUM,8):
            j = min(NUM,i+8)
            flags = [sel[i:j] for sel in segments]
            if not any(v.any() for v in flags):
                continue
            # All input beams are aligned to the sample clock of 00037.
            # No time or samples from any other epoch enter this fold.
            signals = []
            for a, shift in zip(cache, meta['interbeam_offsets']):
                start = i*SEG + GUARD + shift
                stop = j*SEG - GUARD + shift
                if not 0 <= start < stop <= N:
                    raise ValueError('Sample index outside cache')
                v = np.lib.stride_tricks.as_strided(
                    a[di,start:stop], shape=(j-i,VALID),
                    strides=(SEG*a.itemsize,a.itemsize),writeable=False)
                signals.append(np.ascontiguousarray(v))
            y = t.from_numpy(np.stack(signals)).cuda().float()
            ix = (t.arange(i,j,device='cuda',dtype=t.float64)[:,None]*SEG
                  +t.arange(GUARD,SEG-GUARD,device='cuda',dtype=t.float64))
            z = phasor(t,ix*DT,day,f,w,x,phase).to(t.complex64)
            phase_h = z
            for k in range(h):
                prod = (y*phase_h).view(len(keys), j-i, BINS, STRIDE).sum(-1)
                for q,v in enumerate(flags):
                    ids = np.flatnonzero(v)
                    if len(ids):
                        # Segment masks are exact. No interpolation into
                        # excluded blocks, even for partially visible days.
                        sums[q,k].add_(prod.index_select(1,t.from_numpy(ids).cuda())
                                      .sum(1,dtype=t.complex128))
                if k+1 < h:
                    phase_h = phase_h*z
    result = sums.cpu().numpy()
    return [(sidebands(z) if sel.any() else None, int(sel.sum()))
            for z,sel in zip(result,segments)]


def rank(v):
    return int(np.count_nonzero(v >= v[ZERO]))


def report_vector(out, p, name, suffix=''):
    out[name+suffix] = float(p[ZERO])
    out[name+'_rank'+suffix] = rank(p)


def covariance(train):
    """Zero-mean complex covariance. Bound contamination on fit sidebands."""
    scale = np.median(np.abs(train)**2,axis=1)/np.log(2.)
    if np.any(scale<=0):
        raise ValueError('Zero sideband variance')
    size = np.max(np.abs(train)**2/scale[:,None],axis=0)
    weight = np.minimum(1.,12./np.maximum(1.e-20,size))
    c = ((train*weight) @ train.conj().T)/weight.sum()
    # Ridge only to guard nearly singular covariance. The common-mode
    # regression below uses the measured complex, frequency-local response.
    c = .5*(c+c.conj().T)
    return c + np.identity(len(c))*c.trace().real/len(c)*1.e-6


def project(z, meta, train_center=None):
    """Complex GLS and Schur conditional residual in primary-noise units."""
    if z is None:
        return {}, None
    if not np.isfinite(z).all():
        raise ValueError('Non-finite spectrum')
    g = np.stack([meta['priors'][target] for target in TARGETS],axis=1)
    keys = meta['beams']
    power = np.zeros((len(keys), int(CHECK.sum())))
    resid = np.zeros_like(power[1:])
    unit = [];extra = [];fit = [];rel = [];var0 = [];cov_r = [];errors = []
    corr = [];total = np.zeros(power.shape[1])
    for q in z:
        c = covariance(q[:,FIT])
        y = q[:,CHECK]
        beta = c[1:,0]/c[0,0]
        zz = y[1:]-beta[:,None]*y[0]
        schur = c[1:,1:] - beta[:,None]*c[0,1:]
        # Compute both competing directions at their fixed priors.
        gg = g[1:]-beta[:,None]*g[:1]
        i0 = c[0,0].real
        val0 = y[0]/np.sqrt(i0)
        inv = np.linalg.solve(c,g)
        info = np.einsum('ij,ij->j',g,inv).real
        a = (inv.conj().T@y)/np.sqrt(info)[:,None]
        inv2 = np.linalg.solve(schur,gg)
        info2 = np.maximum(1.e-24,np.einsum('ij,ij->j',gg.conj(),inv2).real)
        b = (inv2.conj().T@zz)/np.sqrt(info2)[:,None]
        rel.append(info2*i0)
        var0.append(i0)
        cov_r.append(np.abs(c[1:,0])/np.sqrt(np.diag(c).real[1:]*i0))
        power += np.abs(y)**2/np.diag(c).real[:,None]
        resid += np.abs(zz)**2/np.diag(schur).real[:,None]
        total += np.sum(y.conj()*np.linalg.solve(c,y),axis=0).real
        unit.append(val0);extra.append(b);fit.append(a)
        corr.append(abs(g[:,0]@inv[:,1])**2/np.prod(info))
        # Contribution in a direction plus its orthogonal residual must
        # reconstruct the total norm. This also checks complex phases.
        errors.append(float(np.max(abs(a*np.sqrt(info)[:,None] -
                         val0[None,:]/np.sqrt(i0)-b*np.sqrt(info2)[:,None]))))
    unit,extra,fit,rel = map(np.asarray,(unit,extra,fit,rel))
    if max(errors)>1.e-5*max(1.,np.max(np.abs(z))):
        raise ArithmeticError('Conditional projection inconsistency')
    fields = dict(primary=float(power[0,ZERO]),rank37=rank(power[0]),
                  overlap=float(np.mean(corr)))
    # A diagram of the direction comparison is encoded by matched powers
    # and the remaining whitened energy orthogonal to that response.
    for k,target in enumerate(TARGETS):
        response = (np.abs(fit[:,k,:])**2).sum(0)
        fields['power'+target] = float(response[ZERO])
        fields['rank'+target] = rank(response)
        fields['wrong'+target] = float(total[ZERO]-response[ZERO])
        fields['wrong_rank'+target] = rank(total-response)
        fields['info'+target] = float(rel[:,k].mean())
        report_vector(fields,(np.abs(extra[:,k,:])**2).sum(0),'peer',target)
        def signed(phasor):
            template = phasor*np.sqrt(rel[:,k,None])
            den = np.sqrt(np.sum(abs(template)**2,axis=0))
            return np.sqrt(2.)*np.sum((extra[:,k,:]*template.conj()).real,axis=0)/np.maximum(1.e-30,den)
        report_vector(fields,signed(unit),'extra',target)
        if train_center is not None:
            # Common training phasor for center and all control offsets.
            phase_ref = train_center/np.sqrt(var0)
            report_vector(fields,signed(phase_ref[:,None]),'phase',target)
    fields['difference_34_minus_40']=fields['power34']-fields['power40']
    for i,name in enumerate(keys[1:]):
        beam = name[:-2]
        fields['rho_'+beam]=float(np.mean(cov_r,axis=0)[i])
        report_vector(fields,power[i+1],'raw','_'+beam)
        report_vector(fields,resid[i],'residual','_'+beam)
    return fields, z[:,0,K]


def selftest():
    rng=np.random.default_rng(316219)
    for day in DAYS:
        m=response(day)
        n=len(m['beams'])
        c=np.array(m['cov'])
        g=np.array(m['priors']['34'])
        z=np.linalg.cholesky(c) @ ((rng.normal(size=(2,n,len(AXIS)))+
                    1j*rng.normal(size=(2,n,len(AXIS))))/np.sqrt(2.))
        z[:,:,K]+=np.array([140.+98j,50.-30j])[:,None]*g
        out,ph=project(z,m)
        out2,_=project(z,m,ph)
        assert out['rank34']==1 and out['difference_34_minus_40']>0
        assert out['extra_rank34']==out2['phase_rank34']==1
        assert 0<out['overlap']<1
        # A pure noise-predicted copy of the primary must not survive the
        # spatial regression, even for an enormous apparent raw signal.
        z0=z.copy()
        for q in z0:
            C=covariance(q[:,FIT])
            q[:,K]=200*C[:,0]/C[0,0]
        nul,_=project(z0,m)
        assert nul['rank37']==1 and nul['peer34']<1.e-14
        # A synthetic coherent tone recovers at its fixed center after
        # demodulation, irrespective of the chosen (non-adjacent) blocks.
        freq,w,x,phase=315.26243,.00088,.044,1.23
        a0=np.arange(GUARD,SEG-GUARD)
        s=(a0+SEG*17)*DT
        unit=phasor(np,s,day,freq,w,x,phase)
        tone=unit.conj()
        tone=(tone.real+.4*(tone**2).real)*unit
        bins=np.stack([v.reshape(1,BINS,STRIDE).sum(2) for v in [tone,tone*unit]])
        spec=sidebands(bins)
        assert abs(spec[0,0,K]/VALID-.5)<1.e-4
        assert abs(spec[1,0,K]/VALID-.2)<1.e-4
        assert np.array_equal(np.argmax(abs(spec[:,0]),axis=1),[K,K])
        masks={'mask'+day:'1'*NUM}
        train,held=selections(masks,day)
        assert train.sum()==57 and held.sum()==19 and not np.any(train&held)
    log('arc_space self-test passed')


def run(src,dest):
    rows=list(csv.DictReader(src.open()))
    if not rows:
        raise ValueError('No candidates')
    for row in rows:
        validate(row)
    recs=[]
    for day in DAYS:
        meta=response(day)
        cache=[cached(k) for k in meta['beams']]
        for i,row in enumerate(rows):
            f,di,w,x,p,h=validate(row)
            spectra=measure(row,day,meta,cache)
            center=None
            for split,(z,n) in zip(('train','test'),spectra):
                fields,center=project(z,meta,center)
                recs.append(dict(id=row['id'],day=day,split=split,nseg=n,
                      valid_samples=n*VALID,positions=CHECK.sum() if n else 0,
                      h=h,f=f,dm=DMS[di],w=w,x=x,phase=p,**fields))
            if i%20==0:
                log('spatial',day,i+1,len(rows))
    names=dict.fromkeys(k for r in recs for k in r)
    with dest.open('x',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=names)
        writer.writeheader()
        writer.writerows(recs)
    log('COMPLETE',len(recs))


if __name__=='__main__':
    selftest()
    if sys.argv[1:]!=['--test']:
        if len(sys.argv)!=3:
            raise SystemExit('Expected INPUT.csv OUTPUT.csv or --test')
        run(Path(sys.argv[1]),Path(sys.argv[2]))
