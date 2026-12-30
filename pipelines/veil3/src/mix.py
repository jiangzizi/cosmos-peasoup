"""Target-directed intensity combination. Ratios are soft trial weights,
not measurements of an instrumental beam pattern or positions."""
from common import *
from spatial import lag,angular_distances
def streams(day):
    day=str(day)
    assert day in ('13','21')
    keys=['am'+day,'at'+day]+(['n21'] if day=='21' else [])+['ac'+day]
    x=[cached(k) for k in keys]
    offsets=[round(lag(keys[0],k)) for k in keys]
    return keys,x,offsets
def weights(day,bundle):
    keys,x,off=bundle
    # Estimate short-timescale variance from disjoint data at several DMs.
    a=np.array([np.concatenate([v[j,1000+d:501000+d].astype('f') for j in (1,15,32,40)]) for v,d in zip(x,off)])
    c=np.cov(a)
    prior={'34':[1,.61,.84,.3] if len(x)==4 else [1,.61,.3],
           '40':[1,.48,.64,.20] if len(x)==4 else [1,.48,.20]}
    out={'37':[1.]+[0.]*(len(keys)-1)}
    for key,g in prior.items():
        w=np.linalg.solve(.85*c+.15*np.eye(len(keys)),np.array(g))
        out[key]=(w/np.sqrt(w@c@w)).tolist()
    save(ROOT/'results'/str(day)/'response.json',dict(day=day,beams=keys,interbeam_offsets=off,
        model='assumed signal vectors; measured time-series covariance with 15% diagonal shrinkage',
        priors=prior,cov=c.tolist(),weights=out,distances={k:angular_distances(k) for k in keys}))
    return out
def combined(bundle,w,index):
    import torch as t
    keys,x,off=bundle
    result=t.zeros(N,device='cuda')
    for stream,d,coef in zip(x,off,w):
        if abs(coef)<1.e-7:continue
        i=max(0,-d);j=min(N,N-d)
        result[i:j].add_(t.from_numpy(stream[index,i+d:j+d]).cuda(),alpha=coef)
    return result.half()
