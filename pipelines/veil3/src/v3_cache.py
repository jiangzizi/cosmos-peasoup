from common import *
import torch as t,sys
def prepare(key):
    p=source(key)
    CACHE.mkdir(exist_ok=True)
    item=OBS[key]
    out=CACHE/(key+'.npy')
    record=CACHE/(key+'.json')
    if record.exists() and out.exists():
        x=cached(key)
        assert sha(out)==json.loads(record.read_text())['cache_sha256']
        log(key,'cache already verified');return
    log(key,'verify input')
    digest=sha(p)
    if digest!=item['sha256']:raise ValueError('input sha mismatch')
    log(key,'GPU prepare')
    x=np.memmap(p,'u1','c',offset=item['header'],shape=(NS,128))
    std=t.from_numpy(x[:500000]).cuda().float().std(0)
    weight=(std>8).float()
    assert int(weight.sum())>=64
    scale=weight/std.clamp_min(8.)
    raw=t.empty((128,NS),dtype=t.half,device='cuda')
    for i in range(0,NS,262144):
        a=t.from_numpy(x[i:i+262144]).cuda().float()
        a.sub_(a.mean(0)).mul_(scale).clamp_(-5,5)
        raw[:,i:i+len(a)].copy_(a.T)
        del a
    t.cuda.synchronize()
    lib=ct.CDLL(str(ROOT/'bin/dedisp.so'))
    lib.launch.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
    y=t.empty(N,device='cuda')
    tmp=CACHE/(key+'.partial.npy')
    cache=np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=(len(DMS),N))
    for i,dm in enumerate(DMS):
        shifts=t.as_tensor(DELAY*dm,dtype=t.float32,device='cuda')
        if lib.launch(raw.data_ptr(),NS,shifts.data_ptr(),y.data_ptr(),weight.data_ptr(),N,0):raise RuntimeError('dedispersion kernel')
        y.sub_(y.mean()).div_(y.std()).clamp_(-6,6)
        cache[i]=y.half().cpu().numpy()
    del raw,cache
    t.cuda.empty_cache()
    tmp.replace(out)
    meta=dict(key=key,sha256=digest,dms=DMS.tolist(),channels=int(weight.sum()),samples=N,
              dtype='float16',dt=DT,cache_sha256=sha(out),file=item['file'],max_gpu_bytes=t.cuda.max_memory_allocated())
    save(record,meta)
    save(ROOT/'results'/'veil3'/(key+'.cache.json'),meta)
    log(key,'READY',meta['cache_sha256'],meta['channels'])
if __name__=='__main__':
    for k in sys.argv[1:]:prepare(k)
