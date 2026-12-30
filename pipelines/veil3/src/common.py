"""Restricted observation set. Only April 13 and 21 are addressable."""
import os,json,hashlib,time,ctypes as ct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OBS=json.loads((ROOT/'input/observations.json').read_text())
KEYS=('am13','am21','at13','at21','ac13','ac21','n21')
assert set(OBS)==set(KEYS)
DT=.000306242990654
C=299792458.
NS=39940063
N=39931904
DMS=np.arange(233.5,244.26,.25)
CACHE=Path(os.environ.get('ORBIT_CACHE','/dev/shm/lumen_orbit'))
DELAY=4148.808*((1708.5517578125-np.arange(128)*6.6875)**-2-1708.5517578125**-2)/DT
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<24),b''):h.update(b)
    return h.hexdigest()
def save(p,obj):
    p=Path(p);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2)+'\n')
    t.replace(p)
def source(key):
    if key not in KEYS:raise ValueError('Input not on discovery allowlist')
    item=OBS[key];day=key[-2:]
    name=item['file']
    if ('_202504'+day+'_') not in name or Path(name).name!=name:raise ValueError(name)
    base=Path(os.environ['LUMEN_DATA_ROOT'])  # set only for GPU replay
    paths=dict(am=ROOT/'input',at=base/'runs/core37x44',ac=base/'datasets/Table6_Sheet2_nearest_beams_20261210',n=base/'datasets/peasoup/0012')
    p=paths[key[:-2]]/name
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==int(item['size'])
    with p.open('rb') as f:head=f.read(item['header'])
    if hashlib.sha256(head).hexdigest()!=item['header_sha256'] or not head.endswith(b'HEADER_END'):raise ValueError('File identity')
    return p
def cached(key):
    if key not in KEYS:raise ValueError(key)
    meta=json.loads((CACHE/(key+'.json')).read_text())
    assert meta['sha256']==OBS[key]['sha256'] and meta['key']==key and meta['dms']==DMS.tolist()
    a=np.load(CACHE/(key+'.npy'),mmap_mode='c')
    assert a.shape==(len(DMS),N) and a.dtype==np.float16
    return a
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
