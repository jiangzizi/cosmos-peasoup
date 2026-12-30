"""Veil 2: only the two discovery epochs are addressable. No validation inputs."""
from common import *
import csv,sys,math
from assess import csvout
D=ROOT/'results'/'arc'
DAYS=('13','21');MODES=('34','40')
S=2**19;NT=76;L=S*NT;GUARD=8192;T=S*DT;SPAN=L*DT
TRAIN=np.arange(NT)%4!=2
TEST=~TRAIN
FROZEN=201.60562838257442
SEP=(float(OBS['am21']['ref_tdb'])-float(OBS['am13']['ref_tdb']))*86400
TWOPI=2*np.pi
def read(p):
    with p.open() as fi:return list(csv.DictReader(fi))
def load(p):return json.loads(p.read_text())
def timing(day,s):
    assert day in DAYS
    c=OBS['am'+day]['coef']
    return s+np.polynomial.polynomial.polyval(s/12000.,c)-c[0]
def center_times(day):return timing(day,(np.arange(NT)+.5)*T)
def data(day,mode,dm_index,bundle,which='train'):
    import torch as t
    from mix import combined
    assert day in DAYS and mode in MODES and which in ('train','test')
    conf=load(ROOT/'results'/day/'response.json')
    assert conf['beams']==bundle[0] and conf['interbeam_offsets']==bundle[2]
    a=combined(bundle,conf['weights'][mode],dm_index)[:L].view(NT,S)
    mask=t.tensor(TEST if which=='train' else TRAIN,device='cuda')
    a[mask]=0;a[:,:GUARD]=0;a[:,-GUARD:]=0
    return a.reshape(L)
def permitted(freq):
    # Shelved line and its simple harmonic/subharmonic family are not promoted.
    reject=np.zeros_like(freq,dtype=bool)
    fs=1./DT/1.0000865
    for k in range(1,9):
        for h in range(1,5):
            f=abs((FROZEN*k+.5*fs)%fs-.5*fs)/h
            reject|=abs(freq-f)<.012+.00045*f
    return ~reject
def fmtmask(m):
    assert len(m)==76
    return ''.join('1' if x else '0' for x in m)
def asmask(s):return np.array(list(s))=='1'
