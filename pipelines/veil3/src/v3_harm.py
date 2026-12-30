"""Pulse-comb supplement. Joint multi-orbit selection without a fundamental-only maximum."""
import v3_scan as scan
from v3_base import *
import torch as t
def power(x):
    out=[];ix=t.arange(WIDTH,device='cuda')
    for v in x.reshape(19,4*S).split(4):
        z=t.fft.rfft(v.float(),n=8*S)[:,:4*S]
        p=z.abs().square().view(len(v),-1,1024)
        den=t.minimum(p,10*p.mean(2,keepdim=True)).mean(2,keepdim=True)
        p=(p/den.clamp_min(1.e-12)).clamp_(max=6.).sub_(1.).view(len(v),-1)
        s=p[:,(ix+1)//2];cnt=t.ones(WIDTH,device='cuda')
        for h in range(2,9):
            n=min(WIDTH,(8*S-2)//h+1)
            s[:,:n]+=p[:,(ix[:n]*h+1)//2];cnt[:n]+=1
            if h==3:low=s*cnt.rsqrt()
        out.append(t.stack([low,s*cnt.rsqrt()],2).half())
    return t.cat(out)
if __name__=='__main__':
    scan.power=power;scan.D=D/'harmonic'
    scan.run(sys.argv[1],len(DMS))
