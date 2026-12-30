"""Independent implementation of dispersion check on the 128 original 00037
channels. Evaluate active training samples first, held segments only after lock.
Includes a first-order correction for the orbit's instantaneous channel delay."""
from v3_base import *
import torch as t
def run(day,stage):
    assert day in DAYS and stage in ['train','test']
    if stage=='train':
        assert sha(D/'pool.csv')==load(D/'pool.json')['sha']
        records=read(D/'pool.csv')+read(D/'controls.csv')
    else:
        from v3_lock import verify
        verify()
        records=read(D/'locked.csv')+read(D/'controls.csv')
    k='am'+day;p=source(k);meta=OBS[k]
    assert sha(p)==meta['sha256']
    raw=np.memmap(p,'u1','c',offset=meta['header'],shape=(NS,128))
    sigma=t.from_numpy(raw[:500000]).cuda().float().std(0)
    gain=(sigma>8).float()/sigma.clamp_min(8.)
    params=[];masks=[];owners=[]
    for i,r in enumerate(records):
        for h in range(1,min(int(r['h']),int(.5/(DT*float(r['f']))))+1):
            params.append([float(r['f'])*h,float(r['w']),float(r['x']),float(r['phase']),float(r['dm'])])
            masks.append(asmask(r['mask'+day]));owners.append(i)
    masks=np.array(masks);F,W,X,PH,DM=t.tensor(params,dtype=t.float64,device='cuda').T[:,:,None]
    delay=t.tensor(DELAY*DT,device='cuda')
    sep=0. if day=='13' else SEP
    t.backends.cuda.matmul.allow_tf32=False
    chan=t.zeros((len(params),128),dtype=t.complex128,device='cuda')
    undelayed=t.zeros_like(chan)
    signed=t.zeros((len(params),NT),dtype=t.complex128,device='cuda')
    for seg in np.where(TRAIN if stage=='train' else TEST)[0]:
        mask=t.tensor(masks[:,seg],device='cuda')[:,None]
        for i in range(4):
            start=int(seg*S+i*131072)
            a=t.from_numpy(raw[start:start+131072]).cuda().float()
            a.sub_(a.mean(0)).mul_(gain).clamp_(-5.,5.)
            if i==0:a[:GUARD]=0.
            if i==3:a[-GUARD:]=0.
            s=t.arange(start,start+131072,dtype=t.float64,device='cuda')*DT
            co=meta['coef']
            z=s/12000.;u=t.full_like(z,co[7])
            for j in range(6,0,-1):u=u*z+co[j]
            u=s+u*z
            mid=(start+65535.5)*DT
            rate=1+np.polynomial.polynomial.polyval(mid/12000.,np.polynomial.polynomial.polyder(co))/12000.
            for q in range(0,len(params),128):
                h=slice(q,q+128);ang=W[h]*(u+sep)+PH[h]
                phi=TWOPI*((u+X[h]*t.sin(ang))*F[h]).remainder(1.)
                v=t.complex(t.cos(phi).float()@a,-t.sin(phi).float()@a)*mask[h]
                undelayed[h]+=v
                inst=rate*(1+W[h]*X[h]*t.cos(ang[:,65536:65537]))
                rot=TWOPI*F[h]*inst*DM[h]*delay
                y=v*t.exp(1j*rot)
                chan[h]+=y;signed[h,seg]+=y.sum(1)
    trial=t.arange(-2400,2401,dtype=t.float64,device='cuda')/8
    curves=[]
    for i in range(0,len(params),48):
        h=slice(i,i+48)
        rot=TWOPI*F[h]*(trial[None]-DM[h])
        a=t.exp(1j*(rot[:,:,None]*delay))
        z=t.bmm(a,chan[h,:,None]).squeeze(-1)
        curves.append((abs(z)**2/(abs(chan[h])**2).sum(1)[:,None].clamp_min(1.e-20)).cpu().numpy())
    grid=trial.cpu().numpy();energy=np.concatenate(curves)
    c=chan.cpu().numpy();un=undelayed.cpu().numpy()
    zero=abs(un.sum(1))**2/(abs(un)**2).sum(1).clip(1.e-12)
    out=[];curves=[]
    for i,r in enumerate(records):
        h=int(r['h']);dm=float(r['dm']);ii=np.where(np.array(owners)==i)[0]
        curve=energy[ii[:h]].sum(0);curves.append(curve)
        peak=grid[curve.argmax()]
        val=curve[round((300+dm)*8)]
        q=c[ii[0]].reshape(4,-1)
        wave=q.sum(1)/np.sqrt((abs(q)**2).sum(1).clip(1.e-12))
        contributions=(wave*np.exp(-1j*np.angle(q.sum()))).real
        out.append(dict(id=r['id'],day=day,stage=stage,dm=dm,peak_dm=peak,at_dm=val,at_zero=zero[ii[:h]].sum(),peak=max(curve),
             h1=float(energy[ii[0],round((300+dm)*8)]),positive=int(sum(contributions>0)),
             subbands=' '.join(f'{v:.4f}' for v in contributions),near=int(abs(peak-dm)<=.75 and val>2*zero[ii[:h]].sum())))
    csvout(D/f'channels_{stage}_{day}.csv',out)
    np.savez(D/f'channels_{stage}_{day}.npz',grid=grid,curves=np.array(curves,dtype='f4'),coeff=c,owner=owners,time=signed.cpu().numpy(),ids=[r['id'] for r in records])
    log(stage,day,'COMPLETE',len(out),'peak DM pass',sum(r['near'] for r in out))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
