"""Trace the first-ranked benchmark rows back to their exact daily grid peaks.
Read only training spectra, after the ranking has been frozen."""
from v3_scan import *
def run(m):
    from v3_lock import verify
    verify()
    d=D/'search'/m;g=grid()
    li,cut=layout(g)
    a=t.tensor(li,device='cuda');b=t.tensor(cut,device='cuda')
    R=[tracks(day,g) for day in DAYS]
    bundles={day:streams(day) for day in DAYS}
    records=[]
    for name in ('ae','aq'):
        best=read(d/f'polish_{name}183.csv')[0]
        row=next(q for q in read(d/'bench183.csv') if q['id']==best['id'])
        j=int(np.rint((float(row['dm'])-233.5)*4))
        ps=[power(data(day,m,j,bundles[day])) for day in DAYS]
        fk=round(float(row['f13'])/DF);base=fk-4
        c,keep,peak=calculate(ps,R,b,a,base,10,True)
        code=c[:,4]
        sc,ia,ib,ofs=unpack(code)
        valid=(ia==int(row['template13']))&(ib==int(row['template21']))
        assert np.any(valid) and np.max(abs(sc[valid]-float(row['coarse'])))<1.e-4
        for index,day in enumerate(DAYS):
            ix=round(float(row['f'+day])/DF);bid=int(row['template'+day])
            p=ps[index][:,ix-200:ix+200].float().cpu().numpy()
            u=R[index].cpu().numpy()
            v=p[np.arange(19),200+np.rint(ix*u[:,:19,0]).astype(int)]
            z=np.column_stack([v.sum(1)*.229415733871,(v*u[:,:19,1,None]).sum(1)*u[:,19,0,None]]).max(1)
            h=np.searchsorted(cut,bid,side='right')-1
            check=int(keep[index,h,ix-base]&np.uint64(0xffffffff))>>2
            single=int(peak[index,ix-base]&np.uint64(0xffffffff))>>2
            assert check==bid and abs(float(z[bid]-z[cut[h]:cut[h+1]].max()))<.0001
            assert abs(float(z[single]-z.max()))<.0001
            rank=int(np.count_nonzero(z>z[bid]+1.e-5))+1
            records.append(dict(mode=m,source=name,id=best['id'],day=day,coarse_index=ix,dm=DMS[j],
               template=bid,orbital_stratum=h,winning_single_id=single,won_single=int(bid==single),
               daily_score=float(z[bid]),best_daily_score=float(z.max()),daily_rank=rank,
               night_models=len(g),matched_both=1,seed_rank=int(row['id'].split('_')[-1])))
    csvout(d/'trace.csv',records);log('trace',[(z['source'],z['day'],z['daily_rank'],z['won_single']) for z in records])
if __name__=='__main__':run(sys.argv[1])
