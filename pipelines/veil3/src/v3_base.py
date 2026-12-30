from arc_base import *
D=ROOT/'results'/'veil3'
DF=1/(16*T)
LO=math.ceil(35/DF);HI=math.floor(580/DF)
WIDTH=((HI+4096)//1024+1)*1024
DW=(TWOPI/(1.25*3600)-TWOPI/(12*3600))/60
def grid():
    out=[]
    for i,w in enumerate(np.linspace(TWOPI/(12*3600),TWOPI/(1.25*3600),61)):
        for j in range(1,10):
            r=.000004*j;n=round(6.28*j)
            a=TWOPI*(np.arange(n)/n+(.381966*i+.13962*j)%1)
            out.extend(np.column_stack([np.full(n,w),r*np.cos(a),r*np.sin(a)]).tolist())
    return np.array(out)
def layout(g):
    nums=np.rint((g[:,0]-TWOPI/(12*3600))/DW).astype('i4')
    rad=np.rint(np.hypot(g[:,1],g[:,2])/.000004).astype('i4')
    key=3*nums+(rad-1)//3
    bounds=np.searchsorted(key,np.arange(184)).astype('i4')
    assert np.all(np.diff(bounds)>0) and bounds[-1]==len(g)<32768
    return (nums*16+rad).astype('i4'),bounds
def unpack(v):
    code=v.astype('u4')
    return (v>>32).astype('u4').view('f4'),code&32767,(code>>15)&32767,(code>>30).astype('i4')-1
