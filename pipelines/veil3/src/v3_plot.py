"""Render the measured local benchmark and a separate whole-search test."""
from v3_summary import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
if font.exists():font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':['DejaVu Sans','Hiragino Sans GB' if font.exists() else 'Noto Sans CJK SC'],
'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
'axes.edgecolor':'#a7b3bd','axes.labelcolor':'#344f68','ytick.color':'#344f68','xtick.color':'#344f68','ytick.major.size':0})
ink='#12334c';teal='#097768';blue='#5055a9';red='#ba4229';gray='#596f81'
fig=plt.figure(figsize=(13,7.75))
fig.text(.042,.92,'Lumen Orbit Veil 3    /    Terzan 5',fontsize=18,color=ink,fontweight='bold')
fig.text(.042,.865,'两颗基准源均在各自频段回收。全频搜索的 96 条科学候选中，没有通过整批校正的信号。',fontsize=12,color=ink)
a=fig.add_axes([.122,.534,.346,.236]);b=fig.add_axes([.585,.534,.373,.236])
g=fig.add_axes([.073,.132,.397,.249]);q=fig.add_axes([.586,.132,.372,.249])
for ax,title in zip([a,b,g,q],['正确轨道在单夜候选中的原排名','已知频率小区间的严格回收数','留出时段的相位支持','全频搜索的整批对照']):
    ax.set_title(title,loc='left',pad=12,fontsize=12,color=ink)
    ax.set_axisbelow(True);ax.grid(axis='y',lw=.7,c='#e2ebef')
bench=read(R/'recoveries.csv')
for i,v in enumerate(bench):
    y=3-i;x1=int(v['day13_rank']);x2=int(v['day21_rank'])
    a.plot([x1,x2],[y,y],c='#bacad0',lw=2)
    for x,c in [(x1,teal),(x2,blue)]:a.scatter(x,y,c=c,s=58,zorder=4,edgecolor='white')
a.set(xticks=range(1,8),yticks=range(4),yticklabels=[v['mode']+'  '+v['source'] for v in bench[::-1]],ylim=(-.5,3.55),xlim=(.65,7.3),xlabel='同频率、同 DM 的名次（越小越好）')
a.legend(handles=[Line2D([],[],linestyle='none',marker='o',c=c,label=s) for s,c in [('4/13',teal),('4/21',blue)]],frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(1,1.29),fontsize=9)
br=read(R/'benchmark.csv')
for k,c,o in [('1','#a8bac6',-.17),('183',teal,.17)]:
    y=[sum(int(r['final_n'])>0 for r in br if r['K']==k and r['stage']==s)for s in ('coarse','fit','polish')]
    b.bar(np.arange(3)+o,y,width=.31,color=c,label='K='+k)
    for j,n in enumerate(y):b.text(j+o,n+.1,f'{n}/4',color=ink,ha='center')
b.set(xticks=range(3),xticklabels=['初始配对','相干精排','谐波精排'],ylim=(0,4.9),yticks=range(5),ylabel='源与方向组合数')
b.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
rows=read(R/'candidates.csv')
for m,c,marker in [('VLA34',teal,'o'),('VLA40',blue,'^')]:
    rr=[r for r in rows if r['direction']==m]
    g.scatter([float(r['z13']) for r in rr],[float(r['z21']) for r in rr],color=c,marker=marker,alpha=.79,s=19,label=m)
rr=[v for v in read(D/'positives.csv') if v['K']=='183']
g.scatter([float(r['z13']) for r in rr],[float(r['z21']) for r in rr],color=gray,marker='+',s=65,label='多解基准')
g.scatter(float(rows[0]['z13']),float(rows[0]['z21']),s=54,color=red,edgecolor='white')
g.annotate('228.336 Hz',(float(rows[0]['z13']),float(rows[0]['z21'])),xytext=(6,4),textcoords='offset points',color=red,fontsize=9)
g.axvline(0,c='#9aacb5',lw=.7);g.axhline(0,c='#9aacb5',lw=.7);g.legend(frameon=False,loc='upper left',fontsize=9)
g.set(xlabel='4/13 有符号投影 Z',ylabel='4/21 有符号投影 Z',xlim=(-3.3,4.4),ylim=(-3.3,4.25))
z=np.sort(np.load(D/'randomization.npz')['maxima'])
q.step(z,np.arange(len(z),0,-1)/len(z),where='pre',lw=2,color=teal)
p=float(rows[0]['corrected_p']);score=float(rows[0]['test_stat'])
q.scatter(score,p,s=45,color=red,edgecolor='white',zorder=3)
q.axhline(.01,ls='--',c=gray);q.axvline(score,ls=':',c=red,ymax=.8)
q.set(xlim=(1,4.4),ylim=(.0001,1.5),yscale='log',xlabel='每组的最高复核分数')
q.set_yticks([1,.1,.01,.001,.0001],['100%','10%','1%','0.1%','0.01%'])
q.text(.97,.89,f'实测 {score:.3f}   ·   校正后 {p:.2%}',ha='right',color=red,transform=q.transAxes,fontsize=10)
q.text(4.32,.013,'预设门槛 1%',color=gray,ha='right',fontsize=9)
fig.text(.045,.018,'两晚的加权方向复用同一批数据。基准每组精排预算相同，方向不计为独立天体。右下图显示 262,144 组反号对照达到相应分数的比例。',color=gray,fontsize=9.5)
fig.savefig(R/'summary.png',dpi=160)
