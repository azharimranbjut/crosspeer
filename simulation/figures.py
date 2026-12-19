"""Regenerate all manuscript figures from the locked evaluation, in PNG and PDF."""
from experiment import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,FancyArrowPatch,FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#73808b','xtick.color':'#283946','ytick.color':'#283946','axes.labelcolor':'#152c3a','pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'stix'})
ink='#162c40'; teal='#006f67'; blue='#285da0'; orange='#b74b21'; grey='#576373'
FIG=Path(__file__).resolve().parent/'figures'
FIG.mkdir(exist_ok=True)
def save(f,s):
    for ext in ['png','pdf']:
        f.savefig(FIG/(s+'.'+ext),dpi=400,bbox_inches='tight',pad_inches=.035,facecolor='white',metadata={'Creator':'CrossPeer research materials'})
    plt.close(f)
def diagram():
    fig,ax=plt.subplots(figsize=(7.8,3.12))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,780),ylim=(0,312));ax.axis('off')
    def txt(x,y,s,size=8.7,c=ink,b=False,ha='center'):
        ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal',linespacing=1.24)
    def line(x,y,u,v,c=grey,lw=.95,arr=True):
        if arr: ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=9,linewidth=lw,color=c,shrinkA=0,shrinkB=0))
        else: ax.plot([x,u],[y,v],lw=lw,c=c)
    def box(x,y,w,h,first,second,c=blue,bg='#f5f9fd'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05,rounding_size=5',fc=bg,ec=c,lw=1))
        txt(x+w/2,y+h*.68,first,8.9,c,True)
        txt(x+w/2,y+h*.30,second,9.3,ink)
    txt(3,296,'Completed slots',9.8,blue,True,'left')
    txt(199,296,'Historical context',9.8,blue,True,'left')
    txt(449,296,'Service forecast',9.8,blue,True,'left')
    for y,x0,col,lab in [(258,26,'#d1e3f4','32'),(233,122,'#87b1db','8'),(208,146,'#316aa7','2')]:
        ax.add_patch(Rectangle((x0,y-7),154-x0,14,fc=col,ec=blue,lw=.6))
        txt(x0-7,y,lab,8.4,blue,True,'right')
    ax.plot([158,158],[187,274],ls='--',lw=1,color=ink)
    txt(154,178,'t − 1',8.4)
    txt(24,178,'t − 32',8.4)
    box(199,199,205,67,'Means and prototypes',r'$q_t\,\longrightarrow\,[q_t,\,w(q_t)]$')
    box(449,199,142,67,'Ridge predictor',r'$\widehat{b}_t$ from past slots')
    line(161,232,199,232,blue);line(404,232,449,232,blue)
    line(520,199,520,142,blue)
    txt(535,168,'subtract',8.1,blue,False,'left')
    txt(3,147,'Current slot',9.8,teal,True,'left')
    txt(200,147,'Source means',9.8,teal,True,'left')
    for i,y in enumerate([112,74,36]):
        for d in (-7,7):
            line(31,y+d,87,y,teal,.8,False)
            ax.add_patch(Circle((24,y+d),5.5,facecolor='#c9e5df',edgecolor=teal,lw=.9))
        ax.add_patch(Circle((96,y),9,facecolor='#f2f9f7',edgecolor=teal,lw=1.1))
        txt(96,y,str(i+1),7.7,teal,True)
        line(105,y,189,y,teal)
        txt(217,y,[r'$x_{1,t}$',r'$x_{2,t}$',r'$x_{3,t}$'][i],10.2)
        line(238,y,295,74,teal,.85,False)
    ax.add_patch(Circle((307,74),12,facecolor='#e3f2ee',edgecolor=teal,lw=1))
    txt(307,74,'g',9.3,teal,True)
    txt(299,35,'Service',8.3,teal)
    box(405,46,158,95,'Source residuals',r'$r_{i,t}=x_{i,t}-\widehat{b}_t$',teal,'#f1f8f6')
    line(320,74,405,74,teal)
    txt(358,90,'keep i',8.2,teal)
    box(608,46,167,95,'Peer agreement',r'$S_i=\mathrm{mean}_{j\ne i}\ k(r_i,r_j)$',orange,'#fff8f4')
    line(563,94,608,94,teal)
    box(608,199,167,67,'Rank active sources','One score per source',orange,'#fff8f4')
    line(691,141,691,199,orange)
    txt(58,7,'Flow fragments',8.1,teal)
    txt(497,9,'Store the service mean for the next slot after scoring.',8.6,ink)
    save(fig,'Fig1_architecture')

def trace():
    base=SEED
    est=estimators(generate(base,16)[0],generate(base+1,6)[0],base+4)
    x,y,foc,age,dec=generate(base+3,12,'aligned')
    scores0=scores(x,est,False)[KEY][0].T
    z=x.mean(2)
    t=np.arange(W,W+48)
    mu=est[0][KEY].predict(z)[0,:48,0]
    fig,ax=plt.subplots(2,1,figsize=(7.6,3.55),sharex=True,gridspec_kw={'height_ratios':[.83,1.7]})
    fig.subplots_adjust(left=.09,right=.91,hspace=.16,top=.91,bottom=.14)
    a,b=ax
    for j in np.flatnonzero((foc[0]|dec[0]).any(axis=1)[:80]):
        a.axvspan(j-.5,j+.5,facecolor='#f9dcd0' if foc[0,j].any() else '#dcefea',zorder=-2)
    a.plot(t,z[0,t,0],'-',lw=1.5,color=ink,label='Observed mean')
    a.plot(t,mu,'--',lw=1.45,color=blue,label='Forecast')
    a.set_ylabel('Coordinate 1'); a.set_xlim(t[0]-.5,t[-1]+.5)
    a.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(-.02,1.0),borderaxespad=0,fontsize=8.3)
    cm=LinearSegmentedColormap.from_list('signal',['#d6e0eb','#ffffff','#9bbad0','#336e98','#15336a'])
    im=b.imshow(scores0[:,:48],extent=(t[0]-.5,t[-1]+.5,N+.5,.5),origin='upper',aspect='auto',cmap=cm,vmin=-4,vmax=12,interpolation='nearest')
    for mask,c,lab in [(foc,orange,'Aligned'),(dec,teal,'Independent')]:
        start=np.where(np.diff(np.r_[False,mask[0].any(1)])!=0)[0][::2]
        for j in start[start<80]:
            for row in np.flatnonzero(mask[0,j]):
                b.add_patch(Rectangle((j-.5,row+.5),4,1,fc='none',ec=c,lw=.83))
    b.set_xlabel('Slot index');b.set_ylabel('Source index')
    b.set_yticks([1,6,12,18,24]);b.set_xticks(np.arange(32,80,4))
    a.text(.664,1.17,'Aligned',color=orange,weight='bold',transform=a.transAxes,va='center',size=8.4)
    a.text(.81,1.17,'Independent',color=teal,weight='bold',transform=a.transAxes,va='center',size=8.4)
    cax=fig.add_axes([.929,.14,.014,.468]); cb=fig.colorbar(im,cax=cax,extend='both',ticks=[-4,0,4,8,12]);cb.ax.set_title('Score',fontsize=8.1,pad=6)
    save(fig,'Fig2_trace')
def plot_effects():
    data=pd.read_csv(OUT/'summary.csv').set_index(['scenario','method','metric'])
    fig,(a,b)=plt.subplots(1,2,figsize=(7.6,2.66),gridspec_kw={'width_ratios':[1.18,1]})
    fig.subplots_adjust(wspace=.55,left=.092,right=.99,bottom=.18,top=.83)
    for ax in (a,b):
        ax.grid(axis='y',color='#dde4e7',lw=.6,zorder=0)
        ax.tick_params(length=2.5,labelsize=8.6)
    a.set_ylim(.22,1.02)
    for m,desc,c,mark in [('W','Within-slot ranking',teal,'o'),('R','Recall',orange,'s')]:
        z=[data.loc['aligned',KEY,m+str(l)] for l in range(4)]
        y=np.array([q['mean'] for q in z]);lo=np.array([q['low'] for q in z]);hi=np.array([q['high'] for q in z])
        a.errorbar(np.arange(1,5),y,yerr=np.array([y-lo,hi-y]),fmt=mark+'-',lw=1.6,ms=4.2,color=c,capsize=3,zorder=3)
        a.text((1.68 if m=='W' else 3.02),(.893 if m=='W' else .495),desc,color=c,fontsize=8.7,weight='bold')
    a.set_xticks([1,2,3,4]);a.set_xlabel('Position in four-slot episode');a.set_ylabel('Probability')
    a.set_title('Aligned episodes',fontsize=9.6,weight='bold',loc='left',pad=9,color=ink)
    b.set_title('False positives by condition',fontsize=9.6,weight='bold',loc='left',pad=9,color=ink)
    keys=['aligned','independent','common','drift','tails']; labs=['Aligned mixture','Independent only','Benign alignment','Faster cycle','Heavy tails']
    rows=[data.loc[x,KEY,'fpr'] for x in keys]
    v=np.array([r['mean'] for r in rows])*100
    mx=max(v)*1.32
    b.grid(False); b.set_xlim(0,mx); b.set_ylim(-.55,4.55)
    b.axvline(1,ls='--',color=grey,lw=1,zorder=1)
    b.set_yticks(range(5),labs);b.set_xlabel('False positive rate (%)')
    b.invert_yaxis()
    for j,row in enumerate(rows):
        c=teal if v[j]<1.2 else orange
        b.hlines(j,0,v[j],color=c,lw=1.4)
        b.errorbar(v[j],j,xerr=[[v[j]-100*row['low']],[100*row['high']-v[j]]],color=c,fmt='o',ms=4,capsize=3)
        b.text(v[j]+mx*.055,j,f'{v[j]:.2f}',ha='left',va='center',fontsize=8.2,color=c)
    save(fig,'Fig3_stress')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        diagram(); trace(); plot_effects()
