from fast import *
from style import *
import numpy as np
setup(); FD=data.FIG
E2=['letters','sharedwords','pool5','pool20','pool80','pool200']; X7=E2+['openvocab']
def cs(a): 
    e={'openvocab':'O','digit':'E1','nondigit':'E1'}.get(a,'E2'); return [(m,p,get(e,a,m,p)) for m,p in U if get(e,a,m,p) is not None]
# ---------------- Figure 1
fig,ax=plt.subplots(1,3,figsize=(7.0,2.15),gridspec_kw={'width_ratios':[1.25,1.05,0.9],'wspace':0.32})
a=ax[0]; xs=np.arange(7)
for p in PERTS:
    for m in MODELS:
        y=[float(cov(get('O' if k=='openvocab' else 'E2',k,m,p))) for k in X7]; a.plot(xs,y,color=PC[p],lw=0.5,alpha=0.55)
    a.plot([],[],color=PC[p],lw=1.0,label=PN[p] if p!='noise' else 'Gaussian noise')
mean=[np.mean([float(cov(c)) for _,_,c in cs(k)]) for k in X7]
a.plot(xs,mean,color='k',lw=1.5,marker='o',ms=3,label='Mean of 20 units')
a.set_xticks(xs); a.set_xticklabels(['Letters','Shared\nwords','Pool\n5','Pool\n20','Pool\n80','Pool\n200','Open\nvocab.'],fontsize=6.5); a.set_ylim(0,1.1); a.set_ylabel(r'Coverage$_{16}$'); minor(a,x=False)
a.legend(loc='lower left',handlelength=1.6,labelspacing=0.25); a.set_title('(a) Coverage by label condition')
a=ax[1]
for k in X7:
    cu=np.nanmean([curve(c) for _,_,c in cs(k)],0); ok=~np.isnan(cu); nfull=np.array([np.sum([not np.isnan(curve(c)[i]) for _,_,c in cs(k)]) for i in range(len(RANKS))]); ok&=(nfull==len(cs(k)))
    a.plot(np.array(RANKS)[ok],cu[ok],color=CC[k],label={'letters':'Letters','sharedwords':'Shared words','pool5':'Pool 5','pool20':'Pool 20','pool80':'Pool 80','pool200':'Pool 200','openvocab':'Open vocab.'}[k],ls='--' if k=='openvocab' else '-')
a.axvline(16,color='#999999',lw=0.6,ls=':'); a.set_xscale('log',base=2); a.set_xticks([1,4,16,64,256,1024]); a.set_xticklabels(['1','4','16','64','256','1024']); a.set_ylim(0,1.08); a.set_xlabel('Number of leading directions'); a.set_ylabel('Transfer relative to endpoint'); minor(a,x=False)
lg=a.legend(loc='lower right',handlelength=1.5,labelspacing=0.2,fontsize=6.2,frameon=True,framealpha=0.92,edgecolor='none',borderpad=0.2); a.set_title('(b) Accumulation over directions')
a=ax[2]
pts=[('letters',5),('sharedwords',5),('pool5',5),('digit',10),('pool20',20),('pool80',80),('pool200',200)]
off={'letters':0.86,'sharedwords':1.0,'pool5':1.16}
for k,M in pts:
    v=[rneed(c,.8) for _,_,c in cs(k)]; x=M*off.get(k,1.0)
    a.scatter([x]*len(v),v,s=5,color=CC[k],alpha=0.45,lw=0); a.scatter([x],[np.median(v)],s=22,color=CC[k],edgecolor='k',lw=0.5,zorder=3)
a.plot([3,300],[3,300],color='#999999',lw=0.6,ls=':'); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(3,330); a.set_ylim(1,330)
a.set_xticks([5,10,20,80,200]); a.set_xticklabels(['5','10','20','80','200']); a.set_yticks([1,4,16,64,256]); a.set_yticklabels(['1','4','16','64','256'])
a.set_xlabel('Distinct answer tokens in use'); a.set_ylabel(r'Directions for 80% of endpoint'); a.set_title('(c) Required directions')
a.annotate('digits',(10,np.median([rneed(c,.8) for _,_,c in cs('digit')])),xytext=(11.5,150),fontsize=6.3,color=CC['digit'],arrowprops=dict(arrowstyle='-',lw=0.4,color=CC['digit']))
fig.savefig(FD+'fig_dose.pdf'); plt.close(fig)
# ---------------- Figure 3: digit vs nondigit
fig,ax=plt.subplots(1,2,figsize=(3.35,1.6),gridspec_kw={'width_ratios':[1.2,1],'wspace':0.5})
a=ax[0]
for k,lab in (('digit','Digit positions'),('nondigit','Other positions')):
    allc=np.array([curve(c) for _,_,c in cs(k)])
    for row in allc: a.plot(RANKS,row,color=CC[k],lw=0.4,alpha=0.35)
    a.plot(RANKS,np.nanmean(allc,0),color=CC[k],lw=1.5,label=lab)
a.axvline(16,color='#999999',lw=0.6,ls=':'); a.set_xscale('log',base=2); a.set_xticks([1,16,256]); a.set_xticklabels(['1','16','256']); a.set_ylim(0,1.08); a.set_xlabel('Leading directions'); a.set_ylabel('Transfer / endpoint'); minor(a,x=False); a.legend(loc='lower right',handlelength=1.2,fontsize=6); a.set_title('(a) Same solutions')
a=ax[1]
for p in PERTS:
    xd=[float(cov(get('E1','nondigit',m,p))) for m in MODELS if get('E1','digit',m,p) is not None]; yd=[float(cov(get('E1','digit',m,p))) for m in MODELS if get('E1','digit',m,p) is not None]
    a.scatter(xd,yd,s=14,color=PC[p],label=PN[p] if p!='noise' else 'Noise',lw=0,alpha=0.9)
a.plot([0,1],[0,1],color='#999999',lw=0.6,ls=':'); a.set_xlim(0,1); a.set_ylim(0,1); a.set_xlabel(r'Cov$_{16}$, other'); a.set_ylabel(r'Cov$_{16}$, digit'); minor(a); a.legend(loc='lower right',handletextpad=0.1,labelspacing=0.15,fontsize=5.8,borderpad=0.1); a.set_title('(b) 16 units')
fig.savefig(FD+'fig_digit.pdf'); plt.close(fig)
# ---------------- Figure 4: local vs global
fig,a=plt.subplots(1,1,figsize=(3.35,1.75)); keys=X7+['digit','nondigit']; xs=np.arange(len(keys)); w=0.27
ser=[('rank16','16 shared','#2a78d6'),('readout_local','Row-local','#E64B35'),('endpoint','Complete basis','#bbbbbb')]
for i,(mth,lab,col) in enumerate(ser):
    mu=[np.mean([float(rate(c,mth)) for _,_,c in cs(k)]) for k in keys]; a.bar(xs+(i-1)*w,mu,w,color=col,label=lab,lw=0)
    for j,k in enumerate(keys):
        v=[float(rate(c,mth)) for _,_,c in cs(k)]; a.scatter([xs[j]+(i-1)*w]*len(v),v,s=1.5,color='k',alpha=0.35,lw=0,zorder=3)
a.set_xticks(xs); a.set_xticklabels(['Letters','Shared','Pool 5','Pool 20','Pool 80','Pool 200','Open','Digit','Non-digit'],fontsize=5.8,rotation=35,ha='right',rotation_mode='anchor'); a.set_ylim(0,1.2); a.set_ylabel('One-way transfer rate'); minor(a,x=False); a.grid(axis='x',visible=False)
a.legend(loc='upper center',ncol=3,handlelength=1.0,columnspacing=0.9,fontsize=6.3,bbox_to_anchor=(0.5,1.02))
fig.savefig(FD+'fig_local.pdf'); plt.close(fig)
# ---------------- Appendix: per-model curves
fig,ax=plt.subplots(1,5,figsize=(7.0,1.7),sharey=True,gridspec_kw={'wspace':0.08})
for a,m in zip(ax,MODELS):
    for k in X7:
        allc=np.array([curve(get('O' if k=='openvocab' else 'E2',k,m,p)) for p in PERTS]); cu=allc.mean(0); ok=~np.isnan(cu)
        a.plot(np.array(RANKS)[ok],cu[ok],color=CC[k],lw=1.0,ls='--' if k=='openvocab' else '-',label={'letters':'Letters','sharedwords':'Shared words','pool5':'Pool 5','pool20':'Pool 20','pool80':'Pool 80','pool200':'Pool 200','openvocab':'Open vocab.'}[k])
    a.set_xscale('log',base=2); a.set_xticks([1,16,256]); a.set_xticklabels(['1','16','256']); a.set_ylim(0,1.08); a.set_title(MS[m]); a.set_xlabel('Leading directions')
ax[0].set_ylabel('Transfer relative to endpoint'); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=7,fontsize=6.5,handlelength=1.6,columnspacing=1.2,bbox_to_anchor=(0.5,1.12))
fig.savefig(FD+'fig_curves_models.pdf'); plt.close(fig)
# ---------------- Appendix: depth
fig,ax=plt.subplots(1,2,figsize=(5.2,1.9),gridspec_kw={'wspace':0.36})
for k,ls in (('letters','-'),('sharedwords','-'),('pool200','-')):
    for m in MODELS:
        x=[(L)/NL[m] for L in LAY[m]]; ax[0].plot(x,[float(cov(get('E2',k,m,'gptq',L))) for L in LAY[m]],color=CC[k],lw=0.6,alpha=0.6,marker='o',ms=2)
        ax[1].plot(x,[float(rate(get('E2',k,m,'gptq',L),'endpoint')) for L in LAY[m]],color=CC[k],lw=0.6,alpha=0.6,marker='o',ms=2)
    ax[0].plot([],[],color=CC[k],label={'letters':'Letters','sharedwords':'Shared words','pool200':'Pool 200'}[k])
for a,yl,t in ((ax[0],r'Coverage$_{16}$','(a) Coverage'),(ax[1],'Endpoint transfer rate','(b) Complete-basis transfer')):
    a.set_xlabel('Relative depth of patched block input'); a.set_ylabel(yl); a.set_ylim(0,1.1); a.set_xlim(0.45,1.02); minor(a); a.set_title(t)
ax[0].legend(loc='lower left',handlelength=1.4)
fig.savefig(FD+'fig_depth.pdf'); plt.close(fig)
# ---------------- Appendix: margin deciles
fig,ax=plt.subplots(1,2,figsize=(5.2,1.9),gridspec_kw={'wspace':0.36})
for a,(e,k,t) in zip(ax,(('E2','letters','(a) Letters'),('O','openvocab','(b) Open vocabulary'))):
    for p in PERTS:
        acc=np.zeros(10)
        for m in MODELS:
            c=get(e,k,m,p); fl=np.zeros(c['n'],bool); fl[c['flips']]=True; r=np.zeros(10); kk=0
            for t_ in np.unique(c['tasks']):
                mk=c['tasks']==t_; mg=c['fp_margin'][mk]; dcl=np.minimum((np.argsort(np.argsort(mg,kind='stable'),kind='stable')*10//mk.sum()),9); r+=np.array([fl[mk][dcl==i].mean() for i in range(10)]); kk+=1
            acc+=r/kk
        a.plot(np.arange(1,11),acc/5,color=PC[p],marker='o',ms=2.5,label=PN[p] if p!='noise' else 'Gaussian noise')
    a.set_xlabel('Full-precision margin decile (1 is smallest)'); a.set_ylabel('Changed-decision rate'); a.set_xticks(range(1,11)); a.set_ylim(0,None); minor(a,x=False); a.set_title(t)
ax[0].legend(loc='upper right',handlelength=1.4)
fig.savefig(FD+'fig_margin.pdf'); plt.close(fig)
print('ok')
