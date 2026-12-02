from fast import *
from style import *
import json
setup(); FD=data.FIG; X=json.load(open(data.STAT+'X.json'))
MC={'Qwen-7B':'#2a78d6','Qwen-14B':'#1b4f9c','Llama-8B':'#E64B35','Mistral-7B':'#00A087','Nemo-12B':'#7E6148'}
# alignment ladder
fig,a=plt.subplots(1,1,figsize=(3.35,1.75)); xs=[0,1,2,3.4]
for mn,v in X['align'].items():
    a.plot(xs[:3],[v['A0'],v['A1'],v['A2']],color=MC[mn],marker='o',ms=3,lw=0.9,label=mn); a.plot([xs[3]],[v['fix']],color=MC[mn],marker='s',ms=3.5,ls='none')
    a.plot([-0.45,3.85],[1/v['d']]*2,color=MC[mn],lw=0.4,ls=':')
a.axvline(2.7,color='#999999',lw=0.5); a.set_yscale('log'); a.set_ylim(1e-4,1.6); a.set_xlim(-0.45,3.85)
a.set_xticks(xs); a.set_xticklabels(['No shared\ntoken','One shared\ntoken','Same\npair','Lettered\nrows'],fontsize=6.5); a.set_ylabel('Mean squared cosine\nbetween decision axes'); a.grid(axis='x',visible=False)
a.text(1.0,1.9,'Open vocabulary, two candidates',ha='center',va='bottom',fontsize=6.3); a.legend(loc='upper left',fontsize=5.6,handlelength=1.2,labelspacing=0.12,borderpad=0.1)
fig.savefig(FD+'fig_align.pdf'); plt.close(fig)
# margin, single column
fig,ax=plt.subplots(1,2,figsize=(3.35,1.55),sharey=True,gridspec_kw={'wspace':0.08})
for a,(e,k,t) in zip(ax,(('E2','letters','(a) Letters'),('O','openvocab','(b) Open vocabulary'))):
    for p in PERTS:
        acc=np.zeros(10)
        for m in MODELS:
            c=get(e,k,m,p); fl=np.zeros(c['n'],bool); fl[c['flips']]=True; r=np.zeros(10); kk=0
            for t_ in np.unique(c['tasks']):
                mk=c['tasks']==t_; mg=c['fp_margin'][mk]; dcl=np.minimum((np.argsort(np.argsort(mg,kind='stable'),kind='stable')*10//mk.sum()),9); r+=np.array([fl[mk][dcl==i].mean() for i in range(10)]); kk+=1
            acc+=r/kk
        a.plot(np.arange(1,11),acc/5,color=PC[p],marker='o',ms=2,lw=0.9,label=PN[p] if p!='noise' else 'Noise')
    a.set_xlabel('Margin decile'); a.set_xticks([1,4,7,10]); a.set_ylim(0,0.58); minor(a,x=False); a.set_title(t)
ax[0].set_ylabel('Changed-decision rate'); ax[1].legend(loc='upper right',handlelength=1.3,fontsize=6,labelspacing=0.2)
fig.savefig(FD+'fig_margin_main.pdf'); plt.close(fig)
# broader evaluation curves (appendix)
import pandas as pd
m=data.broad(); m['flip']=m.flip.astype(bool)
def blk(g,col):
    f=g[g.flip]; e=f[col.replace('fwd','elig')]==1; return f[col][e].mean() if e.mean()>0.999 else np.nan
fig,ax=plt.subplots(1,2,figsize=(5.2,1.9),sharey=True,gridspec_kw={'wspace':0.08}); QC={'gptq':PC['gptq'],'awq':PC['awq'],'rtn':PC['rtn']}
for a,(reg,t) in zip(ax,(('fixed_choice','(a) Lettered fixed choice'),('open_vocab','(b) Open vocabulary'))):
    for q in ('gptq','awq','rtn'):
        for cid,c in m[(m.regime==reg)&(m.quantizer==q)].groupby('condition'):
            e=np.mean([blk(g,'fwd_endpoint') for _,g in c.groupby('task')]); cu=[np.mean([blk(g,f'fwd_rank{r}') for _,g in c.groupby('task')])/e for r in RANKS]
            a.plot(RANKS,cu,color=QC[q],lw=0.5,alpha=0.6)
        a.plot([],[],color=QC[q],label=PN[q])
    a.axvline(16,color='#999999',lw=0.6,ls=':'); a.set_xscale('log',base=2); a.set_xticks([1,4,16,64,256,1024]); a.set_xticklabels(['1','4','16','64','256','1024']); a.set_ylim(0,1.1); a.set_xlabel('Number of leading directions'); a.set_title(t); minor(a,x=False)
ax[0].set_ylabel('Transfer relative to endpoint'); ax[1].legend(loc='upper left',handlelength=1.4)
fig.savefig(FD+'fig_broad.pdf'); plt.close(fig); print('ok')
