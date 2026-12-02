from core18 import *
import fast,json
from style import *
import pandas as pd
import data; OUT=data.TAB; FD=data.FIG; setup()
ARMS=['letters','sharedwords','pool5','pool20','pool80','pool200','openvocab','digit','nondigit']; AN=fast.AN; PN=fast.PN
E=lambda a:{'openvocab':'O','digit':'E1','nondigit':'E1'}.get(a,'E2')
Z=json.load(open(data.STAT+'Z.json')); R=json.load(open(data.STAT+'R.json'))
def r80txt(med,ncens,n): return f'{med:.0f}' if med<512 else r'$>$256'
# main table
L=[r'\begin{tabular}{@{}lccccccc@{}}',r'\toprule',r' & Axis & \multicolumn{3}{c}{\cov{}} & \multicolumn{3}{c}{$R_{80}$} \\',r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',r'Condition & PR & PCA & Gradient & Difference & PCA & Gradient & Difference \\',r'\midrule']
for a in ARMS:
    z=Z[a]; L.append(f"{AN[a]} & {z['pr'][0]:.1f} & {z['p16']:.2f} & {z['g16'][0]:.2f} & {z['d16'][0]:.2f} & {R['R80_'+a][0]:.0f} & {r80txt(z['r80g'][0],0,0)} & {r80txt(z['r80d'][0],0,0)} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_dab.tex','w').write('\n'.join(L))
# appendix summary table with ranges, reverse, coverage at 64/256, full
L=[r'\begin{tabular}{@{}lcccccccccc@{}}',r'\toprule',r' & \multicolumn{5}{c}{Gradient basis} & \multicolumn{5}{c}{Difference basis} \\',r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}',r'Condition & Cov$_{16}$ [min, max] & Rev. & Cov$_{64}$ & Cov$_{256}$ & Full & Cov$_{16}$ [min, max] & Rev. & Cov$_{64}$ & Cov$_{256}$ & Full \\',r'\midrule']
for a in ARMS:
    z=Z[a]; L.append(f"{AN[a]} & {z['g16'][0]:.2f} [{z['g16'][1]:.2f}, {z['g16'][2]:.2f}] & {z['g16r']:.2f} & {z['g64']:.2f} & {z['g256']:.2f} & {z['gfull']:.2f} & {z['d16'][0]:.2f} [{z['d16'][1]:.2f}, {z['d16'][2]:.2f}] & {z['d16r']:.2f} & {z['d64']:.2f} & {z['d256']:.2f} & {z['dfull']:.2f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_dab_full.tex','w').write('\n'.join(L))
# geometry table
L=[r'\begin{tabular}{@{}lcccccc@{}}',r'\toprule',r'Condition & Axis PR [min, max] & $r_{90}$ & Pairwise & PR of all readout gradients & PR of differences & Training rows \\',r'\midrule']
for a in ARMS:
    z=Z[a]; L.append(f"{AN[a]} & {z['pr'][0]:.1f} [{z['pr'][1]:.1f}, {z['pr'][2]:.1f}] & {z['r90']:.0f} & {z['msc']:.3f} & {z['prr']:.1f} & {z['prd']:.1f} & {z['ntrain']:.0f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_axisgeo.tex','w').write('\n'.join(L))
# independent pools
L=[r'\begin{tabular}{@{}lcccccc@{}}',r'\toprule',r' & \multicolumn{2}{c}{Pool of 20} & \multicolumn{2}{c}{Pool of 200} & \multicolumn{2}{c}{$R_{80}$, replicate} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',r'Model & Original & Replicate & Original & Replicate & Pool of 20 & Pool of 200 \\',r'\midrule']
def r80p(c):
    prev=None
    for r in [1,2,4,8,16,32,64,128,256,512]:
        v=cov(c,f'pca_rank{r}')
        if np.isnan(v): break
        if v>=.8:
            if prev is None: return float(r)
            r0,v0=prev; return float(np.exp(np.log(r0)+(np.log(r)-np.log(r0))*(.8-v0)/(v-v0)))
        prev=(r,v)
    return np.nan
ib={}
for m in MODELS:
    row=[np.mean([cov(g8(a,m,p),'pca_rank16') for p in PERTS]) for a in ('pool20','pool20b','pool200','pool200b')]+[np.median([r80p(g8(a,m,p)) for p in PERTS]) for a in ('pool20b','pool200b')]
    L.append(f"{MS[m]} & "+' & '.join(f'{x:.2f}' for x in row[:4])+f" & {row[4]:.0f} & {row[5]:.0f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_poolb.tex','w').write('\n'.join(L))
ib['r80']=(float(np.median([r80p(g8('pool20b',m,p)) for m,p in U])),float(np.nanmedian([r80p(g8('pool200b',m,p)) for m,p in U])))
ib['ov']={a:sorted(set(round(g8(a,m,'gptq')['stats']['overlap_with_original_pool'],3) for m in MODELS)) for a in ('pool20b','pool200b')}
# run-to-run
rows=[]
for c in C8:
    if c['exp']=='POOLB': continue
    o=fast.get(E(c['arm']),c['arm'],c['model'],c['pert']); a=set(c['flips'].tolist()); b=set(o['flips'].tolist())
    rows.append((c['pert'],len(a&b)/max(1,len(a|b)),abs(float(cov(c,'pca_rank16'))-float(fast.cov(o))),abs(len(a)-len(b))/len(b)))
d=pd.DataFrame(rows,columns=['pert','j','dc','df'])
L=[r'\begin{tabular}{@{}lccccc@{}}',r'\toprule',r'Perturbation & Cells & Jaccard, mean & Jaccard, min & $|\Delta$\cov{}$|$, mean & $|\Delta$\cov{}$|$, max \\',r'\midrule']
for p in PERTS:
    s=d[d.pert==p]; L.append(f"{PN[p] if p!='noise' else 'Gaussian noise'} & {len(s)} & {s.j.mean():.3f} & {s.j.min():.3f} & {s.dc.mean():.3f} & {s.dc.max():.3f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_rerun.tex','w').write('\n'.join(L))
ib['rerun']={p:(float(d[d.pert==p].j.mean()),float(d[d.pert==p].j.min()),float(d[d.pert==p].dc.mean()),float(d[d.pert==p].dc.max())) for p in PERTS}
ib['h12']=(float((d.dc<=0.03).mean()),float((d[d.pert!='noise'].dc<=0.03).mean()))
# per-cell longtable
def ci(c,meth):
    n=len(c['flips']); rng=np.random.default_rng(2000+c['cell']); W=rng.multinomial(n,np.ones(n)/n,size=2000).astype(float); return np.nanpercentile(cov(c,meth,W=W),[2.5,97.5])
hd=r'Model & Pert. & Condition & Flips & PCA & Gradient [95\% CI] & Difference [95\% CI] & $R_{80}^{G}$ & $R_{80}^{D}$ & Axis PR & Grad. \\'
L=[r'\begingroup\footnotesize\setlength{\tabcolsep}{3.2pt}',r'\begin{longtable}{@{}lllrrrrrrrl@{}}',r'\caption{\textbf{Decision-aware bases, all cells.} Flips is the number of changed decisions. PCA, Gradient and Difference are \cov{} for the three shared bases, each relative to the PCA endpoint rate, with 95\% bootstrap intervals for the two decision-aware bases. $R_{80}^{G}$ and $R_{80}^{D}$ are the numbers of directions at which the gradient and difference bases reach 80\% of the PCA endpoint rate, with $>$256 where that is not reached on the grid. Axis PR is the participation ratio of decision axes. Grad.\ gives the source of the gradients used for the perturbed model, own or full precision (FP).}\label{tab:dabcells}\\',r'\toprule',hd,r'\midrule',r'\endfirsthead',r'\toprule',hd,r'\midrule',r'\endhead',r'\bottomrule',r'\endlastfoot']
prev=None; tot=0
for c in sorted([c for c in C8 if c['exp']!='POOLB'],key=lambda c:(MODELS.index(c['model']),PERTS.index(c['pert']),ARMS.index(c['arm']))):
    if prev is not None and (c['model'],c['pert'])!=prev: L.append(r'\addlinespace[2pt]')
    prev=(c['model'],c['pert']); g=ci(c,'g_r16'); dd=ci(c,'d_r16'); tot+=len(c['flips'])
    f=lambda x: f'{x:.0f}' if x<512 else r'$>$256'
    L.append(f"{MS[c['model']]} & {PN[c['pert']]} & {AN[c['arm']]} & {len(c['flips']):,} & {cov(c,'pca_rank16'):.2f} & {cov(c,'g_r16'):.2f} [{g[0]:.2f}, {g[1]:.2f}] & {cov(c,'d_r16'):.2f} [{dd[0]:.2f}, {dd[1]:.2f}] & {f(r80(c,'g'))} & {f(r80(c,'d'))} & {c['geometry']['fp_axes_all']['participation_ratio']:.1f} & {'own' if c['grad']['q']['source']=='own_model' else 'FP'} \\\\")
L+=[r'\end{longtable}',r'\endgroup']; open(OUT+'tab_dabcells.tex','w').write('\n'.join(L))
ib['flips_da']=tot; ib['flips_all']=int(sum(len(c['flips']) for c in C8)); ib['cells']=len(C8)
# figure: PR vs R80 (single column) + curves
fig,ax=plt.subplots(1,2,figsize=(3.35,1.7),gridspec_kw={'wspace':0.5})
a=ax[0]
for arm in ['letters','sharedwords','pool5','pool20','pool80','pool200','openvocab']:
    cs=[g8(arm,m,p) for m,p in U]; cu=[np.nanmean([cov(c,f'g_r{r}') for c in cs]) for r in FR]
    a.plot(FR,cu,color=CC[arm],lw=1.0,ls='--' if arm=='openvocab' else '-')
a.axvline(16,color='#999999',lw=0.6,ls=':'); a.set_xscale('log',base=2); a.set_xticks([2,16,256]); a.set_xticklabels(['2','16','256']); a.set_ylim(0,1.1); a.set_xlabel('Leading directions'); a.set_ylabel('Transfer / PCA endpoint'); a.set_title('(a) Gradient basis'); minor(a,x=False)
a=ax[1]
for arm in ARMS:
    xs=[];yp=[];yg=[]
    for m,p in U:
        c=g8(arm,m,p)
        if c is None: continue
        xs.append(c['geometry']['fp_axes_all']['participation_ratio']); yp.append(fast.rneed(fast.get(E(arm),arm,m,p),.8))
    a.scatter(xs,yp,s=4,color=CC[arm],alpha=0.7,lw=0)
a.plot([1.5,1500],[1.5,1500],color='#999999',lw=0.6,ls=':'); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(1.3,400); a.set_ylim(1,2500)
a.set_xlabel('Axis participation ratio'); a.set_ylabel(r'$R_{80}$, PCA basis'); a.set_title('(b) 172 cells')
fig.savefig(FD+'fig_dab.pdf'); plt.close(fig)
# appendix figure: curves for both bases all conditions
fig,ax=plt.subplots(1,2,figsize=(5.4,1.95),sharey=True,gridspec_kw={'wspace':0.08}); LB={'letters':'Letters','sharedwords':'Shared','pool5':'Pool-5','pool20':'Pool-20','pool80':'Pool-80','pool200':'Pool-200','openvocab':'Open','digit':'Digit','nondigit':'Non-digit'}
for a,(b,t) in zip(ax,(('g','(a) Gradient basis'),('d','(b) Difference basis'))):
    for arm in ARMS:
        cs=[g8(arm,m,p) for m,p in U if g8(arm,m,p) is not None]; cu=np.array([np.mean([cov(c,f'{b}_r{r}') for c in cs]) if all(not np.isnan(cov(c,f'{b}_r{r}')) for c in cs) else np.nan for r in FR])
        a.plot(np.array(FR)[~np.isnan(cu)],cu[~np.isnan(cu)],color=CC[arm],lw=1.0,ls='--' if arm in('openvocab','nondigit') else '-',label=LB[arm])
    a.axvline(16,color='#999999',lw=0.6,ls=':'); a.set_xscale('log',base=2); a.set_xticks(FR); a.set_xticklabels([str(r) for r in FR]); a.set_ylim(0,1.1); a.set_xlabel('Number of leading directions'); a.set_title(t); minor(a,x=False)
ax[0].set_ylabel('Transfer relative to PCA endpoint'); ax[1].legend(loc='center left',bbox_to_anchor=(1.02,0.5),fontsize=6.3,handlelength=1.4)
fig.savefig(FD+'fig_dab_curves.pdf'); plt.close(fig)
json.dump(ib,open(data.STAT+'IB.json','w'),indent=1); print(json.dumps(ib))
