from fast import *
from scipy.stats import spearmanr
import pandas as pd
import data; OUT=data.TAB; R={}
def f2(x): return '--' if x is None or (isinstance(x,float) and np.isnan(x)) else f'{x:.2f}'
def cv(e,a,m,p,d='fwd',meth='rank16'):
    c=get(e,a,m,p); return float(cov(c,meth,d)) if c is not None else np.nan
# ---------- Table 1: Coverage16 by model and by perturbation
hdr=' & '.join(AN[a] for _,a in ARMS)
L=[r'\begin{tabular}{@{}l'+'c'*9+r'@{}}',r'\toprule',r' & \multicolumn{6}{c}{Fixed-choice questions, label set varied} & Open & \multicolumn{2}{c}{GSM8K positions} \\',r'\cmidrule(lr){2-7}\cmidrule(lr){8-8}\cmidrule(lr){9-10}',' & '+hdr+r' \\',r'\midrule']
for m in MODELS:
    L.append(MS[m]+' & '+' & '.join(f2(np.nanmean([cv(e,a,m,p) for p in PERTS])) for e,a in ARMS)+r' \\')
L.append(r'\midrule')
for p in PERTS:
    L.append(PN[p]+' & '+' & '.join(f2(np.nanmean([cv(e,a,m,p) for m in MODELS])) for e,a in ARMS)+r' \\')
L.append(r'\midrule')
allv={a:[cv(e,a,m,p) for m,p in U] for e,a in ARMS}
L.append('Minimum & '+' & '.join(f2(np.nanmin(allv[a])) for _,a in ARMS)+r' \\')
L.append('Maximum & '+' & '.join(f2(np.nanmax(allv[a])) for _,a in ARMS)+r' \\')
L+= [r'\bottomrule',r'\end{tabular}']
open(OUT+'tab_main.tex','w').write('\n'.join(L))
for _,a in ARMS: R[f'cov_{a}']=(float(np.nanmean(allv[a])),float(np.nanmin(allv[a])),float(np.nanmax(allv[a])))
# rank-needed
for e,a in ARMS:
    cs=[c for c in (get(e,a,m,p) for m,p in U) if c is not None]
    R[f'R50_{a}']=[float(np.median([rneed(c,.5) for c in cs])),float(min(rneed(c,.5) for c in cs)),float(max(rneed(c,.5) for c in cs))]
    R[f'R80_{a}']=[float(np.median([rneed(c,.8) for c in cs])),float(min(rneed(c,.8) for c in cs)),float(max(rneed(c,.8) for c in cs))]
    R[f'abs_{a}']={k:float(np.mean([rate(c,k) for c in cs])) for k in ('endpoint','full_delta','rank16','readout_local','lincorr_bias','lincorr_r16','lincorr_r64','lincorr_r256')}
    R[f'absrange_{a}']={k:(float(min(rate(c,k) for c in cs)),float(max(rate(c,k) for c in cs))) for k in ('endpoint','rank16','readout_local')}
    R[f'dmg_{a}']={k:float(np.mean([c['damage'][k] for c in cs])) for k in ('lincorr_r16','lincorr_r64','lincorr_r256')}
    R[f'rand_{a}']=float(np.mean([np.mean([cov(c,f'rand16_s{s}') for s in (101,211,307)]) for c in cs])); R[f'nm_{a}']=float(np.mean([cov(c,'rank16_nm') for c in cs]))
    R[f'local_{a}']=[float(np.mean([cov(c,'readout_local') for c in cs])),float(min(cov(c,'readout_local') for c in cs))]
    R[f'match_{a}']={'fp_acc':float(np.mean([list(c['acc'].values())[0] for c in cs])),'q_acc':float(np.mean([list(c['acc'].values())[1] for c in cs])),'flip':float(np.mean([len(c['flips'])/c['n'] for c in cs])),'k95':float(np.mean([np.mean(list(c['k95'].values())) for c in cs])),'var16':float(np.mean([np.mean(list(c['var16'].values())) for c in cs])),'n':len(cs),'flips':int(np.mean([len(c['flips']) for c in cs]))}
# ---------- hypotheses
for d in ('fwd','rev'):
    H={}
    diff=[cv('E2','sharedwords',m,p,d)-cv('E2','pool200',m,p,d) for m,p in U]; H['h1']=(sum(x>0 for x in diff),float(np.mean(diff)),float(min(diff)),float(max(diff)))
    Ms=[5,20,80,200]; rh=[spearmanr(Ms,[cv('E2',f'pool{M}',m,p,d) for M in Ms])[0] for m,p in U]; H['h1_rho']=(float(np.mean(rh)),sum(r<0 for r in rh),sum(r<-0.999 for r in rh))
    H['h1_r50']=sum(spearmanr(Ms,[rneed(get('E2',f'pool{M}',m,p),.5,d) for M in Ms])[0]>0 for m,p in U); H['h1_r80']=sum(spearmanr(Ms,[rneed(get('E2',f'pool{M}',m,p),.8,d) for M in Ms])[0]>0 for m,p in U)
    H['h1_sec']=sum(all(cv('E2',a,m,p,d)>=.8 for a in ('letters','sharedwords','pool5')) for m,p in U)
    Lt=[cv('E2','letters',m,p,d) for m,p in U]; O=[cv('O','openvocab',m,p,d) for m,p in U]; H['h2']=(sum(x>=.8 for x in Lt),float(min(Lt)),sum(x<=.3 for x in O),float(max(O)))
    d3=[cv('E1','digit',m,p,d)-cv('E1','nondigit',m,p,d) for m,p in U if get('E1','digit',m,p) is not None]; H['h3']=(sum(x>=.2 for x in d3),len(d3),float(min(d3)),float(np.mean(d3)))
    cl=[c for c in C if c['layer']==LAST[c['model']]]; rl=[float(cov(c,'readout_local',d)) for c in cl]; H['h4']=(sum(x>=.7 for x in rl),len(rl),float(np.median(rl)))
    H['h4b']=sum((cv('E2','sharedwords',m,p,d,'readout_local')-cv('E2','pool200',m,p,d,'readout_local'))<(cv('E2','sharedwords',m,p,d)-cv('E2','pool200',m,p,d)) for m,p in U)
    H['h5']=([float(cv('E2','sharedwords',m,'noise',d)-cv('E2','pool200',m,'noise',d)) for m in MODELS],[float(cv('E2','letters',m,'noise',d)-cv('O','openvocab',m,'noise',d)) for m in MODELS])
    R['H_'+d]=H
net=lambda c:float(rate(c,'lincorr_r64'))-c['damage']['lincorr_r64']
R['h6']=sum(net(get('E2','letters',m,p))>net(get('E2','pool200',m,p)) and net(get('E2','letters',m,p))>net(get('O','openvocab',m,p)) for m,p in U)
R['net']={a:float(np.mean([net(c) for c in (get(e,a,m,p) for m,p in U) if c is not None])) for e,a in ARMS}
# H1 CI bound
lo=[]
for m,p in U:
    a,b=get('E2','sharedwords',m,p),get('E2','pool200',m,p); lo.append(float(ci(a,lambda W:cov(a,W=W))[0]-ci(b,lambda W:cov(b,W=W))[1]))
R['h1_cons_lo']=min(lo)
# ---------- full per-cell table
rows=[]
for c in sorted(C,key=lambda c:(MODELS.index(c['model']),PERTS.index(c['pert']),c['layer']!=LAST[c['model']],c['layer'],[a for _,a in ARMS].index(c['arm']))):
    lo_,hi_=ci(c,lambda W:cov(c,W=W)); acc=list(c['acc'].values())
    rows.append(dict(model=MS[c['model']],pert=PN[c['pert']],layer=c['layer'],arm=AN[c['arm']],n=c['n'],flips=len(c['flips']),fpacc=acc[0],qacc=acc[1],end=float(rate(c,'endpoint')),r16=float(rate(c,'rank16')),cov=float(cov(c)),lo=lo_,hi=hi_,covrev=float(cov(c,d='rev')),local=float(rate(c,'readout_local')),full=float(rate(c,'full_delta')),rand=float(np.mean([cov(c,f'rand16_s{s}') for s in (101,211,307)])),nm=float(cov(c,'rank16_nm')),lc=float(rate(c,'lincorr_r64')),dmg=c['damage']['lincorr_r64'],gq=c['grad']['q']['source'],k95=float(np.mean(list(c['k95'].values())))))
df=pd.DataFrame(rows); df.to_csv(data.STAT+'cells.csv',index=False)
R['ciw']={a:float((df[(df.arm==AN[a])].hi-df[(df.arm==AN[a])].lo).mean()) for _,a in ARMS}
def longtab(sub,fn,cap,label):
    hd=r'Model & Pert. & Condition & Flips & FP & End. & R16 & Cov$_{16}$ [95\% CI] & Rev. & Local & Full & Rand. \\'
    L=[r'\begingroup\footnotesize\setlength{\tabcolsep}{3.2pt}',r'\begin{longtable}{@{}lllrrrrrrrrr@{}}',r'\caption{'+cap+r'}\label{'+label+r'}\\',r'\toprule',hd,r'\midrule',r'\endfirsthead',r'\toprule',hd,r'\midrule',r'\endhead',r'\bottomrule',r'\endlastfoot']
    prev=None
    for r in sub.itertuples():
        if prev is not None and (r.model,r.pert)!=prev: L.append(r'\addlinespace[2pt]')
        prev=(r.model,r.pert)
        L.append(f"{r.model} & {r.pert} & {r.arm}{'' if fn is None else fn(r)} & {r.flips:,} & {r.fpacc:.2f} & {r.end:.2f} & {r.r16:.2f} & {r.cov:.2f} [{r.lo:.2f}, {r.hi:.2f}] & {r.covrev:.2f} & {r.local:.2f} & {r.full:.2f} & {r.rand:.2f} \\\\")
    L+= [r'\end{longtable}',r'\endgroup']; return '\n'.join(L)
last=df[[r.layer==LAST[[k for k,v in MS.items() if v==r.model][0]] for r in df.itertuples()]]
open(OUT+'tab_cells.tex','w').write(longtab(last,None,r'\textbf{All final-site cells.} Flips is the number of changed decisions among 8{,}137 fixed-choice, 9{,}000 Open or 7{,}896 Digit and Non-digit rows. FP is full-precision accuracy (exact next-token accuracy for Open, Digit and Non-digit). End., R16, Local and Full are one-way transfer rates for the complete retained basis, its first 16 directions, the row-local readout directions and the unprojected difference. Cov$_{16}$ is R16 divided by End.\ with a 95\% bootstrap interval over changed decisions. Rev.\ is Cov$_{16}$ in the reverse direction. Rand.\ is Cov$_{16}$ for 16 random directions inside the retained basis, norm-matched and averaged over three seeds.','tab:cells'))
early=df[[r.layer!=LAST[[k for k,v in MS.items() if v==r.model][0]] for r in df.itertuples()]]
open(OUT+'tab_depth.tex','w').write(longtab(early,lambda r:f', b{r.layer}',r'\textbf{Earlier-site cells under GPTQ.} The condition is followed by the index of the patched block. Columns follow Table~\ref{tab:cells}.','tab:depthcells'))
# ---------- gate table
L=[r'\begin{tabular}{@{}llrrrr@{}}',r'\toprule',r'Model & Quantizer & FP mismatch & (\%) & Q mismatch & (\%) \\',r'\midrule']
gm=[]
for g in sorted(G,key=lambda g:(MODELS.index(g['model_tag']),PERTS.index(g['perturbation']))):
    r=g['gates']['letters_reproduction']; gm.append((r['fp']['mismatch_fraction'],r['q']['mismatch_fraction']))
    L.append(f"{MS[g['model_tag']]} & {PN[g['perturbation']]} & {r['fp']['mismatch']} & {100*r['fp']['mismatch_fraction']:.2f} & {r['q']['mismatch']} & {100*r['q']['mismatch_fraction']:.2f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_gate.tex','w').write('\n'.join(L))
R['gate']={'fp_max':max(x[0] for x in gm),'q_max':max(x[1] for x in gm),'q_sorted':sorted(x[1] for x in gm)}
# ---------- raw vs standard prompt encoding
m11=data.broad(); T4=['piqa','arc_challenge','hellaswag','squad2_answerability']
def m11cov(sub):
    r=[]
    for t_,g in sub.groupby('task'):
        f=g[g.flip==1]; r.append((f.fwd_rank16[f.elig_rank16==1].mean(), f.fwd_endpoint[f.elig_endpoint==1].mean()))
    r=np.array(r); return r[:,0].mean()/r[:,1].mean()
L=[r'\begin{tabular}{@{}llcccccc@{}}',r'\toprule',r' & & \multicolumn{2}{c}{Flip rate, letters} & \multicolumn{2}{c}{Cov$_{16}$, letters} & \multicolumn{2}{c}{Cov$_{16}$, open} \\',r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',r'Model & Quantizer & Raw & Standard & Raw & Standard & Raw & Standard \\',r'\midrule']
pc=[]
for m in MODELS:
    for p in ('gptq','awq','rtn'):
        cid={'gptq':f'gptq-w4a16-g128__{m}__calib-c4_v1','awq':f'awq-w4a16-g128__{m}__calib-c4_v1','rtn':f'rtn-w4a16-g128__{m}__calib-na'}[p]
        s=m11[m11.condition==cid]; fc=s[(s.regime=='fixed_choice')&(s.task.isin(T4))]; ov=s[s.regime=='open_vocab']
        g=[x for x in G if x['model_tag']==m and x['perturbation']==p][0]; c=get('E2','letters',m,p)
        row=(g['flips']/8137,len(c['flips'])/c['n'],m11cov(fc),cv('E2','letters',m,p),m11cov(ov),cv('O','openvocab',m,p)); pc.append(row)
        L.append(f"{MS[m]} & {PN[p]} & "+' & '.join(f'{x:.3f}' for x in row)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_protocol.tex','w').write('\n'.join(L)); pc=np.array(pc)
R['protocol']={'raw_fixed':(float(pc[:,2].min()),float(pc[:,2].max())),'std_fixed':(float(pc[:,3].min()),float(pc[:,3].max())),'raw_open':(float(pc[:,4].min()),float(pc[:,4].max())),'std_open':(float(pc[:,5].min()),float(pc[:,5].max()))}
# 25-condition broader evaluation, overall
def macro(sub,col):
    return np.mean([np.mean([ (g[g.flip==1][col][g[g.flip==1][col.replace('fwd','elig')]==1]).mean() for _,g in s.groupby('task')]) for _,s in sub.groupby('condition')])
for reg in ('fixed_choice','open_vocab'):
    s=m11[m11.regime==reg]; R['m11_'+reg]=(float(macro(s,'fwd_rank16')),float(macro(s,'fwd_endpoint')),float(macro(s,'fwd_rank16')/macro(s,'fwd_endpoint')),int(s.condition.nunique()),int(len(s)//s.condition.nunique()))
# ---------- match table
L=[r'\begin{tabular}{@{}lccccccc@{}}',r'\toprule',r'Condition & Cells & Decisions & FP acc. & Q acc. & Flip rate & $k_{95}$ & Top-16 var. \\',r'\midrule']
for e,a in ARMS:
    x=R[f'match_{a}']; cs=[c for c in (get(e,a,m,p) for m,p in U) if c is not None]
    L.append(f"{AN[a]} & {x['n']} & {cs[0]['n']:,} & {x['fp_acc']:.3f} & {x['q_acc']:.3f} & {x['flip']:.3f} & {x['k95']:.0f} & {x['var16']:.3f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_match.tex','w').write('\n'.join(L))
# ---------- controls table
L=[r'\begin{tabular}{@{}lcccccc@{}}',r'\toprule',r'Condition & Cov$_{16}$ & Reverse & Norm-matched & Random 16 & $R_{50}$ & $R_{80}$ \\',r'\midrule']
for e,a in ARMS:
    L.append(f"{AN[a]} & {R[f'cov_{a}'][0]:.2f} & {np.nanmean([cv(e,a,m,p,'rev') for m,p in U]):.2f} & {R[f'nm_{a}']:.2f} & {R[f'rand_{a}']:.2f} & {R[f'R50_{a}'][0]:.0f} & {R[f'R80_{a}'][0]:.0f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_controls.tex','w').write('\n'.join(L))
# ---------- local & correction table (absolute rates)
# Agreement gain of the rank-64 correction, in percentage points of all decisions:
# changed decisions restored minus unchanged decisions broken, per cell, averaged over units.
def gain(c,meth='lincorr_r64'):
    j=c['mi'][meth]; f=len(c['flips'])/c['n']
    return 100*(f*(c['fwd'][:,j]&c['elig'][:,j]).mean()-(1-f)*c['damage'][meth])
R['gain']={}
for e,a in ARMS:
    cs=[c for c in (get(e,a,m,p) for m,p in U) if c is not None]; g=[gain(c) for c in cs]
    R['gain'][a]=dict(mean=float(np.mean(g)),positive=int(sum(x>0 for x in g)),n=len(g),base=float(100*np.mean([1-len(c['flips'])/c['n'] for c in cs])))
L=[r'\begin{tabular}{@{}lccccccc@{}}',r'\toprule',r' & \multicolumn{4}{c}{Uses the paired difference} & \multicolumn{3}{c}{Predicted from the perturbed state} \\',r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}',r'Condition & Global 16 & Local & Endpoint & Full & Transfer & Damage & Agreement gain \\',r'\midrule']
for e,a in ARMS:
    x=R[f'abs_{a}']; L.append(f"{AN[a]} & {x['rank16']:.2f} & {x['readout_local']:.2f} & {x['endpoint']:.2f} & {x['full_delta']:.2f} & {x['lincorr_r64']:.2f} & {R[f'dmg_{a}']['lincorr_r64']:.3f} & {R['gain'][a]['mean']:+.2f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_local.tex','w').write('\n'.join(L))
# ---------- grad source
by=collections.defaultdict(list)
for c in C:
    if c['layer']==LAST[c['model']]: by[(c['pert'],c['grad']['q']['source'])].append(float(cov(c,'readout_local')))
R['gradsrc']={f'{k[0]}|{k[1]}':(len(v),float(np.mean(v)),float(min(v))) for k,v in by.items()}
# ---------- depth summary
dp={}
for m in MODELS:
    for i,Ly in enumerate(LAY[m]):
        dp[f'{MS[m]}|{i}']={a:(float(cov(get('E2',a,m,'gptq',Ly))),float(rate(get('E2',a,m,'gptq',Ly),'endpoint'))) for a in ('letters','sharedwords','pool200')}
R['depth']=dp
R['depth_gap']=[[dp[f'{MS[m]}|{i}']['sharedwords'][0]-dp[f'{MS[m]}|{i}']['pool200'][0] for i in range(3)] for m in MODELS]
# ---------- margins
def q1share(c):
    fl=np.zeros(c['n'],bool); fl[c['flips']]=True; num=den=0
    for t_ in np.unique(c['tasks']):
        mk=c['tasks']==t_; cut=np.quantile(c['fp_margin'][mk],.25); num+=(fl[mk]&(c['fp_margin'][mk]<=cut)).sum(); den+=fl[mk].sum()
    return num/den
R['q1share']={a:{p:(float(np.mean([q1share(get(e,a,m,p)) for m in MODELS])),float(min(q1share(get(e,a,m,p)) for m in MODELS)),float(max(q1share(get(e,a,m,p)) for m in MODELS))) for p in PERTS} for e,a in [('E2','letters'),('E2','sharedwords'),('E2','pool200'),('O','openvocab')]}
import itertools
ovl={}
for a,b in itertools.combinations(PERTS,2):
    v=[];ch=[]
    for m in MODELS:
        A=set(get('E2','letters',m,a)['flips'].tolist()); B=set(get('E2','letters',m,b)['flips'].tolist()); v.append(len(A&B)/min(len(A),len(B))); ch.append(max(len(A),len(B))/8137)
    ovl[f'{a}-{b}']=(float(np.mean(v)),float(np.mean(ch)))
R['overlap']=ovl
def covsplit(c):
    mg=c['fp_margin'][c['flips']]; tt=c['tasks'][c['flips']]; lo=np.zeros(len(mg))
    for t_ in np.unique(tt):
        mk=tt==t_; lo[mk]=mg[mk]<=np.median(mg[mk])
    return float(cov(c,W=lo[None,:])[0]),float(cov(c,W=(1-lo)[None,:])[0])
R['margin_split']={a:tuple(np.mean([covsplit(get(e,a,m,p)) for m,p in U],0).tolist()) for e,a in ARMS[:7]}
dd=[covsplit(get('E2','sharedwords',m,p))[1]-covsplit(get('E2','pool200',m,p))[1] for m,p in U]; R['margin_h1_high']=(sum(x>0 for x in dd),float(np.mean(dd)))
dl=[covsplit(get('E2','sharedwords',m,p))[0]-covsplit(get('E2','pool200',m,p))[0] for m,p in U]; R['margin_h1_low']=(sum(x>0 for x in dl),float(np.mean(dl)))
R['noise_rel']=sorted(set(round(float(c['T'].shape[0]*0+0),3) for c in C[:1]))
R['total_flips']=int(sum(len(c['flips']) for c in C)); R['total_cells']=len(C); R['last_cells']=int(len(last))
R['flip_v1v2']={MS[m]:{p:(float([x for x in G if x['model_tag']==m and x['perturbation']==p][0]['flips']/8137),float(len(get('E2','letters',m,p)['flips'])/8137)) for p in ('gptq','awq','rtn')} for m in MODELS}
json.dump(R,open(data.STAT+'R.json','w'),indent=1,default=float)
print(json.dumps({k:v for k,v in R.items() if not k.startswith(('abs','dmg','match','absrange','depth','flip_v1'))},default=float)[:6000])
