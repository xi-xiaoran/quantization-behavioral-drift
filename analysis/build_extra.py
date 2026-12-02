import pandas as pd,numpy as np,json,glob,collections
import data; OUT=data.TAB; X={}
MS={'qwen25_7b_instruct':'Qwen-7B','qwen25_14b_instruct':'Qwen-14B','llama31_8b_instruct':'Llama-8B','mistral7b_instruct_v03':'Mistral-7B','mistral_nemo_instruct_2407':'Nemo-12B'}
MODELS=list(MS); QN={'gptq':'GPTQ','awq':'AWQ','rtn':'RTN'}
TN={'piqa':'PIQA','arc_challenge':'ARC-C','hellaswag':'HellaSwag','squad2_answerability':'SQuAD2-Ans.','truthfulqa_mc':'TruthfulQA','gsm8k':'GSM8K','lambada':'LAMBADA','triviaqa':'TriviaQA'}
m=data.broad(); m['flip']=m.flip.astype(bool)
def blk(g,col):
    f=g[g.flip]; e=f[col.replace('fwd','elig').replace('rev','elig')]==1; return f[col][e].mean()
def macro(sub,col): return np.mean([np.mean([blk(g,col) for _,g in s.groupby('task')]) for _,s in sub.groupby('condition')])
# ---- broad table: model x quantizer
L=[r'\begin{tabular}{@{}llcccccccc@{}}',r'\toprule',r' & & \multicolumn{4}{c}{Lettered fixed choice} & \multicolumn{4}{c}{Open vocabulary} \\',r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}',r'Model & Quantizer & Changed & Endpoint & First 16 & Cov$_{16}$ & Changed & Endpoint & First 16 & Cov$_{16}$ \\',r'\midrule']
allc={'fixed_choice':[],'open_vocab':[]}
for mo in MODELS:
    for q in ('gptq','awq','rtn'):
        row=[]
        for reg in ('fixed_choice','open_vocab'):
            s=m[(m.model==mo)&(m.quantizer==q)&(m.regime==reg)]
            ch=np.mean([np.mean([g.flip.mean() for _,g in c.groupby('task')]) for _,c in s.groupby('condition')])
            e=macro(s,'fwd_endpoint'); r=macro(s,'fwd_rank16'); row+=[ch,e,r,r/e]
            for cid,c in s.groupby('condition'): allc[reg].append(macro(c,'fwd_rank16')/macro(c,'fwd_endpoint'))
        L.append(f"{MS[mo]} & {QN[q]} & "+' & '.join(f'{x:.2f}' for x in row)+r' \\')
    if mo!=MODELS[-1]: L.append(r'\addlinespace[2pt]')
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_broad.tex','w').write('\n'.join(L))
for reg in allc: X['broad_'+reg]=(float(np.mean(allc[reg])),float(min(allc[reg])),float(max(allc[reg])),len(allc[reg]))
for reg in ('fixed_choice','open_vocab'):
    s=m[m.regime==reg]; X['broad_abs_'+reg]=(float(macro(s,'fwd_rank16')),float(macro(s,'fwd_endpoint')),float(macro(s,'rev_rank16')/macro(s,'rev_endpoint')),int(s.flip.sum()),int(len(s)))
# compact main-text version by quantizer
L=[r'\begin{tabular}{@{}lcccc@{}}',r'\toprule',r' & \multicolumn{2}{c}{Lettered fixed choice} & \multicolumn{2}{c}{Open vocabulary} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r'Quantizer & Cov$_{16}$ & Range & Cov$_{16}$ & Range \\',r'\midrule']
for q in ('gptq','awq','rtn'):
    row=[]
    for reg in ('fixed_choice','open_vocab'):
        v=[macro(c,'fwd_rank16')/macro(c,'fwd_endpoint') for _,c in m[(m.quantizer==q)&(m.regime==reg)].groupby('condition')]; row+=[f'{np.mean(v):.2f}',f'{min(v):.2f}--{max(v):.2f}']
    L.append(f"{QN[q]} ({m[m.quantizer==q].condition.nunique()} conditions) & "+' & '.join(row)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_broad_q.tex','w').write('\n'.join(L))
# ---- per-task table
L=[r'\begin{tabular}{@{}llrcccc@{}}',r'\toprule',r'Regime & Task & Rows & Changed & Endpoint & First 16 & Cov$_{16}$ \\',r'\midrule']
for reg,rn in (('fixed_choice','Fixed choice'),('open_vocab','Open vocabulary')):
    for t,g in m[m.regime==reg].groupby('task'):
        ch=np.mean([c.flip.mean() for _,c in g.groupby('condition')]); e=np.mean([blk(c,'fwd_endpoint') for _,c in g.groupby('condition')]); r=np.mean([blk(c,'fwd_rank16') for _,c in g.groupby('condition')])
        L.append(f"{rn} & {TN[t]} & {len(g)//g.condition.nunique():,} & {ch:.3f} & {e:.2f} & {r:.2f} & {r/e:.2f} \\\\"); X['task_'+t]=float(r/e)
    L.append(r'\addlinespace[2pt]')
L=L[:-1]+[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_broad_task.tex','w').write('\n'.join(L))
# ---- TruthfulQA by option count
nopt=json.load(open(data.RES/'broader_evaluation'/'truthfulqa_num_options.json'))
t=m[(m.task=='truthfulqa_mc')].copy(); t['k']=t.row_id.map(nopt); assert t.k.notna().all()
bins=[(2,4,'2--4'),(5,6,'5--6'),(7,8,'7--8'),(9,13,'9--13')]
L=[r'\begin{tabular}{@{}lrrcccc@{}}',r'\toprule',r'Options & Rows & Changed & Endpoint & First 16 & Cov$_{16}$ & Range over quantizers \\',r'\midrule']; X['tqa']=[]
for lo,hi,lab in bins:
    g=t[(t.k>=lo)&(t.k<=hi)]; e=np.mean([blk(c,'fwd_endpoint') for _,c in g.groupby('condition')]); r=np.mean([blk(c,'fwd_rank16') for _,c in g.groupby('condition')])
    qv=[np.mean([blk(c,'fwd_rank16') for _,c in gg.groupby('condition')])/np.mean([blk(c,'fwd_endpoint') for _,c in gg.groupby('condition')]) for _,gg in g.groupby('quantizer')]
    nfl=g.flip.sum()/g.condition.nunique()
    L.append(f"{lab} & {len(g)//g.condition.nunique()} & {nfl:.0f} & {e:.2f} & {r:.2f} & {r/e:.2f} & {min(qv):.2f}--{max(qv):.2f} \\\\"); X['tqa'].append((lab,float(r/e),float(e),float(min(qv)),float(max(qv)),int(len(g)//g.condition.nunique()),float(nfl)))
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_tqa.tex','w').write('\n'.join(L))
# ---- calibration set noise
L=[r'\begin{tabular}{@{}llcccccc@{}}',r'\toprule',r' & & \multicolumn{3}{c}{Lettered fixed choice} & \multicolumn{3}{c}{Open vocabulary} \\',r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',r'Model & Quantizer & vs.\ FP & Between sets & Overlap & vs.\ FP & Between sets & Overlap \\',r'\midrule']; cal={'fixed_choice':[],'open_vocab':[]}
for mo in MODELS:
    for q in ('gptq','awq'):
        row=[]
        for reg in ('fixed_choice','open_vocab'):
            g=m[(m.model==mo)&(m.quantizer==q)&(m.regime==reg)]; a=g[g.calib=='c4'].set_index(['task','row_id']); b=g[g.calib=='wikitext'].set_index(['task','row_id']).loc[a.index]
            dis=(a.q_pred.values!=b.q_pred.values).mean(); fa=a.flip.values; fb=b.flip.values; ov=(fa&fb).sum()/min(fa.sum(),fb.sum()); vs=(fa.mean()+fb.mean())/2
            row+=[f'{100*vs:.1f}\\%',f'{100*dis:.1f}\\%',f'{ov:.2f}']; cal[reg].append((dis/vs,ov,q))
        L.append(f"{MS[mo]} & {QN[q]} & "+' & '.join(row)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_calib.tex','w').write('\n'.join(L))
for reg in cal: X['cal_'+reg]={'ratio':(min(x[0] for x in cal[reg]),max(x[0] for x in cal[reg])),'ov':(min(x[1] for x in cal[reg]),max(x[1] for x in cal[reg])),'gptq_ratio':float(np.mean([x[0] for x in cal[reg] if x[2]=='gptq'])),'awq_ratio':float(np.mean([x[0] for x in cal[reg] if x[2]=='awq']))}
# ---- candidate-restricted
P=str(data.RES/'candidate_restriction')+'/'
o=pd.read_csv(P+'overall_spectrum.csv'); bm=pd.read_csv(P+'by_model_spectrum.csv')
L=[r'\begin{tabular}{@{}lccccccc@{}}',r'\toprule',r'Candidates per row & Endpoint & First 16 & Cov$_{16}$ & Cov$_{16}$ reverse & Cov$_{64}$ & Cov$_{256}$ & Range over models \\',r'\midrule']; X['cand']={}
for K,lab in (('2','2'),('4','4'),('16','16'),('128','128'),('full','Full vocabulary')):
    f=o[(o.K==K)&(o.direction=='forward')].set_index('rank'); r=o[(o.K==K)&(o.direction=='reverse')].set_index('rank'); mm=bm[(bm.K==K)&(bm.direction=='forward')&(bm['rank']==16)].macro_normalized_rate
    L.append(f"{lab} & {f.loc[16,'macro_endpoint_rate']:.2f} & {f.loc[16,'macro_prefix_rate']:.2f} & {f.loc[16,'macro_normalized_rate']:.2f} & {r.loc[16,'macro_normalized_rate']:.2f} & {f.loc[64,'macro_normalized_rate']:.2f} & {f.loc[256,'macro_normalized_rate']:.2f} & {mm.min():.2f}--{mm.max():.2f} \\\\")
    X['cand'][K]=(float(f.loc[16,'macro_normalized_rate']),float(f.loc[16,'macro_endpoint_rate']),float(mm.min()),float(mm.max()))
X['cand_n']=(int(o.natural_flips_total.iloc[0]),int(o.blocks.iloc[0]))
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_cand.tex','w').write('\n'.join(L))
# ---- alignment
S=str(data.RES/'decision_axis_alignment')+'/'
cm=pd.read_csv(S+'candidate_coordinate_mechanism_by_model.csv').set_index('model'); rg=pd.read_csv(S+'regime_gap_by_model.csv').set_index('model'); ct=pd.read_csv(S+'fixed_cross_task_alignment_by_model.csv').set_index('model'); fm=pd.read_csv(S+'fixed_model_metrics.csv'); fm=fm[fm.population=='primary'].set_index('model')
L=[r'\begin{tabular}{@{}lccccccccc@{}}',r'\toprule',r' & \multicolumn{4}{c}{Two-option lettered rows} & \multicolumn{5}{c}{Open-vocabulary rows, two candidates} \\',r'\cmidrule(lr){2-5}\cmidrule(lr){6-10}',r'Model & PR & Top-1 & Pairwise & Cross-task & PR & Top-16 & No shared & One shared & Same pair \\',r'\midrule']; X['align']={}
for mo in MODELS:
    L.append(f"{MS[mo]} & {rg.loc[mo,'primary_fixed_participation_ratio']:.1f} & {fm.loc[mo,'top1_energy']:.2f} & {fm.loc[mo,'mean_pairwise_squared_alignment']:.2f} & {ct.loc[mo,'top1_axis_squared_cosine']:.2f} & {rg.loc[mo,'matched800_stable_p2_participation_ratio']:.0f} & {rg.loc[mo,'matched800_stable_p2_top16_energy']:.2f} & {cm.loc[mo,'stable_A0_equal_task_mean']:.4f} & {cm.loc[mo,'stable_A1_equal_task_mean']:.3f} & {cm.loc[mo,'stable_A2_equal_task_mean']:.2f} \\\\")
    X['align'][MS[mo]]=dict(A0=float(cm.loc[mo,'stable_A0_equal_task_mean']),A1=float(cm.loc[mo,'stable_A1_equal_task_mean']),A2=float(cm.loc[mo,'stable_A2_equal_task_mean']),fix=float(fm.loc[mo,'mean_pairwise_squared_alignment']),prf=float(rg.loc[mo,'primary_fixed_participation_ratio']),prs=float(rg.loc[mo,'matched800_stable_p2_participation_ratio']),prfs=float(rg.loc[mo,'matched800_stable_fixed_participation_ratio']),ct=float(ct.loc[mo,'top1_axis_squared_cosine']),d=int(rg.loc[mo,'hidden_dim']),f10=float(cm.loc[mo,'stable_geo_fold_A1_A0']),f21=float(cm.loc[mo,'stable_geo_fold_A2_A1']),top1=float(fm.loc[mo,'top1_energy']),e16=float(rg.loc[mo,'matched800_stable_p2_top16_energy']),fe16=float(rg.loc[mo,'matched800_stable_fixed_top16_energy']))
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_align.tex','w').write('\n'.join(L))
# ---- rank-32 random
h=pd.read_csv(data.RES/'random_prefix_rank32'/'headline.csv'); X['r32']={f"{r.regime}|{r.direction}":(float(r.ordered_model_balanced),float(r.random_model_balanced_mean)) for r in h.itertuples()}
json.dump(X,open(data.STAT+'X.json','w'),indent=1,default=float); print(json.dumps(X,default=float)[:4500])
