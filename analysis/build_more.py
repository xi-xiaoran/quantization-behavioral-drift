from fast import *
import collections,json,pandas as pd
import data; OUT=data.TAB; Y={}
def task_stats(c,task):
    t=c['tasks'][c['flips']]==task; j=c['mi']['rank16']; e=c['mi']['endpoint']
    r=(c['fwd'][:,j]&c['elig'][:,j])[t].sum()/max(1,c['elig'][:,j][t].sum()); en=c['fwd'][:,e][t].mean(); return r/en,int(t.sum())
TN={'piqa':'PIQA','arc_challenge':'ARC-C','hellaswag':'HellaSwag','squad2_answerability':'SQuAD2-Ans.','gsm8k':'GSM8K','lambada':'LAMBADA','triviaqa':'TriviaQA'}
E2=['letters','sharedwords','pool5','pool20','pool80','pool200']
L=[r'\begin{tabular}{@{}lccccccccc@{}}',r'\toprule',r' & & \multicolumn{6}{c}{Mean \cov{} over units} & \multicolumn{2}{c}{Shared minus Pool-200} \\',r'\cmidrule(lr){3-8}\cmidrule(lr){9-10}',r'Task & Changed & Letters & Shared & Pool-5 & Pool-20 & Pool-80 & Pool-200 & Units above 0 & Mean [min] \\',r'\midrule']
for task in ['piqa','arc_challenge','hellaswag','squad2_answerability']:
    v={a:[task_stats(get('E2',a,m,p),task) for m,p in U] for a in E2}
    n=[x[1] for a in E2 for x in v[a]]; d=[v['sharedwords'][i][0]-v['pool200'][i][0] for i in range(20)]
    mono=sum(all(v[f'pool{a}'][i][0]>v[f'pool{b}'][i][0] for a,b in ((5,20),(20,80),(80,200))) for i in range(20))
    L.append(f"{TN[task]} & {min(n)}--{max(n)} & "+' & '.join(f"{np.mean([x[0] for x in v[a]]):.2f}" for a in E2)+f" & {sum(x>0 for x in d)} of 20 & {np.mean(d):.2f} [{min(d):.2f}] \\\\")
    Y[task]=dict(n=(min(n),max(n)),diff=(sum(x>0 for x in d),float(np.mean(d)),float(min(d))),mono=mono,means={a:float(np.mean([x[0] for x in v[a]])) for a in E2})
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_task17.tex','w').write('\n'.join(L))
L=[r'\begin{tabular}{@{}lcccc@{}}',r'\toprule',r'Task & Changed & Mean \cov{} & Minimum & Maximum \\',r'\midrule']
for task in ['gsm8k','lambada','triviaqa']:
    v=[task_stats(get('O','openvocab',m,p),task) for m,p in U]
    L.append(f"{TN[task]} & {min(x[1] for x in v)}--{max(x[1] for x in v)} & {np.mean([x[0] for x in v]):.2f} & {min(x[0] for x in v):.2f} & {max(x[0] for x in v):.2f} \\\\"); Y[task]=(float(np.mean([x[0] for x in v])),float(min(x[0] for x in v)),float(max(x[0] for x in v)))
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_task17_open.tex','w').write('\n'.join(L))
# correction by rank
L=[r'\begin{tabular}{@{}lcccccccc@{}}',r'\toprule',r' & \multicolumn{2}{c}{Mean shift only} & \multicolumn{2}{c}{Rank 16} & \multicolumn{2}{c}{Rank 64} & \multicolumn{2}{c}{Rank 256} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',r'Condition & Transfer & Net & Transfer & Net & Transfer & Net & Transfer & Net \\',r'\midrule']; Y['lc']={}
for e,a in ARMS:
    cs=[c for c in (get(e,a,m,p) for m,p in U) if c is not None]; row=[]
    for k in ('lincorr_bias','lincorr_r16','lincorr_r64','lincorr_r256'):
        tr=np.mean([float(rate(c,k)) for c in cs]); dm=np.mean([c['damage'][k] for c in cs]); row+=[f'{tr:.2f}',f'{tr-dm:.2f}']; Y['lc'][f'{a}|{k}']=(float(tr),float(dm))
    L.append(f"{AN[a]} & "+' & '.join(row)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_lincorr.tex','w').write('\n'.join(L))
h6={k:sum((float(rate(get('E2','letters',m,p),k))-get('E2','letters',m,p)['damage'][k])>max(float(rate(get('E2','pool200',m,p),k))-get('E2','pool200',m,p)['damage'][k],float(rate(get('O','openvocab',m,p),k))-get('O','openvocab',m,p)['damage'][k]) for m,p in U) for k in ('lincorr_r16','lincorr_r64','lincorr_r256')}; Y['h6']=h6
# token frequency strata, label study open cells
def strata(fp_pred_all,flip_idx,covfn):
    cnt=collections.Counter(fp_pred_all.tolist()); f=np.array([cnt[x] for x in fp_pred_all[flip_idx]]); q=np.quantile(f,[1/3,2/3]); g=[f<=q[0],(f>q[0])&(f<=q[1]),f>q[1]]
    return [covfn(x) if x.sum()>=30 else np.nan for x in g],[float(np.median(f[x])) if x.sum() else np.nan for x in g],[int(x.sum()) for x in g]
res=[]
for m,p in U:
    c=get('O','openvocab',m,p); cv,md,n=strata(c['fp_pred'],c['flips'],lambda x:float(cov(c,W=x.astype(float)[None,:])[0])); en,_,_=strata(c['fp_pred'],c['flips'],lambda x:float(rate(c,'endpoint',W=x.astype(float)[None,:])[0])); res.append(cv+md+en+n)
res=np.array(res,float); Y['freq17']=dict(cov=np.nanmean(res[:,:3],0).tolist(),med=np.nanmedian(res[:,3:6],0).tolist(),end=np.nanmean(res[:,6:9],0).tolist(),inc=int(np.sum(res[:,2]>res[:,0])),n=np.nanmean(res[:,9:],0).tolist())
# same in the broader evaluation
m11=data.broad(); m11['flip']=m11.flip.astype(bool); o=m11[m11.regime=='open_vocab']; res=[]
for cid,c in o.groupby('condition'):
    cnt=c.fp_pred.value_counts(); fl=c[c.flip].copy(); fl['f']=fl.fp_pred.map(cnt).values; q=np.quantile(fl.f,[1/3,2/3]); fl['g']=np.where(fl.f<=q[0],0,np.where(fl.f<=q[1],1,2)); row=[];md=[];en=[]
    for g in range(3):
        s=fl[fl.g==g]
        r=np.mean([t.fwd_rank16[t.elig_rank16==1].mean() for _,t in s.groupby('task')]); e=np.mean([t.fwd_endpoint.mean() for _,t in s.groupby('task')]); row.append(r/e); md.append(s.f.median()); en.append(e)
    res.append(row+md+en)
res=np.array(res,float); Y['freq11']=dict(cov=np.nanmean(res[:,:3],0).tolist(),med=np.nanmedian(res[:,3:6],0).tolist(),end=np.nanmean(res[:,6:9],0).tolist(),inc=int(np.sum(res[:,2]>res[:,0])),ncond=len(res))
L=[r'\begin{tabular}{@{}lcccccc@{}}',r'\toprule',r' & \multicolumn{3}{c}{Label study, 20 units} & \multicolumn{3}{c}{Broader evaluation, 25 conditions} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Frequency tercile & Median count & Endpoint & \cov{} & Median count & Endpoint & \cov{} \\',r'\midrule']
for g,lab in enumerate(('Lowest','Middle','Highest')):
    L.append(f"{lab} & {Y['freq17']['med'][g]:.0f} & {Y['freq17']['end'][g]:.2f} & {Y['freq17']['cov'][g]:.2f} & {Y['freq11']['med'][g]:.0f} & {Y['freq11']['end'][g]:.2f} & {Y['freq11']['cov'][g]:.2f} \\\\")
L+=[r'\bottomrule',r'\end{tabular}']; open(OUT+'tab_freq.tex','w').write('\n'.join(L))
json.dump(Y,open(data.STAT+'Y.json','w'),indent=1,default=float); print(json.dumps(Y,default=float))
