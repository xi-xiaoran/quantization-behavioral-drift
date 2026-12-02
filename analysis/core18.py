import numpy as np,collections
import data
C8=data.dab_cells()
MS={'qwen25_7b_instruct':'Qwen-7B','qwen25_14b_instruct':'Qwen-14B','llama31_8b_instruct':'Llama-8B','mistral7b_instruct_v03':'Mistral-7B','mistral_nemo_instruct_2407':'Nemo-12B'}
MODELS=list(MS); PERTS=['gptq','awq','rtn','noise']; U=[(m,p) for m in MODELS for p in PERTS]
for c in C8:
    t=c['tasks'][c['flips']]; names=np.unique(c['tasks']); c['T']=np.stack([(t==n) for n in names],1).astype(float); c['mi']={m:j for j,m in enumerate(c['methods'])}
def g8(arm,m,p):
    for c in C8:
        if c['arm']==arm and c['model']==m and c['pert']==p: return c
def rate(c,meth,d='fwd',W=None):
    j=c['mi'][meth]; el=c['elig'] if d=='fwd' else c['elig_r']
    s=(c[d][:,j]&el[:,j]).astype(float); e=el[:,j].astype(float); T=c['T']
    if e.mean()<0.999: return np.nan if W is None else np.full(len(W),np.nan)
    if W is None: num=s@T; den=e@T
    else: num=W@(s[:,None]*T); den=W@(e[:,None]*T)
    with np.errstate(invalid='ignore',divide='ignore'): r=num/den
    return np.nanmean(r,axis=-1)
def cov(c,meth,d='fwd',W=None): return rate(c,meth,d,W)/rate(c,'pca_endpoint',d,W)
FR=[2,4,8,16,32,64,128,256]
def r80(c,b,frac=0.8):
    prev=None
    for r in FR:
        v=cov(c,f'{b}_r{r}')
        if np.isnan(v): break
        if v>=frac:
            if prev is None: return float(r)
            r0,v0=prev; return float(r) if v==v0 else float(np.exp(np.log(r0)+(np.log(r)-np.log(r0))*(frac-v0)/(v-v0)))
        prev=(r,v)
    return 512.0
