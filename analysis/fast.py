import numpy as np,collections,json
import data
C=data.label_cells(); G=data.gates()
RANKS=[1,2,4,8,16,32,48,64,96,128,256,512,1024,2048]
MS={'qwen25_7b_instruct':'Qwen-7B','qwen25_14b_instruct':'Qwen-14B','llama31_8b_instruct':'Llama-8B','mistral7b_instruct_v03':'Mistral-7B','mistral_nemo_instruct_2407':'Nemo-12B'}
MODELS=list(MS); PERTS=['gptq','awq','rtn','noise']; PN={'gptq':'GPTQ','awq':'AWQ','rtn':'RTN','noise':'Noise'}
LAST={'qwen25_7b_instruct':27,'qwen25_14b_instruct':47,'llama31_8b_instruct':31,'mistral7b_instruct_v03':31,'mistral_nemo_instruct_2407':39}
LAY={'qwen25_7b_instruct':(14,21,27),'qwen25_14b_instruct':(24,36,47),'llama31_8b_instruct':(16,24,31),'mistral7b_instruct_v03':(16,24,31),'mistral_nemo_instruct_2407':(20,30,39)}
NL={'qwen25_7b_instruct':28,'qwen25_14b_instruct':48,'llama31_8b_instruct':32,'mistral7b_instruct_v03':32,'mistral_nemo_instruct_2407':40}
ARMS=[('E2','letters'),('E2','sharedwords'),('E2','pool5'),('E2','pool20'),('E2','pool80'),('E2','pool200'),('O','openvocab'),('E1','digit'),('E1','nondigit')]
AN={'letters':'Letters','sharedwords':'Shared','pool5':'Pool-5','pool20':'Pool-20','pool80':'Pool-80','pool200':'Pool-200','openvocab':'Open','digit':'Digit','nondigit':'Non-digit'}
U=[(m,p) for m in MODELS for p in PERTS]
for c in C:
    t=c['tasks'][c['flips']]; names=np.unique(c['tasks']); c['T']=np.stack([(t==n) for n in names],1).astype(float); c['mi']={m:j for j,m in enumerate(c['methods'])}
def get(exp,arm,model,pert,layer=None):
    layer=LAST[model] if layer is None else layer
    for c in C:
        if c['exp']==exp and c['arm']==arm and c['model']==model and c['pert']==pert and c['layer']==layer: return c
    return None
def _rate(c,j,d,W=None):
    s=(c[d][:,j]&c['elig'][:,j]).astype(float); e=c['elig'][:,j].astype(float); T=c['T']
    if W is None: num=s@T; den=e@T
    else: num=W@(s[:,None]*T); den=W@(e[:,None]*T)
    with np.errstate(invalid='ignore',divide='ignore'): r=num/den
    return np.nanmean(r,axis=-1)
def rate(c,meth,d='fwd',W=None): return _rate(c,c['mi'][meth],d,W)
def cov(c,meth='rank16',d='fwd',W=None):
    return rate(c,meth,d,W)/rate(c,'endpoint',d,W)
def bootW(c,B=2000,seed=0):
    n=len(c['flips']); rng=np.random.default_rng(1000+seed+c['cell']); return rng.multinomial(n,np.ones(n)/n,size=B).astype(float)
def ci(c,fn,B=2000):
    v=fn(bootW(c,B)); return np.nanpercentile(v,[2.5,97.5])
def curve(c,d='fwd'):
    e=rate(c,'endpoint',d); return np.array([rate(c,f'rank{r}',d)/e if c['elig'][:,c['mi'][f'rank{r}']].mean()>0.999 else np.nan for r in RANKS])
def rneed(c,frac,d='fwd'):
    cu=curve(c,d); prev=None
    for r,v in zip(RANKS,cu):
        if np.isnan(v): break
        if v>=frac:
            if prev is None: return float(r)
            r0,v0=prev
            return float(r) if v==v0 else float(np.exp(np.log(r0)+(np.log(r)-np.log(r0))*(frac-v0)/(v-v0)))
        prev=(r,v)
    return float(np.mean(list(c['k95'].values())))
