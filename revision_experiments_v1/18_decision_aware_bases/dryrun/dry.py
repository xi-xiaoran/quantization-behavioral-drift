import sys,types,copy,tempfile,json
from pathlib import Path
HERE=Path(__file__).resolve().parent; M17=HERE.parents[1]/'17_readout_sharing_grid'/'src'
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(M17))
import torch,numpy as np
torch.manual_seed(0); np.random.seed(0)
# make rs18 import the local rs17 worker and run on CPU
src=open(HERE.parent/'src'/'rs18_worker.py').read().replace('torch.device("cuda:0")','torch.device("cpu")')
mod=types.ModuleType('rs18'); exec(compile(src,'rs18_worker.py','exec'),mod.__dict__); w=mod.w
V,D,L=300,48,3
class Block(torch.nn.Module):
    def __init__(s): super().__init__(); s.a=torch.nn.Linear(D,D); s.b=torch.nn.Linear(D,D)
    def forward(s,x,mask=None):
        ctx=(x*mask[...,None]).cumsum(1)/mask.cumsum(1).clamp_min(1)[...,None]
        return x+0.5*torch.tanh(s.a(x))+0.5*torch.tanh(s.b(ctx))
class Toy(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.emb=torch.nn.Embedding(V,D); s.layers=torch.nn.ModuleList([Block() for _ in range(L)]); s.head=torch.nn.Linear(D,V,bias=False); s.config=types.SimpleNamespace(use_cache=False,hidden_size=D)
    def forward(s,input_ids=None,attention_mask=None,use_cache=False,return_dict=True):
        x=s.emb(input_ids); m=attention_mask.float()
        for b in s.layers: x=b(x,mask=m)
        return types.SimpleNamespace(logits=s.head(x)*3.0)
fp=Toy().eval(); q=copy.deepcopy(fp)
with torch.no_grad():
    for p in q.parameters(): p.add_(0.12*p.std()*torch.randn_like(p))
for m_ in (fp,q):
    for p in m_.parameters(): p.requires_grad_(False)
pipe=types.SimpleNamespace(get_transformer_layers=lambda m:m.layers)
tok=types.SimpleNamespace(pad_token_id=0,eos_token_id=0)
def rows_cand(n,pool):
    rs=[];rng=np.random.default_rng(1)
    for i in range(n):
        k=int(rng.integers(2,5)); c=rng.choice(pool,size=k,replace=False).tolist()
        rs.append({"row_id":f"r{i}","task":"t0" if i<n//2 else "t1","fold":i%5,"tokens":rng.integers(1,V,size=int(rng.integers(5,14))).tolist()+c,"cand_ids":c,"gold":0})
    return {"rows":rs,"segments":[("t0",0,n//2),("t1",n//2,n)],"decision":"candidates","stats":{}}
def rows_full(n):
    rng=np.random.default_rng(2); rs=[{"row_id":f"o{i}","task":"g","fold":i%5,"tokens":rng.integers(1,V,size=int(rng.integers(5,14))).tolist(),"target":1} for i in range(n)]
    return {"rows":rs,"segments":[("g",0,n)],"decision":"full_vocab","stats":{}}
tmp=Path(tempfile.mkdtemp())
def run(name,exp,rs,stage='full'):
    cell={"cell":0,"job":0,"experiment":exp,"arm":name,"model_tag":"toy","perturbation":"noise","condition_id":"x","layer":L-1}
    mod.run_cell(cell,rs,stage,fp,q,pipe,tok,{}, {}, tmp/name)
    s=json.load(open(tmp/name/'summary.json')); c=torch.load(tmp/name/'causal.pt',weights_only=False)
    print(f"\n== {name}: rows {s['rows']} flips {s['flips']} status {s['status']} grad {s['readout_grad']}")
    print({k:round(v,3) for k,v in s['per_method_forward'].items()})
    print('eligible',s['per_method_eligible'])
    if s['geometry']: print({k:(round(v['participation_ratio'],1),v['r90'],round(v['mean_pairwise_sq_cos'],3)) for k,v in s['geometry'].items()})
    fl=c['flip_row_indices']; rm=c['reverse_methods']; mn=c['method_names']
    print('reverse',{m:round(float(((c['fp_patched_pred'][:,mn.index(m)]==c['q_pred'][fl])&c['method_eligible_reverse'][:,mn.index(m)]).float().sum()/max(1,int(c['method_eligible_reverse'][:,mn.index(m)].sum()))),3) for m in rm})
    assert all((c['fp_patched_pred'][:,j]==-1).all() for j,m in enumerate(mn) if m not in rm)
    if c['basis_spectra_forward']: print('basis ranks fold0',{k:v for k,v in c['basis_spectra_forward'][0].items() if 'sv' not in k})
run('few_tokens','E2',rows_cand(1200,list(range(10,15))))
run('many_tokens','E2',rows_cand(1200,list(range(10,210))))
run('open','O',rows_full(1200))
run('poolb','POOLB',rows_cand(600,list(range(10,30))))
run('smoke','E2',rows_cand(96,list(range(10,15))),stage='smoke')
print('\nDRYRUN_PASS')
