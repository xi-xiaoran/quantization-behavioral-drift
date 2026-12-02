"""Summary statistics and registered tests of the decision-aware-basis study (writes Z.json and H18.json)."""
from core18 import *
import fast, json
from scipy.stats import spearmanr
ARMS=['letters','sharedwords','pool5','pool20','pool80','pool200','openvocab','digit','nondigit']
E=lambda a:{'openvocab':'O','digit':'E1','nondigit':'E1'}.get(a,'E2')
def cells(a): return [c for c in (g8(a,m,p) for m,p in U) if c is not None]
def geo(c,k,f): return c['geometry'][k][f]
def spec(c,f): return np.mean([v[f] for v in c['spectra'].values() if v is not None])
Z={}
for a in ARMS:
    cs=cells(a); pr=[geo(c,'fp_axes_all','participation_ratio') for c in cs]
    g16=[float(cov(c,'g_r16')) for c in cs]; d16=[float(cov(c,'d_r16')) for c in cs]
    rg=[r80(c,'g') for c in cs]; rd=[r80(c,'d') for c in cs]
    mean=lambda meth,d='fwd': float(np.nanmean([cov(c,meth,d) for c in cs]))
    Z[a]=dict(pr=[float(np.median(pr)),float(np.min(pr)),float(np.max(pr))],
              msc=float(np.mean([geo(c,'fp_axes_all','mean_pairwise_sq_cos') for c in cs])),
              r90=float(np.median([geo(c,'fp_axes_all','r90') for c in cs])),
              prd=float(np.median([geo(c,'delta_all','participation_ratio') for c in cs])),
              prr=float(np.median([geo(c,'fp_readout_rows_all','participation_ratio') for c in cs])),
              g16=[float(np.mean(g16)),float(np.min(g16)),float(np.max(g16))],
              d16=[float(np.mean(d16)),float(np.min(d16)),float(np.max(d16))],
              p16=mean('pca_rank16'),g64=mean('g_r64'),g256=mean('g_r256'),d64=mean('d_r64'),d256=mean('d_r256'),
              gfull=mean('g_full'),dfull=mean('d_full'),
              r80g=[float(np.median(rg)),float(np.min(rg)),float(np.max(rg)),int(sum(x>=512 for x in rg))],
              r80d=[float(np.median(rd)),int(sum(x>=512 for x in rd))],
              g16r=mean('g_r16','rev'),d16r=mean('d_r16','rev'),
              grank=float(np.median([spec(c,'g_rank') for c in cs])),ntrain=float(np.median([spec(c,'n_train_rows') for c in cs])),
              elig256=int(sum(not np.isnan(cov(c,'g_r256')) for c in cs)),n=len(cs))
json.dump(Z,open(data.STAT+'Z.json','w'),indent=1)

# ---- registered tests H7-H12
H={}; POOLS=['pool5','pool20','pool80','pool200']; SZ=[5,20,80,200]
for d in ('fwd','rev'):
    for b in 'gd':
        x=[float(cov(g8('sharedwords',m,p),f'{b}_r16',d)-cov(g8('pool200',m,p),f'{b}_r16',d)) for m,p in U]
        H[f'H7_{b}_{d}']=dict(positive=int(sum(v>0 for v in x)),mean=float(np.mean(x)),min=float(np.min(x)))
        le=[float(cov(g8('letters',m,p),f'{b}_r16',d)) for m,p in U]; op=[float(cov(g8('openvocab',m,p),f'{b}_r16',d)) for m,p in U]
        H[f'H9_{b}_{d}']=dict(letters_ge_080=int(sum(v>=0.80 for v in le)),open_le_050=int(sum(v<=0.50 for v in op)),open_max=float(np.max(op)),open_top3=sorted(op)[-3:])
for b in 'gd':
    rho=[spearmanr(SZ,[r80(g8(a,m,p),b) for a in POOLS])[0] for m,p in U]
    H[f'H8_{b}']=dict(positive=int(sum(r>0 for r in rho)))
rho=[spearmanr(SZ,[geo(g8(a,m,p),'fp_axes_all','participation_ratio') for a in POOLS])[0] for m,p in U]
H['H10']=dict(positive=int(sum(r>0 for r in rho)))
x=[float(cov(g8('pool20b',m,p),'pca_rank16')-cov(g8('pool200b',m,p),'pca_rank16')) for m,p in U]
H['H11']=dict(positive=int(sum(v>0 for v in x)),mean=float(np.mean(x)),
              mad20=float(np.mean([abs(cov(g8('pool20b',m,p),'pca_rank16')-cov(g8('pool20',m,p),'pca_rank16')) for m,p in U])),
              mad200=float(np.mean([abs(cov(g8('pool200b',m,p),'pca_rank16')-cov(g8('pool200',m,p),'pca_rank16')) for m,p in U])),
              rep20=float(np.mean([cov(g8('pool20b',m,p),'pca_rank16') for m,p in U])),rep200=float(np.mean([cov(g8('pool200b',m,p),'pca_rank16') for m,p in U])))
dc=[(c['pert'],abs(float(cov(c,'pca_rank16'))-float(fast.cov(fast.get(E(c['arm']),c['arm'],c['model'],c['pert']))))) for c in C8 if c['exp']!='POOLB']
H['H12']=dict(within=int(sum(v<=0.03 for _,v in dc)),cells=len(dc),max_quantizer=float(max(v for p,v in dc if p!='noise')),misses_noise=int(sum(v>0.03 for p,v in dc if p=='noise')))
H['min_flips']=int(min(len(c['flips']) for c in C8))
# relation between axis participation ratio and required PCA directions
xs=[];ys=[];ratio=[]
for a in ARMS:
    for c in cells(a):
        r=fast.rneed(fast.get(E(a),a,c['model'],c['pert']),.8); pr=geo(c,'fp_axes_all','participation_ratio'); xs.append(pr); ys.append(r)
        if E(a)=='E2': ratio.append(r/pr)
H['pr_vs_r80']=dict(spearman=float(spearmanr(xs,ys,nan_policy='omit')[0]),label_ratio_median=float(np.nanmedian(ratio)))
json.dump(H,open(data.STAT+'H18.json','w'),indent=1); print(json.dumps(H,indent=1))
