"""Out-of-family sensitivity diagnostics. No masks or responses from a test panel."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import os,sys,numpy as np,torch as t,time,csv,json,hashlib
from pathlib import Path
from scipy.stats import rankdata
from scipy.special import expit
h=Path(__file__).resolve().parent;m=h.parent
d=Path((_sp_data + '/spikive-v33m'))
def guard(ev,args):
 if ev=='open' and isinstance(args[0],str) and any(w in args[0]for w in ('/judge/','/timejudge/','/references/','/predictions/','/matched/')):raise PermissionError(args[0])
sys.addaudithook(guard)
def read(p):return json.loads(p.read_bytes())
def alias(s):return {'d_dtu_24':'scan24','d_room':'living','room':'living','lounge':'living'}.get(s,s.removeprefix('d_').lower())
def save(p,a):
 with (h/p).open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def auc(y,x):
 u=y.sum();v=len(y)-u
 if min(u,v)<=1.e-8:return np.nan
 return float((y@rankdata(x)-u*(u+1)/2)/(u*v))
def main():
 t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.25);t.backends.cuda.matmul.allow_tf32=False
 scenes=sorted(read(m/'lock.json')['weights'])
 families=sorted(set(map(alias,scenes)));assert len(families)==19
 taps='V43 V33 V23 P64 P128 P256 cos'.split()
 x={k:[] for k in taps}
 ranks=[];folds=[];spans=[];bounds=[];label=[];control=[];z=0;elig=[]
 for s in scenes:
    rec=read(h/f'{s}.json')
    assert rec['code']==hashlib.sha256((h/'extract.py').read_bytes()).hexdigest()
    for a in rec['images']:
        assert a['max_abs']==0
        ranks.append(dict(scene=s,view=a['view'],pr=a['stats'][0],entropy=a['stats'][1],energy95=a['stats'][2],top=a['stats'][3]))
    with np.load(d/f'channels/{s}.npz')as zz:
        k=(zz['count']>0).all(0)
        y=zz['label'][1,k]/zz['count'][1,k]
        for tag in taps:x[tag].append(zz[tag][k])
        row=zz['row'][k]
    assert len(row)==rec['pairs'] and np.all(np.diff(row)>=0)
    with np.load(d/f'prefix/{s}.npz')as r:
        B=np.column_stack((r['x'],r['x']-r['c'],r['z'],r['cross'],r['angles'][:,1],r['surface'].clip(max=0),r['near'],r['launch'],r['debt'],r['delay']))
        control.append(B[k].astype('f4'))
    for j in np.unique(row):
        ix=np.flatnonzero(row==j)
        if 1.e-8<y[ix].sum()<len(ix)-1.e-8:spans.append((s,int(j),slice(z+ix[0],z+ix[-1]+1)))
    bounds.append(slice(z,z+len(y)));z+=len(y)
    label.append(y);folds.extend([families.index(alias(s))%5]*len(y))
    elig.append(dict(scene=s,n=len(y),sources=len(set(row)),nontrivial=len([1 for k0,_,_ in spans if k0==s]),votes=float(y.mean())))
 assert len(ranks)==402
 save('coverage.csv',elig);save('rank.csv',ranks)
 y=np.concatenate(label);fold=np.array(folds);B=np.vstack(control)
 results={};by_scene=[];by_prompt=[]
 def record(name,score,fitted=False):
    assert np.isfinite(score).all()
    aa={s:[]for s in scenes};bb={}
    for s,i,g in spans:
        a=auc(y[g],score[g])
        aa[s].append(a)
        by_prompt.append(dict(name=name,scene=s,i=i,n=len(y[g]),auc=a))
    for s,g in zip(scenes,bounds):
        a=dict(within=float(np.mean(aa[s])),all=auc(y[g],score[g]))
        if fitted:a['mse']=float(np.mean((y[g]-score[g].clip(0,1))**2))
        else:a['mse']=0.
        bb[s]=a;by_scene.append(dict(name=name,fitted=fitted,scene=s,**a))
    results[name]=dict(probe=fitted,**{k:float(np.mean([a[k]for a in bb.values()]))for k in a})
    print(name,round(results[name]['within'],5),round(results[name]['all'],5),flush=True)
 def evaluate(tag,X):
    # Cross products by held group, no feature fitting on held sources. Solve standardized ridge.
    factors=[]
    for i in range(5):
        mask=fold==i;G=0
        for ids in np.array_split(np.flatnonzero(mask),3):
            a=t.as_tensor(np.column_stack((X[ids],y[ids],np.ones(len(ids)))),device='cuda',dtype=t.float64)
            G=G+a.T@a
        factors.append(G.cpu().numpy())
    def probe(cols):
        out=np.zeros_like(y)
        for i in range(5):
            G=sum(a for j,a in enumerate(factors)if i!=j)
            avg=G[:-1,-1]/G[-1,-1];cov=G[:-1,:-1]/G[-1,-1]-np.outer(avg,avg)
            R=cov[np.ix_(cols,cols)].copy();v=cov[cols,-1]
            R.flat[::len(R)+1]+=.01*R.diagonal().clip(min=1.e-14)
            coef=np.linalg.solve(R,v)
            out[fold==i]=X[fold==i][:,cols]@coef+avg[-1]-avg[cols]@coef
        return out
    record('probe_'+tag,probe(np.arange(X.shape[1])),True)
    if tag=='V43':
        for seed in range(3):
            rng=np.random.default_rng(337+seed)
            pos=np.stack([rng.permutation(72)+72*k for k in range(8)]).T.ravel()
            for width in [16,32,64,128,256]:
                record(f'width{width}_{seed}',probe(pos[:width]),True)
 record('current',B[:,0]);record('cos',np.vstack(x.pop('cos')).ravel())
 evaluate('current',B[:,:1]);evaluate('context',B)
 aux=[]
 for tag in taps[:-1]:
    r=np.vstack(x.pop(tag))
    record('distance_'+tag,-r.mean(1))
    evaluate(tag,r)
    if tag=='V43':
        head=r.reshape(-1,8,72).mean(2)
        for j in range(8):record(f'head{j}',-head[:,j])
        evaluate('head8',head)
        evaluate('context8',np.column_stack([B,head]))
        evaluate('context576',np.column_stack([B,r]))
        aux.append(head)
    else:aux.append(r.mean(1,keepdims=True))
 evaluate('allscales',np.column_stack([B,*aux]))
 save('scene.csv',by_scene);save('prompt.csv',by_prompt)
 for v in results.values():
    if not v['probe']:v['mse']=None
 summary=dict(scenes=len(scenes),sources=len(families),n=len(y),prompts=len(spans),images=len(ranks),rank={k:float(np.median([v[k] for v in ranks]))for k in ['pr','entropy','energy95','top']},results=results)
 (h/'summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
if __name__=='__main__':main()
