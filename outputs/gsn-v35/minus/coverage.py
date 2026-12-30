"""Only read released frozen fields and the new surface lift. No prompt or supervision inputs."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import numpy as np,json,hashlib,csv
from pathlib import Path
P=Path(__file__).resolve().parent;O=P.parents[1];D=Path((_sp_data + '/gsn-v35'))
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def F(p):
 j=json.loads((p/'sam2.json').read_bytes())
 f=np.memmap(p/'sam2.ply','<f4','r',offset=j['header'],shape=(j['n'],110))
 v=f[:,61:93].copy();assert j['feature_sha']==sha(v) and np.isfinite(v).all()
 return j,v
rows=[]
for p in sorted((O/'gsn-v34/current').glob('d_*')):
 s=p.name;q=D/'fit/ply'/s;z=O/'gsn-v33/current'/s
 a,u=F(p);b,v=F(q);n=len(u)
 assert a['geometry_sha']==b['geometry_sha']and a['xyz_sha']==b['xyz_sha'] and a['n']==b['n']
 with np.load(p/'basis.npz')as w,np.load(q/'basis.npz')as t,np.load(z/'basis.npz')as W:
  assert np.array_equal(W['W'],w['W']) and np.array_equal(W['mu'],w['mu'])
  basis=sha(w['W']);check=str(w['checkpoint'].item());ind=len(set(w['views'].tolist())-set(json.loads((p/'input.json').read_bytes())['train']))
  assert np.linalg.matrix_rank(w['W'])==32
  x,y=np.linalg.qr(w['W'].T)[0],np.linalg.qr(t['W'].T)[0]
  overlap=float(np.sum((x.T@y)**2)/32);eq=np.array_equal(w['W'],t['W'])and np.array_equal(w['mu'],t['mu'])
 with np.load(z/'observation.npz')as w:observed=w['count']>0
 if not p.samefile(z):
  r,h=F(z);ids=np.fromfile(p/'v33.i32','<i4');assert len(ids)==n and np.array_equal(h[ids],u);observed=observed[ids]
 assert len(observed)==n
 m,k=(u!=0).any(1),(v!=0).any(1);valid=m&k
 def norm(c):return np.linalg.norm(c,axis=1)
 nu,nv=norm(u),norm(v)
 h=np.einsum('ij,ij->i',u,v)[valid]/(nu[valid]*nv[valid])
 row=dict(scene=s,n=n,old_nonzero=int(m.sum()),new_nonzero=int(k.sum()),v34=float(m.mean()),v35=float(k.mean()),old_observed=int(observed.sum()),inherited_nonzero=int((m&~observed).sum()),old_only=int((m&~k).sum()),new_only=int((~m&k).sum()),orth_overlap=overlap,same_basis=eq,cos_raw=float(np.mean(h)),basis_train_missing=ind,old_norm=float(np.median(nu)),basis=basis,checkpoint=check)
 rows.append(row);print(s,'old',round(m.mean()*100,2),'new',round(k.mean()*100,2),'obs',round(observed.mean()*100,2),'overlap',round(overlap,3),'missing',ind,flush=True)
with (P/'coverage.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),len({r['basis']for r in rows}),len({r['checkpoint']for r in rows}),{k:sum(r[k]for r in rows)for k in ('n','old_nonzero','new_nonzero','old_observed','inherited_nonzero','old_only','new_only')})
