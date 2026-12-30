"""Verify the W14 intermediate response banks and each independent address checksum."""
from pathlib import Path
import hashlib,json,numpy as np,os
root=Path(__file__).resolve().parents[1];data=root.parent/'w14';old=root.parents[2]/'gsn-v12/code'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def array(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
rows=[]
for d in sorted((data/'ply').iterdir()):
 if not d.name.startswith('d_'):continue
 sc=d.name;tag=sc+'_sam2';source=load(d/'sam2.json');addr=data/'learn/contrast'/tag;label=load(addr.with_suffix('.json'))
 assert source['scene']==label['scene']==sc and source['teacher']==label['teacher']=='sam2'
 assert source['feature_sha']==label['feature']
 assert label['idx']==sha(addr.with_suffix('.idx'))
 with np.load(data/'eval/rays'/f'{sc}.npz')as z:
  rays=z['views'].tolist();n=z['peak'].shape[1]
 assert n==source['n']
 plan=load(data/'plan.json')[sc]
 assert rays==plan['train']==label['views'] and not set(rays)&set(plan['test'])
 assert len(set(rays))==len(rays)in (11,15)
 a=np.memmap(d/'sam2.ply',dtype='<f4',mode='r',offset=source['header'],shape=(n,110))
 assert array(a[:,61:93])==source['feature_sha'] and array(a[:,:61])==source['geometry_sha']
 pool=root/f'{tag}_A_64.npz'
 with np.load(pool)as z:
  cells=len(z['mass']);assert int(z['N'])==source['n'] and z['code'].shape==(n,)
  assert all(np.isfinite(z[k]).all()for k in z.files)
 row=dict(scene=sc,xyz=array(a[:,:3]),n=n,views=len(rays),pool=cells,feature=source['feature_sha'],idx=label['idx'],banks={})
 for mode in ('link24','hsmall','hmid','hlarge','hwide'):
  base=root/mode/tag
  result=load(base.with_suffix('.json'))
  assert sha(pool)==result['pool']
  assert result['feature']==source['feature_sha'] and result['geometry']==source['geometry_sha']
  assert result['teacher']=='sam2' and result['scene']==sc and result['n']==n
  assert sha(base.with_suffix('.idx'))==result['idx']==label['idx']
  assert sha(base.with_suffix('.aff'))==result['W']
  W=np.fromfile(base.with_suffix('.aff'),'u1').reshape(2048,2048)
  assert not W[0].any() and not W[:,0].any() and (np.diag(W)[1:]==255).all()
  assert float((W>0).mean())==result['density']
  if mode=='link24':assert result['steps']==24 and result['probe']==8
  else:assert result['steps']==[8,32,128,512] and result['profile']==[.5,4,2]
  row['banks'][mode]=dict(sha=result['W'],density=result['density'])
 rows.append(row)
assert len(rows)==20 and len({r['feature']for r in rows})==len({r['idx']for r in rows})==20
common=['self12_tree.cc','self12_diff.py']
for k in common:assert sha(old/k)==sha(root/'code'/k)
results=dict(scenes=len(rows),n=sum(r['n']for r in rows),views=sum(r['views']for r in rows),rows=rows)
(root/'verified.json').write_text(json.dumps(results,indent=1)+'\n')
print(results['scenes'],results['n'],results['views'])
