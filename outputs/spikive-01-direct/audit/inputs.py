"""Read-only CPU audit of direct 32D training inputs and their physical-row teacher.
No historical parameter/address packs, models, propagation traces or judge inputs are opened.
Run: python -B inputs.py; python -B grid.py
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import csv,hashlib,json,os,sys,zipfile
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent
O=A.parents[1]
D=Path((_sp_data))
E=D/'spikive-0'
P=O/'spikive-0'
M=O/'spikive-v33m/labels'
L=D/'spikive-v33m/labels'
TEACHER='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'

def guard(ev,args):
 if ev!='open' or not isinstance(args[0],str):return
 p=Path(args[0]).absolute()
 if p.name in {'W.u8','codes.u16','base.json','meta.json'} or any(x in p.parts for x in ('judge','evaluation','predictions','learn','models','trace','init','fit_wb','references','held','timejudge')):
  raise PermissionError(p)
 if isinstance(args[2],int) and args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC):
  if p.parent!=A:raise PermissionError(p)
sys.addaudithook(guard)
def read(p):return json.loads(p.read_bytes())
def table(p):
 with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(p,rows):
 with (A/p).open('w',newline='')as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def digest(p):
 with p.open('rb')as f:
  h=hashlib.sha256()
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
  return h.hexdigest()
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def root(s):return D/('gsn-v35/fit'if s.startswith('d_')else 'gsn-v34/full14')
def rays(s):return root(s)/f'eval/rays/{s}.npz'
def scene(s):
 d=E/'training'/s
 t=E/'with-mask'/s
 pm=t/'target.npz';tm=read(t/'target.json')
 ifile=P/f'inputs/{s}.json';cfg=read(ifile);n=cfg['n'];sz={}
 assert n==tm['n']==int(ref[s]['n'])
 for k,typ,width,val in [('f','<f4',32,'web_f'),('xyz','<f4',3,'web_xyz'),('adj','<u4',12,'adj')]:
  p=d/f'{k}.{"u32" if k=="adj" else "f32"}'
  assert p.is_file() and not p.is_symlink() and p.stat().st_size==4*n*width
  arr=np.memmap(p,dtype=typ,mode='r',shape=(n,width))
  assert sha(arr)==ref[s][val]
  if k=='adj':
   assert arr.max()<n and not (arr==np.arange(n)[:,None]).any()
  else:assert np.isfinite(arr).all()
  if k=='f':valid=np.einsum('ij,ij->i',arr,arr)>.5
  files[p]=sz[k]=ref[s][val]
 assert cfg['xyz']==sz['xyz'] and tm['input']==digest(ifile)
 assert digest(rays(s))==tm['rays']==cfg['rays']
 assert tm['weights']==TEACHER and tm['plan']==digest(M/'plan.json')
 assert not pm.is_symlink() and digest(pm)==tm['sha']==tref[s]['sha']
 files[pm]=sz['target']=tm['sha']
 with zipfile.ZipFile(pm)as z:assert sorted(z.namelist())==['den.npy','seeds.npy','yes.npy']
 with np.load(pm,allow_pickle=False)as z:seeds=z['seeds'];yes=z['yes'];den=z['den']
 assert yes.dtype==den.dtype==np.uint8 and yes.shape==den.shape==(32,n)
 assert seeds.dtype==np.dtype('<i4') and seeds.shape==(32,) and seeds.tolist()==cfg['anchors']
 assert len(set(seeds))==32 and seeds.min()>=0 and seeds.max()<n and sha(seeds)==tm['seeds']
 assert (yes<=den).all() and den.max()<=15
 with np.load(rays(s),allow_pickle=False)as z:
  peak=z['peak'];views=z['views'].tolist();xy=z['xy']
 assert len(views)==15 and views==[c['view']for c in plan[s]]==[c['view']for c in cfg['cameras']]
 assert xy.shape==(15,n,2) and peak.shape==(15,n) and np.isfinite(peak).all()
 vis=peak>0;allowed=np.array([c['allow']for c in plan[s]],bool)
 assert not np.any(vis.any(0)!=valid)
 assert np.array_equal(den,vis[allowed][:,seeds].astype('u1').T@vis[allowed].astype('u1'))
 rows=np.arange(len(seeds));calls=int(den[rows,seeds].sum());hits=int(yes[rows,seeds].sum())
 assert calls==tm['calls'] and hits==tm['hits'] and (den[rows,seeds]>0).all()
 assert int(allowed.sum())==tm['frames']
 return dict(scene=s,n=n,valid=int(valid.sum()),teacher_views=int(allowed.sum()),seeds=len(seeds),
             prompts=calls,hits=hits,cells=den.size,known=int((den>0).sum()),
             disagree=int(((yes>0)&(yes<den)).sum()),repeated=int((den>1).sum()),
             rows_never_labeled=int((den.max(0)==0).sum()),rows_zero_feature=int((~valid).sum()),
             unobserved_with_feature=int(((den.max(0)==0)&valid).sum()),anchors_no_hits=int((yes[rows,seeds]==0).sum()),**sz)
plan=read(M/'plan.json')['scenes']
if __name__=='__main__':
 ref={r['scene']:r for r in table(P/'training/audit.csv')}
 tref={r['scene']:r for r in table(P/'training/targets.csv')}
 files={};rows=[]
 for s in sorted(plan):
  r=scene(s);print(s,r['n'],r['valid'],r['known'],flush=True);rows.append(r)
 assert len(files)==112 and len(rows)==28 and sum(r['teacher_views']for r in rows)==402
 save('inputs.csv',rows)
 (A/'inputs.sha256').write_text(''.join(f'{v}  {p}\n'for p,v in sorted(files.items())))
 total={k:sum(r[k]for r in rows)for k,v in rows[0].items()if isinstance(v,int)}
 (A/'inputs.json').write_text(json.dumps(total,indent=2)+'\n')
 print(total)
