"""One three-dimensional point per source. No evaluation reference is opened."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import json, sys, os, tempfile, subprocess, hashlib, time, argparse
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parents[1];O=H.parent;N=O/'gsn-v33';V=O/'gsn-v32'
T=Path((_sp_data + '/gsn-v34'))
sys.path[:0]=[str(N/'runtime'),str(V/'judge')]
import common32 as c
import session
modes=c.MODELS
def replay14(s,seeds):
 with tempfile.TemporaryDirectory(dir=H/'work') as tmp:
  dst=Path(tmp);(dst/'seeds.json').write_text(json.dumps(seeds))
  subprocess.run(['node',c.Z/'replay14/judge/d26.cjs',dst,s,c.U/'w14/ray',N/'ray/worker18.js'],check=True)
  timing=c.load(dst/'timing.json');assert timing['scene']==s
  for j,i in enumerate(seeds):
   ids=np.fromfile(dst/f'ids{j}',dtype='<i4')
   assert c.digest(ids)==timing['expected'][j]['ids']
   yield i,ids,float(np.median([v['ms']for v in timing['raw'] if v['round']>=0 and v['q']==j]))
def replay(s,m,seeds,runtime):
 if m=='W14':
  yield from replay14(s,seeds);return
 field,_=runtime.field(s,m)
 for i in seeds:
  ys=[]
  for _ in range(4):
   a=field.multi([(i,1)])
   ys.append(a['ms'])
   if len(ys)==1:ids=a['ids'].copy()
   else:assert np.array_equal(ids,a['ids'])
  yield i,ids,float(np.median(ys[1:]))
def ledger(scene):
 return N/'current'/scene
def take(s,d):
 out={}
 for k in c.PANELS:
  q=c.seed_queries(k,s)
  if not q:continue
  r=c.pick(d,s,k);hit=np.array([a[0] for a in r['result']],dtype='<i4')
  assert len(hit)==len(q) and hit.min()>=-1
  out[k]=dict(points=q,hits=hit.tolist(),times=r['ms'])
 return out
def address(s):
 d=ledger(s);n=c.load(d/'sam2.json')['n']
 def load(f):return np.fromfile(d/f,dtype='<i4') if (d/f).is_file() else np.arange(n,dtype='<i4')
 p,w=load('surface.i32'),load('seed_w14.i32')
 assert len(p)==len(w)==n
 return p,w
def freeze(s,arm,run):
 base=ledger(s);dst=H/'qa'/arm/'clicks'/s
 if (dst/'done.json').is_file():return
 src=T/arm/s[2:]
 info=c.load(src/'done.json');assert c.load(base/'sam2.json')['ply_sha']==info['ref']
 old=c.load(base/'sam2.json')['n'];n=info['n']
 prev=np.fromfile(src/'parent.i32','<i4');assert len(prev)==n and c.digest(prev)==info['field']['parent']
 assert np.array_equal(prev[:old],np.arange(old)) and (prev>=0).all() and prev.max()<old
 p,w=address(s);n0=int(p.max())+1
 assert np.bincount(p,minlength=n0).min()>0 and int(w.max())<n0
 surf=p[prev];seed=w[prev]
 oldq,newq=take(s,base),take(s,src);assert oldq.keys()==newq.keys()
 dst.mkdir(exist_ok=True,parents=True)
 meta={};arrays={};sums=[]
 for m in modes:
  chosen={}
  for k,prior in oldq.items():
   assert prior['points']==newq[k]['points']
   for q,(x,y)in enumerate(zip(prior['hits'],newq[k]['hits'])):
    a=int((w if m=='W14' else p)[x])if x>=0 else -1
    b=int((seed if m=='W14' else surf)[y])if y>=0 else -1
    chosen[k,q]=(a,b)
  ids=sorted(set(i for a in chosen.values() for i in a if i>=0))
  cache={};timings={}
  for i,result,ms in replay(s,m,ids,run):
   assert result[0]==i and 0<=result.min() and result.max()<n0
   row=np.zeros(n0,np.uint8);row[result]=1;assert row.sum()==len(result)
   cache[i]=row;timings[i]=ms
  cache[-1]=np.zeros(n0,np.uint8);timings[-1]=0
  for (k,q),(a,b) in chosen.items():
   x,y=oldq[k]['hits'][q],newq[k]['hits'][q]
   val=cache[b][surf];forced=bool(y>=0 and not val[y])
   # The web client always includes an explicit positive point. Count corrections.
   if y>=0:val[y]=1
   check=cache[a][p]
   if x>=0:check[x]=1
   if s in c.SCENES:
    oldfile=N/'judge/runs/deployed'/k/(s+'_sam2_'+m+'.npz')
    with np.load(oldfile)as z:
     assert np.array_equal(z['picked'][q],np.packbits(check)),(m,s,k,q)
   else:
    with np.load(N/'judge/dtu/predictions'/(s+'.npz')) as z:
     assert np.array_equal(z[m][q],np.packbits(check)),(m,s,k,q)
   tag=f'{k}_{m}_{q}'
   arrays[tag+'_same']=np.packbits(check[prev])
   arrays[tag+'_repick']=np.packbits(val)
   meta[tag]=dict(old=a,seed=b,hit=y,old_hit=x,forced=forced,changed=a!=b,ms=timings[b],seen=int(val.sum()),missing=b<0)
  sums.append((m,sum(a!=b for a,b in chosen.values())))
 np.savez_compressed(dst/'pred.npz',**arrays)
 pack=dict(scene=s,cloud=info['field']['cloud'],surface=c.digest(surf),w14=c.digest(seed),n0=n0,n=n,
    old=oldq,new=newq,pred=c.digest(dst/'pred.npz'),clocks=meta)
 (dst/'done.part').write_text(json.dumps(pack,ensure_ascii=False,indent=1));(dst/'done.part').replace(dst/'done.json')
 print(s,'address changes',sums,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('scenes',nargs='+');a.add_argument('--arm',default='surface');a.add_argument('--follow',action='store_true')
 x=a.parse_args();r=session.Runtime()
 pending=x.scenes.copy()
 while pending:
  for s in pending.copy():
   if (T/x.arm/s/'done.json').is_file():
    freeze('d_'+s,x.arm,r);pending.remove(s)
  if not x.follow:break
  if pending:time.sleep(3)
 r.close()
