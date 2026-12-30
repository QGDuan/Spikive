"""Compare the registered 3D source rays. Stages contain no target views or reference masks."""
from predict34 import *
from pairs import X,names,read,write
def predict(s,arm,rt):
 dest=X/'pred'/arm/s;meta=dest/'lock.json'
 if meta.exists():return
 core=names[s];tag='d_'+s;cloud=N/'current'/tag if arm=='v33' else T/'surface'/s
 dense,w=address(tag)
 if arm!='v33':
  back=np.fromfile(cloud/'parent.i32','<i4');dense,w=dense[back],w[back]
 def cast(folder,label):return json.loads(subprocess.check_output(['node',H/'code/pixel.cjs',X,s,folder,label]))
 old=cast(N/'current'/core,'core');new=cast(cloud,'new')
 qs=read(X/'rays'/(s+'.json'));assert len(old)==len(new)==len(qs)
 assert [r['q']for r in qs]==list(range(len(qs)))
 n0=int(dense.max())+1;n=len(dense)
 dest.mkdir(exist_ok=True,parents=True);results={};events=[]
 for m in ('W14','Adaptive','Context','Reach'):
  owners=w if m=='W14' else dense
  keys=[int(owners[h[0]])if h[0]>=0 else -1 for h in new]
  unique=sorted(set(i for i in keys if i>=0))
  out={};time0={}
  for i,ids,dt in replay(tag,m,unique,rt):
   arr=np.zeros(n0,dtype='u1');arr[ids]=1;out[i]=arr;time0[i]=dt
   assert ids[0]==i and np.count_nonzero(arr)==len(ids)
  for q,i in enumerate(keys):
   mask=out[i][dense] if i>=0 else np.zeros(n,dtype='u1')
   hit=int(new[q][0]);add=bool(i>=0 and mask[hit]==0)
   if i>=0:mask[hit]=1
   results[f'{m}_{q}']=np.packbits(mask)
   events.append(dict(q=q,method=m,hit=hit,seed=i,forced=add,ms=time0.get(i,0.),selected=int(mask.sum()),mass=new[q][1]))
 np.savez_compressed(dest/'masks.npz',**results)
 write(meta,dict(core=core,extension=tag,arm=arm,old=old,new=new,events=events,ref=c.digest(X/'rays'/(s+'.json')),
  geometry=c.digest(cloud/'sam2.ply'),pred=c.digest(dest/'masks.npz'),n=n,n0=n0))
 print(s,arm,'rays',len(qs),'lost',sum(v[0]<0 for v in new),flush=True)
if __name__=='__main__':
 rt=session.Runtime()
 todo=[(s,v)for v in ('v33','v34') for s in names]
 while todo:
  for s,v in todo.copy():
   if v=='v34'and not (T/'surface'/s/'done.json').exists():continue
   predict(s,v,rt);todo.remove((s,v))
  if todo:time.sleep(5)
 rt.close()
