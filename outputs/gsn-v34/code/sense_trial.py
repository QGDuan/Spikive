"""Inference-only replacement of token lookup locations. Do not modify the underlying model, raw tokens or graph.
The controlled variant changes coordinates only where the identical training camera sees the parent again.
The fresh variant also observes newly visible cameras. For a wholly hidden family use its registered training signal."""
from predict34 import *
def evaluate(tag,arm):
 s=tag[2:];tables=H/'observed'/arm/tag
 base=N/'current'/tag if arm=='old' else T/'surface'/s
 done=tables/'trial.json'
 if done.exists():return
 z=c.load(tables/'done.json');assert z['sha']==c.digest(tables/'table.npz')
 obsfile=np.load(tables/'table.npz');fresh,valid,strong=[obsfile[k]for k in ('obs','flags','strong')]
 plots=H/'qa/surface/clicks'/tag
 sources=c.load(plots/'done.json')
 rt=session.Runtime()
 f,_=rt.field(tag,'Adaptive')
 raw,o,v,a=f.refs[:4]
 n0=f.n
 assert all(c.digest(r)==h for r,h in zip(raw.reshape(-1,4096,256),z['raw'])) and n0==z['n0']
 orig=[x.copy()for x in [o,v,a]]
 assert np.all(v[f.targets]!=0) and np.all(a[f.targets]>=0)
 history,eligible,orig_strong=orig
 owner=address(tag)[0]
 if arm!='old':owner=owner[np.fromfile(base/'parent.i32','<i4')]
 assert c.digest(owner)==z['parent']
 registered=(history>=0)&(fresh>=0);changed=(fresh!=history)&registered
 patch=history.copy();patch[registered]=fresh[registered]
 top=orig_strong.copy();idx=np.flatnonzero(eligible);jj=orig_strong[idx]//4096
 assert np.array_equal(history[idx,jj],top[idx])
 top[idx]=patch[idx,jj]
 updated=[new.copy()for new in [fresh,valid,strong]]
 for x,y in zip(updated,orig):x[valid==0]=y[valid==0]
 inputs=sources['old' if arm=='old' else 'new']
 seeds=sorted({int(owner[hit])for k in inputs.values() for hit in k['hits'] if hit>=0})
 measures=dict(directions=int(registered.sum()),changed=int(changed.sum()),fallback=int(((valid==0)&(eligible>0)).sum()),
   recovered=int(((eligible==0)&(valid>0)).sum()),strong_changed=int((top!=orig_strong).sum()),graphs=[])
 # Runtime instance is private to this process. Never modify read-only weights or the native token bank.
 for policy,arrays in [('identity',orig),('coordinate',[patch,eligible,top]),('visibility',updated)]:
  for target,src in zip([o,v,a],arrays):
   assert target.flags.owndata or target.flags.writeable
   np.copyto(target,src)
  assert (a[f.targets]>=0).all()and (v[f.targets]!=0).all()
  assert np.all((a>=0)==(v>0)) and np.all((o>=0)==((v[:,None] & (1<<np.arange(15)))!=0))
  cache={};times={}
  for i,ids,t in replay(tag,'Adaptive',seeds,rt):
   bits=np.zeros(n0,np.uint8);bits[ids]=1
   cache[i]=bits;times[i]=t
  cache[-1]=np.zeros(n0,np.uint8);times[-1]=0.
  arrays0={};meta={}
  for k,block in inputs.items():
   for q,hit in enumerate(block['hits']):
    key=f'{k}_Adaptive_{q}';seed=int(owner[hit]) if hit!=-1 else -1
    val=cache[seed][owner];packed=np.packbits(val)
    if arm=='old':
     if tag in c.SCENES:prior=N/'judge/runs/deployed'/k/(tag+'_sam2_Adaptive.npz');field='picked'
     else:prior=N/'judge/dtu/predictions'/(tag+'.npz');field='Adaptive'
     with np.load(prior)as rec:ref=rec[field][q]
    else:
     with np.load(plots/'pred.npz')as rec:ref=rec[key+'_repick']
    if policy=='identity':assert np.array_equal(ref,packed)
    arrays0[key+'_same']=ref;arrays0[key+'_repick']=packed
    mm=sources['clocks'][key]
    meta[key]=dict(mm,hit=hit,seed=seed,ms=times[seed],changed=not np.array_equal(ref,packed),seen=int(val.sum()),forced=False,missing=hit<0)
  measures['graphs'].append(dict(policy=policy,n_seeds=len(seeds),lookup=c.digest(o),valid=c.digest(v),strong=c.digest(a),choices=sum(int(v0['changed'])for v0 in meta.values())))
  if policy=='identity':continue
  name=f'sense_{arm}_{policy}'
  dest=H/'qa'/name/'clicks'/tag;dest.mkdir(exist_ok=True,parents=True)
  stage=T/name/s;stage.parent.mkdir(parents=True,exist_ok=True)
  if not stage.exists():stage.symlink_to(base,target_is_directory=True)
  np.savez_compressed(dest/'pred.npz',**arrays0)
  m=c.load(base/'sam2.json')
  report=dict(scene=tag,n=m['n'],cloud=m['ply_sha'],new=inputs,pred=c.digest(dest/'pred.npz'),clocks=meta,policy=policy)
  (dest/'tmp').write_text(json.dumps(report));(dest/'tmp').replace(dest/'done.json')
 for target,src in zip([o,v,a],orig):np.copyto(target,src)
 rt.close();done.write_text(json.dumps(measures,indent=1))
 print(tag,arm,'coordinate changes',round(changed.sum()/max(1,registered.sum()),3),'pred changes',[z['choices']for z in measures['graphs']],flush=True)
if __name__=='__main__':
 todo=[(s,k)for s in (H/'code/targets.txt').read_text().split()for k in ['old','surface']]
 while todo:
  for s,k in todo.copy():
   tag='d_'+s
   if (H/'observed'/k/tag/'done.json').is_file()and(H/'qa/surface/clicks'/tag/'done.json').is_file():
    evaluate(tag,k);todo.remove((s,k))
  if todo:time.sleep(5)
