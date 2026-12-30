"""Renderer-only diagnostic after decoding; do not refit on the projected references."""
from render import *
from contextlib import ExitStack
modes=['cover','edge','stride'];CC=HERE.parent/'pairedCover';CT=S/'pairedCover'
@torch.inference_mode()
def run_scene(s):
 torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 tab=rows(HERE/f'projection/{s}/seg.csv')
 spec=selected(s);tag=spec['tag'];n=spec['n']
 c=get(s);f=read(HERE/f'edge/{s}.json')
 assert f['n']==n and hd(V/'ray/worker29.js')==f['hash']
 d0=read(CC/f'direct/{s}.json');d1=read(HERE/f'direct/{s}.json')
 assert d0['geometry']==d1['geometry']==spec['geometry']and d0['ply']==d1['ply'] and d0['feature']==d1['feature']
 assert d0['same_as_independent']==d1['same_as_independent']==len(spec['queries'])
 m=prev.op.Scene(K/f'ply/{tag}/sam2.ply');assert m.n==n
 out=[];keys={};pred={};pt=[]
 with ExitStack()as stack:
  ref=stack.enter_context(np.load(J/'references/selected.npz'))
  old=stack.enter_context(np.load(CT/f'projection/{s}/pixel.npz'));new=stack.enter_context(np.load(T/f'projection/{s}/pixel.npz'))
  inp={mode:stack.enter_context(np.load(T/f'intervention/{s}/{mode}.npz'))for mode in modes}
  for ix,r in enumerate(spec['queries']):
   q=r['q'];seed=r['hit'];e={mode:f[mode]['events'][ix]for mode in modes};keys[q]=e
   for a,d in [('cover',d0),('stride',d1)]:
    b=d['events'][ix]
    assert e[a]['q']==b['q']==q and e[a]['order']==b['order']and b['members']==e[a]['member_sha']and b['seed']==seed
   for a in modes:
    ent=e[a]['events']
    pt.append(dict(scene=s,q=q,seed=seed,mode=a,selected=e[a]['selected'],contacts=ent.get('touched',0),senders=e[a]['selected']-ent.get('terminal',0),same=ent.get('same',0),cross=ent.get('cross',0),terminal=ent.get('terminal',0),blocked=ent.get('stop',0),wait=ent.get('wait',0),incoming=ent.get('events',0),rounds=max(0,len(e[a]['waves'])-1-int(ent.get('terminal',0)>0)),seed_threshold=f[a]['stats']['threshold']))
  for v in sorted(set(int(r['view'])for r in tab)):
   d=c[v];w,h=d['old']['size'];keep,warp=prev.grid(d)
   settings=prev.raster.GaussianRasterizer(raster_settings=prev.rs(d['new']))
   for r in [x for x in tab if int(x['view'])==v]:
    q=int(r['q']);t=bit(ref[r['ref_sha']],w,h)&keep
    a=np.empty((n,3),dtype='f4');b=np.empty_like(a)
    for j,mode in enumerate(modes):
     mask=inp[mode][f'W14_{q}'];reached=inp[mode][f'hit_{q}']
     assert sha(mask)==keys[q][mode]['member_sha']and sha(reached)==keys[q][mode]['contact_sha']
     a[:,j]=np.unpackbits(mask,count=n);b[:,j]=np.unpackbits(reached,count=n)
     seed=keys[q][mode]['hit']
     if seed>=0:b[seed,j]=1
     assert (b[:,j]>=a[:,j]).all()
    def project(vectors):
     y,_,extra=settings(means3D=m.xyz,means2D=m.dummy,colors_precomp=prev.tensor(vectors),opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=prev.F.normalize(m.quat,dim=1))
     return prev.from_tensor(warp(y))
    u=project(a);vis=project(b)
    assert np.isfinite(u).all()and np.isfinite(vis).all()
    assert not np.any((u>=.5)&(vis<.5))
    for j,mode in enumerate(modes):
     y=(u[j]>=.5)&keep;reachable=(vis[j]>=.5)&keep
     pred[f'{mode}_{q}_{v}']=np.packbits(y);pred[f'{mode}_touch_{q}_{v}']=np.packbits(reachable)
     if mode!='edge':
      actual=(old if mode=='cover'else new)[f'v35_{q}_{v}']
      assert np.array_equal(np.packbits(y),actual)
     nr=int((t&(vis[j]<=0)).sum());weak=int((t&(vis[j]>0)&(vis[j]<.5)).sum());denied=int((t&reachable&~y).sum());ok=int((t&y).sum())
     nt=int(t.sum());assert nr+weak+denied+ok==nt==int(r['ref_area'])
     out.append(dict(scene=s,name=r['name'],q=q,view=v,size=r['size'],mode=mode,ref=nt,absent=nr,weak=weak,denied=denied,absent_rate=nr/max(nt,1),weak_rate=weak/max(nt,1),denied_rate=denied/max(nt,1),contact_ceiling=(denied+ok)/max(nt,1),**metric(t,y)))
 dest=HERE/'reach'/s;writecsv(dest/'projections.csv',out);writecsv(dest/'points.csv',pt)
 savez(T/f'intervention/{s}/pixel.npz',**pred)
 print('ACCEPT',s,len(tab),torch.cuda.max_memory_reserved()/2**20,flush=True)
 del m
if __name__=='__main__':
 for s in names:
  start=time.time()
  while not (HERE/f'edge/{s}.json').exists():
   if time.time()-start>360:raise RuntimeError('missing edge')
   time.sleep(3)
  run_scene(s)
