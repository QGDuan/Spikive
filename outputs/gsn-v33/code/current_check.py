"""Independent replay of active photons and feature planes after retiring every superseded optical PLY.
Only reads the 28 current SAM2 fields, the original photographs and sealed calibration and assessment records."""
from verify_field import *
def replay(tag,e):
 root=N/'current'/tag;ext=tag.startswith('d_');s=tag[2:] if ext else tag
 sample=read(N/'qa/held'/f'{tag}.json')
 views=[v['view']for v in sample['views']]
 m=op.Scene(root/'sam2.ply')
 col='next' if ext else 'base'
 assert read(root/'sam2.json')['ply_sha']==sample['candidate'if ext else 'source']
 if ext:
  spec=read(root/'input.json');assert set(views)==set(spec['held']) and not set(views)&set(spec['train'])
  basis=np.load(root/'basis.npz');mu=tensor(basis['mu'])
  if s in order:
   _,src=op.prepare(s,False)
   pairs=[op.sensor(s,src[i],1920)for i in views]
  else:
   p,cams=op.read_plan(s);set0=op.calibrated(s,cams,p,views);pairs=[set0[v][1:]for v in views]
 else:
  assert set(views)==set(q[s]['held']) and not set(views)&set(q[s]['train'])
  cams={r['view']:r for r in ca[s]};pairs=[(im0(cams[v]),cams[v])for v in views]
  basis=np.load(O/f'gsn-v9/models/general9/local/{s}_sam2.npz');mu=tensor(basis['mean'])
 W=tensor(basis['W']);dc=W@mu;f=tensor(m.base[:,61:93]);rows=[]
 assert torch.isfinite(f).all() and sha(m.base[:,61:93])==read(root/'sam2.json')['feature_sha']
 with torch.no_grad():
  for (im,c),ref in zip(pairs,sample['views']):
   assert c['view']==ref['view'] and sha(im)==ref['image']
   rgb,alpha=fast(m,op.setting(c,3));val=op.metrics(rgb,op.image(im),alpha)
   _,grids=e.extract(im);w,h=c['size']
   def interp(u,sz):return F.interpolate(u[None],size=sz,mode='bilinear',align_corners=False)[0]
   t,u=[torch.einsum('dc,chw->dhw',p,z)for p,z in zip([W[:,:32],W[:,32:]],grids)]
   truth=F.normalize(interp(t,(h,w))+interp(u,(h,w))-dc[:,None,None],dim=0) if ext else F.normalize(interp(F.normalize(t+interp(u,t.shape[-2:])-dc[:,None,None],dim=0),(h,w)),dim=0)
   dot,mass=score_field(m,c,f,truth)
   val['cos']=float((dot*mass).sum()/mass.sum())
   dif={k:abs(val[k]-ref[col][k]) for k in val}
   assert max(dif.values())<.0001,(tag,c['view'],dif)
   rows.append(dict(view=c['view'],measured=val,delta=dif))
   del truth,dot,mass
 return rows
if __name__=='__main__':
 cv2.setNumThreads(1);net=Frozen();records={}
 for tag in [*ca,*all_d]:
  records[tag]=replay(tag,net);print(tag,len(records[tag]),flush=True);torch.cuda.empty_cache()
 assert sum(len(v)for v in records.values())==123
 write(N/'qa/current_check.json',records)
