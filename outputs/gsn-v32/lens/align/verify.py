"""Read-only check of census, released Sim(3), projection identity, and training isolation."""
from poses32 import *
def check(s,preview=False):
 root=P/'preview'/s if preview else P/s
 final=json.loads((root/'camera.json').read_text());fitmeta=json.loads((root/'similarity.json').read_text())
 old=json.loads((oldpath/s/'camera.json').read_text()); legacy={**old['cameras'],**other['d_'+s]}
 oldfinal=json.loads((D/('d_'+s)/'camera_final.json').read_text()); previous={**legacy,**oldfinal['cameras']}
 cal=cfg[s];sp=split['d_'+s];train=set(final['fit_train']);guard=set(sp['held']+sp['unused']);cams=final['cameras']
 assert train==set(fitmeta['training_ids'])
 assert guard.isdisjoint(train) and guard.isdisjoint(final['train'])
 assert set(final['train'])|guard==set(map(int,cams))
 assert set(final['train'])==train|set(final['added_train']) and train.isdisjoint(final['added_train'])
 assert set(final['original_train'])==set(sp['train'])
 assert all(cal['train'][str(k)]==cams[str(k)]['name'] for k in train)
 assert set(final['held'])==set(sp['held']) and set(final['unused'])==set(sp['unused'])
 assert all(cams[str(k)]['name']==legacy[str(k)]['name'] for k in guard)
 assert len(set(c['name']for c in cams.values()))==len(cams)
 source=out/s
 if preview:
  index=json.loads((S/'mip_index.json').read_text())
  official,wh,K=read_index(s,source,index,s+'/')
 else:
  official,wh,K=read(source)
 assert set(official)==set(c['name']for c in cams.values())
 listing_error=None
 if (P/(s+'_poses.npy')).is_file():
  index=json.loads((S/'mip_index.json').read_text());alt,h0,k0=read_index(s,source,index,s+'/')
  assert sorted(alt)==sorted(official)
  max_r=max(np.linalg.norm(c['R']-alt[k]['R']) for k,c in official.items());max_c=max(np.linalg.norm(c['C']-alt[k]['C']) for k,c in official.items())
  assert max_r<1e-9 and max_c<1e-9
  listing_error=dict(max_rotation_matrix_norm=float(max_r),max_center_distance=float(max_c))
 m=fitmeta;scale=m['scale'];Q=np.array(m['Q']);b=np.asarray(m['offset'])
 assert scale>0 and abs(np.linalg.det(Q)-1)<1e-10 and np.linalg.norm(Q.T@Q-np.eye(3))<1e-9
 # Explicitly drop every held camera, all non-fit records, and refit independently.
 prior={cal['train'][str(i)]:previous[str(i)] for i in train};ref={n:official[n]for n in prior};t=fit(ref,prior,sorted(prior));assert len(prior)==len(train)
 assert max(abs(t[0]-scale),np.linalg.norm(t[1]-Q),np.linalg.norm(t[2]-b))<1e-10
 rays=np.array([[-.21,.12,1.],[-.14,-.16,.7],[.3,.14,1.7],[0.,0.,2.]])
 maxe=0.;matched=0;centers=[];dirs=[];vid=[]
 for v,c in cams.items():
  assert tuple(c['K'])==K and tuple(c['size'])==wh
  n=c['name'];f=official[n]
  X=rays@f['R']+f['C'];mapped=(scale*X)@Q.T+b
  r=np.reshape(c['R'],(3,3));z=mapped@r.T+np.asarray(c['T'])
  px=z[:,:2]/z[:,2:]*K[:2]+K[2:]
  known=rays[:,:2]/rays[:,2:]*K[:2]+K[2:]
  maxe=max(maxe,float(np.max(np.linalg.norm(px-known,axis=1))))
  assert (z[:,2]>0).all()
  centers.append(-r.T@c['T']);dirs.append(r[2]);vid.append(int(v))
  if Path(c['path']).is_file():matched+=1
 assert maxe<1e-6
 msk=np.array([i in train for i in vid]);aug=np.array([i in final['added_train']for i in vid])
 stats={}
 if aug.any():
  ctr=np.stack(centers);axes=np.stack(dirs)
  d=np.linalg.norm(ctr[aug,None]-ctr[None,msk],axis=-1)/m['radius'];ang=np.rad2deg(np.arccos((axes[aug]@axes[msk].T).clip(-1,1)))
  addedposes=[];pos=np.asarray(vid)
  for i,v in enumerate(pos[aug]):
   k=np.argmin(d[i]**2+np.deg2rad(ang[i])**2)
   addedposes.append(dict(view=int(v),name=cams[str(v)]['name'],nearest_combined=int(pos[msk][k]),center_frac=float(d[i,k]),axis_deg=float(ang[i,k]),nearest_axis_deg=float(ang[i].min()),nearest_center_frac=float(d[i].min())))
  write_csv(root/'new_views.csv',addedposes)
  stats=dict(min_axis_deg_q50_p90=np.percentile(ang.min(1),[50,90]).tolist(),min_center_frac_q50_p90=np.percentile(d.min(1),[50,90]).tolist(),n_over_30deg=int((ang.min(1)>30).sum()))
 result=dict(scene=s,total=len(cams),train=len(final['train']),original_train=len(final['original_train']),used_in_fit=len(train),extra=len(final['added_train']),protected=len(guard),held_in_fit=0,projection_max_native_px=maxe,refit_without_test=True,secondary_listing=listing_error,extra_coverage=stats,release_sha=sha(root/'camera.json'))
 save(root/'checks.json',result)
 print(s,result['total'],result['extra'],result['protected'],f"{maxe:.2e}",stats,flush=True)
 return result
if __name__=='__main__':
 for s in sys.argv[1:]or five:
  if (P/s/'camera.json').is_file():check(s)
