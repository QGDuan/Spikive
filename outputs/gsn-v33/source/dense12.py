"""Dense V32 lineage audit. Displacement is geometric only and cannot evaluate semantic correctness."""
from audit28 import *
def project(x,c):
 R=np.asarray(c['R']).reshape(3,3)
 y=x@R.T+c['T']
 u=(y[:,:2]/np.maximum(y[:,2:3],1.e-8)*c['K'][:2]+c['K'][2:])/c['size']
 return u,(y[:,2]>.001)&np.all((u>=0)&(u<1),axis=1)
def scene(s,d):
 b=s[2:]
 parent=D/b;fine=V.parent/'accurate'/b;up=U/'long'/b
 v,ref=disp(parent/'sam2.ply');v1,ref1=disp(up/'sam2.ply')
 assert np.array_equal(ref[:,61:],ref1[:,61:]) and np.array_equal(ref[:,:3],ref1[:,:3])
 c=read(parent/'camera.json');h=read(fine/'input.json');meta=read(fine/'metrics.json')
 assert set(c['train'])<=set(h['train']) and set(c['held'])<=set(h['held']) and not set(h['train'])&set(h['held']+h['unused'])
 assert set(map(int,h['cameras']))==set(h['train'])==set(meta['train'])
 assert not [i for i in c['train'] if not(np.allclose(c['cameras'][str(i)]['R'],h['cameras'][str(i)]['R'],rtol=0.,atol=1e-10)and np.allclose(c['cameras'][str(i)]['T'],h['cameras'][str(i)]['T'],rtol=0.,atol=1e-10))]
 p=np.fromfile(fine/'parent.i32','<i4')
 birth=np.fromfile(fine/'birth.u8','u1');assert sha(p)==meta['parent']==d['parentSha'] and sha(birth)==meta['birth']
 old=len(ref);m,cloud=disp(fine/'sam2.ply');n=len(cloud)
 assert d['parentXYZ']==sha(ref[:,:3]) and m['geometry_sha']==d['geometrySha'] and len(p)==len(birth)==n
 assert p.min()>=0 and p.max()<old
 assert np.bincount(birth).tolist()==meta['counts']
 q=unpack(d,'data32',['parent32','xyz']);assert sha(q['parent32'])==sha(p)
 assert sha(q['xyz'])==sha(cloud[:,:3])==d['xyzSha']
 del q
 for off in range(0,n,65536):
  sl=slice(off,off+65536)
  assert np.array_equal(cloud[sl,61:],ref[p[sl],61:])
 cnt=np.bincount(p,minlength=old);assert cnt.min()>0
 line=np.load(parent/'lineage.npz');source=line['parent']
 good=np.any(cloud[:,61:93]!=0,axis=1);n_source=np.unique(source[p[good]]).size
 assert np.array_equal(line['source'][source],ref[:,61:93])
 obj=np.load(A/f'extended/raw/optics/map/{s}_sam2.npz')
 peak=obj['peak'];best=peak.argmax(0);seen=peak.max(0)>0;ids=best[p];vis=seen[p]
 assert c['train']==obj['views'].tolist()
 valid=np.zeros(n,bool);both=np.zeros(n,bool)
 dist=np.zeros(n);cnt_disagree=np.zeros(n,bool);cnt_change=np.zeros(n,bool);cnt_intri=np.zeros(n,bool)
 motion=np.zeros(n);intri=np.zeros(n)
 for j,id in enumerate(c['train']):
  prev=c['cameras'][str(id)];new=h['cameras'][str(id)]
  sel=np.flatnonzero((ids==j)&vis)
  x=ref[p[sel],:3].copy();y=cloud[sel,:3].copy()
  q0,v0=project(x,prev);q1,v1=project(x,new);q2,v2=project(y,new)
  both[sel]=v0&v1;valid[sel]=v0&v1&v2
  cnt_intri[sel]=np.any(np.floor(64*q0)!=np.floor(64*q1),axis=1)
  cnt_change[sel]=np.any(np.floor(64*q0)!=np.floor(64*q2),axis=1)
  cnt_disagree[sel]=np.any(np.floor(64*q1)!=np.floor(64*q2),axis=1)
  dist[sel]=np.linalg.norm((q2-q0)*prev['size'],axis=1)
  motion[sel]=np.linalg.norm((q2-q1)*prev['size'],axis=1)
  intri[sel]=np.linalg.norm((q1-q0)*prev['size'],axis=1)
 # This is a first-order screen-space diagnostic, not a new per-pixel visibility calculation.
 groups=[]
 for mark,k in [('all',np.ones(n,bool)),('original',birth==0),('stereo',birth==1),('sparse',birth==2)]:
  sel=k&valid;j=k&both
  groups.append(dict(scene=s,origin=mark,n=int(k.sum()),with_parent_response=int(np.sum(k&vis)),projectable_parent=int(j.sum()),both_centers_in_bounds=int(sel.sum()),zero_32=int(np.sum(k&~good)),dist_gt8=int(np.sum(dist[sel]>8)),same_center_different_K_token_changed=int(cnt_intri[j].sum()),same_K_moved_token_changed=int(cnt_disagree[sel].sum()),all_shifts_token_changed=int(cnt_change[sel].sum()),**{name+q:float(np.quantile(a[b],level))if b.any()else None for q,level in (('_p50',.5),('_p95',.95),('_p99',.99))for name,a,b in [('all_px',dist,sel),('motion_px',motion,sel),('K_px',intri,j)]}))
 return dict(scene=s,n=n,old=old,cameras=len(h['train']),feature_cameras=len(c['train']),source_live_nonzero=n_source,raw_seen=int(seen.sum()),dense_raw_unseen=int((~vis).sum()),zero32=int((~good).sum()),origin=meta['counts'][0],nearest=n-meta['counts'][0],multi=int(np.sum(cnt>1)),max_children=cnt.max().item(),children_p99=float(np.quantile(cnt,.99)),old_feature=v['feature_sha'],dense_feature=m['feature_sha'],parent_sha=sha(p),dense_ply=m['ply_sha'],dense_web=d['sha']),groups
if __name__=='__main__':
 rows=[];members=[]
 for s,d in sorted(js('dense32.js').items()):
  a,b=scene(s,d);rows.append(a);members+=b
  print(s,a['n'],a['nearest'],a['source_live_nonzero'],b[0]['motion_px_p95'],b[0]['K_px_p95'],flush=True)
  csvout('dense12.csv',rows);csvout('displacement.csv',members)
 assert len(rows)==12
