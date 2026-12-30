"""Control for coordinate gauge, camera pose, local sampling and the layer reached by the physical ray."""
from paired import *
from scipy.spatial import cKDTree
rows=[];groups=[]
def stats(a,k):return float(np.median([r[k]for r in a]))
for scene in csvread(V/'metrics/geometry.csv'):
 k,s=scene['scene'],scene['tag'];f=s[2:]
 a=js(Q/f'paired/inputs/{f}.json');views=pairs.get(f)
 reg=js(H/f'paired/registration/{f}.json')
 q=np.array(reg['rotation']);t=np.array(reg['translation']);l=reg['scale']
 x,y=cloud(k),cloud(s)
 n=len(y);m=len(x)
 script="""const d=original();process.stdout.write(Buffer.from(d.adj.buffer,d.adj.byteOffset,d.adj.byteLength))"""
 path=(V/'code/pulse.cjs').read_text().split('function run(')[0].replace('P.resolve(__dirname,', 'P.resolve(process.cwd()+"/code",')+script
 raw=subprocess.check_output(['node','-e',path,'args',k],input=b'{"seeds":[]}')
 old=np.frombuffer(raw,'<u4').reshape(m,12)
 new=np.memmap(D/f'fit/eval/{s}.adj','<u4','r',0,(n,12));arc=np.memmap(V/f'work/arc/eval/{s}.adj','<u4','r',0,(n,12))
 up=x[:,:3]@q.T*l+t
 tree=cKDTree(y[:,:3])
 wide=cKDTree(up)
 def reach(z,g,i):
  return np.linalg.norm(z[i,:3]-z[g[i],:3],axis=1).max()
 group=[]
 for p in a['queries']:
  i=p['original_id'];j=p['hit']
  if j<0:continue
  loc=up[i]
  r0=reach(up,old,i);r1=reach(y,new,j);r2=reach(y,arc,j)
  c=views[p['src']]['new']
  def z(u):return np.asarray(c['R'][-3:])@u+c['T'][2]
  # Compare spatial support at a fixed 3D anchor too, avoiding a change in optical layer.
  dmin,jj=tree.query(loc);r3=reach(y,new,jj)
  def old2new(v):
   u=np.array(v['new']['R']).reshape(3,3)@loc+np.array(v['new']['T'])
   return u[:2]/u[2]*v['new']['K'][:2]+v['new']['K'][2:]-.5
  for w in csvread(V/'metrics/centers.csv'):
   if w['scene']!=k or int(w['q'])!=p['q']:continue
   v=views[int(w['target'])]
   # The same OLD Gaussian seen through the new pose, in new sensor coordinates.
   pixel_error=np.linalg.norm(old2new(v)-asnew(v,project(x,i,v['old'])))
   g=dict(scene=k,tag=s,q=p['q'],target=w['target'],old_id=i,new_id=j,r0=r0,r1=r1,r2=r2,reach=r1/r0,arc=r2/r0,sameplace=r3/r0,
     support=dmin/r0,depth_error=abs(z(loc)-z(y[j,:3]))/z(loc),center_displacement=np.linalg.norm(loc-y[j,:3])/r0,
     camera_shift_px=pixel_error,ray_shift_px=float(w['drift_px']),core_iou=float(w['core_iou']),w14=float(w['direct_iou']))
   for filename,arms in [('factors',['SwapF','Range']),('check',['FixCover','FixDense','EvidenceNear','Evidence'])]:
    for r in csvread(V/f'metrics/{filename}_details.csv'):
     if r['panel']=='paired'and r['scene']==s and int(r['q'])==p['q'] and r['view']==w['target'] and r['method'] in arms:g[r['method']]=float(r['iou'])
   assert 'EvidenceNear'in g
   rows.append(g);group.append(g)
 clicks={w['q']:w for w in group}
 avg=lambda k:np.mean([np.mean([r[k]for r in group if r['q']==c])for c in clicks])
 diag=dict(scene=k,points=len(clicks),views=len(group),**{z:stats(list(clicks.values()),z)for z in ['reach','arc','sameplace','support','depth_error','center_displacement']},**{z:stats(group,z)for z in ['camera_shift_px','ray_shift_px']},**{z:avg(z)for z in ['core_iou','w14','SwapF','Range','FixCover','FixDense','EvidenceNear','Evidence']})
 groups.append(diag);print(k,len(clicks),*(round(float(z),3)for z in list(diag.values())[3:]),flush=True)
table(V/'metrics/gauge.csv',groups);table(V/'metrics/gauge_details.csv',rows)

