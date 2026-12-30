"""Per-pixel prompt seed maps. No evaluation targets used for building maps."""
from joint6 import *
from teacher6 import Teacher6
from input5_geometry import workspace
from dtu_scene import inputs
from archive5 import rebuild
import zlib,observations as ob,eval6
from table6 import write,read,summary
web=HERE/'web/rays'
where=TMP/'warmray'
def build(sc,tmp,fun):
 z=Decoder(sc);f=z.f
 support=np.zeros(z.n)
 for i in range(f.k):
  labels=f.winner[i]
  support+=f.c[i].astype('f8')*f.quality[f.offset[i]+labels]*(labels>0)
 t=Teacher6(sc)
 path=tmp/'source.ply'
 c=dict(t.cfg,workspace=workspace(sc),project=Path(t.cfg['project']),model=str(path))
 with zipfile.ZipFile(t.path)as arch:path.write_bytes(rebuild(arch))
 scene,old,views=inputs(c);cams={int(Path(v[0]).stem):v for v in views}
 assert digest(old)==t.done['feature_sha256']
 prompts=eval6.tasks(sc)
 maps=[]
 for cam in json.loads((web.parent/'cameras6.json').read_text())[sc]:
  v=cam['view'];ids,w,h=ob.render(fun,scene,cams[v],1,True)
  assert list(ids.shape[::-1])==cam['size']
  index=h['pix'];score=(h['w']*support[h['id']]);best=np.zeros(ids.size)
  np.maximum.at(best,index,score)
  win=(score==best[index])&(score>0)
  out=ids.ravel().copy();out[index[win]]=h['id'][win]
  for q in prompts:
   if q['src']==v:
    q['newseed']=int(out[q['y']*ids.shape[1]+q['x']])
    assert int(ids[q['y'],q['x']])==q['seed'],q
  maps.append(out)
  print(sc,v,len(out),sum(out!=ids.ravel()),flush=True)
  del h,score,win,index
 raw=np.concatenate(maps).view('u1').reshape(-1,4).T.copy().tobytes()
 packed=zlib.compress(raw,6)
 assert len(packed)<8*1024*1024
 (web/(sc+'.bin')).write_bytes(packed)
 out=z.clicks([q['newseed']for q in prompts])
 ref=[r for r in read(HERE/'metrics/ids6.csv')if r['scene']==sc and r['method']=='observed']
 for q,a,r in zip(prompts,out,ref):
  if q['newseed']==q['seed']:assert digest(a)==r['sha256']
 write(where/(sc+'.csv'),[dict(q,n=len(a),sha256=digest(a))for q,a in zip(prompts,out)])
 np.savez(where/(sc+'.npz'),ray__ids=np.concatenate(out),ray__offsets=np.r_[0,np.cumsum(list(map(len,out)))])
 return dict(scene=sc,views=len(maps),size=len(packed),sha=digest(packed))
if __name__=='__main__':
 if 'report'in sys.argv:
  folder=HERE/'experiment/ray_warm';allrows=[]
  for sc in SCENES:
   records=read(where/(sc+'.csv'));allrows+=records
   m={(r['direction'],r['idx'],r['click']):r for r in records}
   file=folder/(sc+'.csv');rows=read(file)
   for q in rows:
    r=m[q['direction'],q['idx'],q['click']]
    assert q['n']==r['n']
    q['original']=r['seed'];q['seed']=r['newseed']
   write(file,rows)
  assert len(allrows)==402
  write(HERE/'metrics/ray_ids6.csv',allrows);write(HERE/'metrics/ray_warm6.csv',summary(folder))
 else:
  web.mkdir(exist_ok=True);where.mkdir(exist_ok=True)
  with tempfile.TemporaryDirectory(dir=TMP) as td:
   p=Path(td);fun=ob.build(p)
   checks=[build(sc,p,fun)for sc in SCENES]
   (web/'rays.json').write_text(json.dumps({r['scene']:r for r in checks}))
