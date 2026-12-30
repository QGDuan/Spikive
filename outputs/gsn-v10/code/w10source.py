"""Confirm exact correspondence between a website model and its independent PLY bytes."""
from w10independent import Table,geometric_fields,primitive
from w10base import *
import dtu_scene,tempfile
import r10_pack as R
def restore_file(sc,t):
 path=V/f'ply/{sc}/{t}.ply'
 if path.is_file():
  with path.open('rb')as f:
   header=f.read(32768).split(b'end_header\n',1)[0]+b'end_header\n'
   assert header.startswith(b'ply\n')and len(header)<32768
  x=np.memmap(path,'<f4','r',offset=len(header)).reshape(-1,110)
  return header,x
 return R.restore(sc,'safe_'+t)
def apply_patch(base,key,patch,absolute=False):
 pos=np.cumsum(patch[key+'Run'].astype('i8'))-1;value=patch[key+'Val']
 assert len(pos)==len(value)and np.all(pos>=0)and np.all(pos<len(base))and np.all(np.diff(pos)>0)
 out=base.copy()
 if absolute:out[pos]=value
 else:out[pos]+=value.astype(out.dtype)
 return out
def validate(sc,t,g,d,meta,p):
 h,raw=restore_file(sc,t)
 assert len(raw)==meta['n']
 assert R.base.file_digest(h,raw)==meta['plySha']
 assert sha(raw[:,:61])==meta['geometrySha']
 assert sha(raw[:,61:93])==meta['featureSha']
 a=g['order'];rot,tang,alpha=primitive(raw)
 b=Table();geometric_fields(b,raw,rot,alpha,a,g)
 lo,w=g['dcrange'];dc=.5+.28209479177387814*raw[:,6:9]
 b.add('dc',np.rint((dc[a]-lo)/w).clip(0,255).astype('u1').T)
 for key in ('xyz','shape','dc'):
  quant=apply_patch(g[key],key,p)
  assert np.array_equal(quant,b.fields[key]),(sc,t,key)
 n=len(raw)
 xyz=b.fields['xyz'].reshape(n,3)*g['xyz1'].reshape(-1,3).repeat(128,axis=0)[:n]+g['xyz0'].reshape(-1,3).repeat(128,axis=0)[:n]
 e=np.linalg.norm(xyz-raw[a,:3],axis=1)
 geom=np.ascontiguousarray(raw[:,:3]),tang,alpha
 with tempfile.TemporaryDirectory()as tmp:func=dtu_scene.build(Path(tmp))
 pixels=0
 for c in cams[sc]:
  view=(c['view'],*c['size'],np.array(c['K']),np.array(c['R']).reshape(3,3),np.array(c['T']))
  ids=dtu_scene.render(func,geom,view,1,False)[0]
  key='pick'+str(c['view'])
  assert np.array_equal(apply_patch(d[key],key,p,True),ids.ravel()),(sc,t,key)
  pixels+=ids.size
 return np.ascontiguousarray(raw[:,61:93]),e,pixels
def audit(sc,t):
 tag=sc+'-'+t
 data=[(T/'safe',sc+'-gs'),(T/'combine',sc+'-geo'),(T/'delta',tag)]
 keys=[];payload=[]
 for folder,name in data:
  m=json.loads((folder/(name+'.json')).read_text())
  assert sha(b''.join((folder/q).read_bytes()for q in m['parts']))==m['sha']
  n,a=unpack(folder,name);payload.append(a);keys.append(m['sha'])
 g,d,patch=payload
 proof=json.loads((T/'delta'/(tag+'.proof.json')).read_text())
 f,e,pixels=validate(sc,t,g,d,proof,patch)
 assert sha(f)==sha(R.field(sc,t,n))
 record=dict(scene=sc,teacher=t,ply=proof['plySha'],n=n,field=proof['featureSha'],geometry=proof['geometrySha'],cloud=keys[0],base=keys[1],pose=keys[2],pixel_matches=pixels,xyz_err_p99=np.quantile(e,.99))
 print(sc,t,pixels,flush=True);return record
if __name__=='__main__':
 groups=[(sc,t)for sc in SCENES for t in TEACHERS]
 completed=set();output=[]
 while len(completed)<32:
  ready=[(s,t)for s,t in groups if (s,t)not in completed and(T/f'delta/{s}-{t}.proof.json').is_file()and (V/f'ply/{s}/{t}.json').is_file()]
  if not ready:time.sleep(3)
  for key in ready:
   output.append(audit(*key));completed.add(key)
 write('w10physical',output)
 print('validated',len(output),sum(r['pixel_matches']for r in output))
