"""One ray into one frozen map. Only 3D IDs and event counts are returned."""
from paths import *
import argparse,subprocess,tempfile
ARMS=('F24','Direct24','Wide24')
def field(s,t):
 tag=s+'_'+t
 pack=R/'fields'/f'{tag}.npz'
 if pack.exists():
  with np.load(pack,allow_pickle=False)as z:geo,f=z['geo'],z['f']
 else:
  x,f,shape,meta=inputs(s,t)
  geo=np.ascontiguousarray(np.column_stack([x,shape]),dtype='<f4')
 return geo,f
def predict(s,t,qs,arms,dest):
 assert (s,t) in TAGS and set(arms)<=set(ARMS)
 tag=s+'_'+t
 geo,f=field(s,t);g=adj(s,len(f))
 gate=read(M/'time12'/f'{tag}.json');end=read(M/'end14'/f'{tag}.json')
 assert sha(f)==gate['feature_sha']==end['feature'] and sha(geo[:,:3])==gate['xyz_sha'] and sha(g)==gate['adj_sha']==end['adj']
 assert gate['scene']==end['scene']==s and gate['teacher']==end['teacher']==t
 arrays={'geo':geo,'f':f,'adj':g}
 if set(arms)-{'Direct24'}:
  m=read(M/'links'/f'{tag}.json')
  assert m['feature']==gate['feature_sha'] and m['xyz']==gate['xyz_sha'] and m['adj']==gate['adj_sha']
  with np.load(M/'links'/f'{tag}.npz',allow_pickle=False)as z:
   for name in ['codes',*[a for a in arms if a!='Direct24']]:
    arrays[name]=z[name];assert sha(arrays[name])==m[name]
 with tempfile.TemporaryDirectory()as work:
  d=Path(work)
  for k,a in arrays.items():a.tofile(d/k)
  write(d/'request.json',dict(arms=arms,queries=[{k:r[k]for k in ('q','x','y','view')}for r in qs],cameras=read(R/'cameras'/f'{s}.json'),
         weights=gate['w'],terminal=end['sphere'],sha={k:sha(a) for k,a in arrays.items()}))
  subprocess.run(['node',str(HERE/'decode.cjs'),str(d)],check=True)
  for a in arms:
   rows=read(d/f'{a}.json');parts=[];off=[0]
   assert len(rows)==len(qs)
   for row,q in zip(rows,qs):
    ids=np.fromfile(d/f"{a}_{row['q']}.bin",'<i4')
    assert row['q']==q['q']and sha(ids)==row['ids'] and len(ids)==row['n']
    if len(ids):assert ids[0]==row['seed'] and ids.min()>=0 and ids.max()<len(geo) and len(np.unique(ids))==len(ids)
    else:assert row['seed']==-1
    parts.append(ids);off.append(off[-1]+len(ids))
   out=dest/a;out.mkdir(exist_ok=True,parents=True)
   write(out/f'{tag}.json',rows)
   np.savez_compressed(out/f'{tag}.npz',ids=np.concatenate(parts),offset=off)
 return rows
def batch(pair):
 s,t=pair;qs=read(R/'protocol'/f'{s}.json')
 rows=predict(s,t,qs,ARMS,R/'predictions')
 print(s,t,len(rows),'clicks',flush=True)
 return len(rows)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--batch',action='store_true')
 ap.add_argument('--scene',choices=SCENES);ap.add_argument('--teacher',choices=TEACHERS)
 ap.add_argument('--arm',choices=ARMS,default='F24')
 for k in ['view','x','y']:ap.add_argument('--'+k,type=int)
 ap.add_argument('--out',type=Path)
 args=ap.parse_args()
 if args.batch:
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(5)as p:assert sum(p.map(batch,TAGS))==1200
 else:
  if any(v is None for v in (args.scene,args.teacher,args.view,args.x,args.y,args.out)):ap.error('specify --scene --teacher --view --x --y --out')
  args.out.mkdir(parents=True,exist_ok=False)
  rows=predict(args.scene,args.teacher,[dict(q=0,x=args.x,y=args.y,view=args.view)],(args.arm,),args.out)
  print(json.dumps(rows[0]))
