"""Trace the installed byte stream to ordered source IDs, teachers, channels and folds."""
from w10base import *
import r10_pack as R
from w10source import validate
APP=V/'ray'
DATA=APP/'data10'
manifest=json.loads((DATA/'manifest.json').read_text())
def read(sc,kind):
 tag=f'{sc}-{kind}'
 m=manifest[tag]
 assert all(Path(part).name==part and part.startswith(tag+'-'+m['sha'][:12])for part in m['parts'])
 binary=b''.join((DATA/part).read_bytes()for part in m['parts'])
 assert m['kind']=='deflate' and sha(binary)==m['sha'] and len(binary)==m['packed']
 plain=zlib.decompress(binary);assert len(plain)==m['raw']
 out={};pos=0
 for key,(offset,dtype,count,trans)in m['map'].items():
  assert pos==offset
  width=np.dtype(dtype).itemsize
  x=np.frombuffer(plain,'u1',width*count,offset)
  if trans:x=x.reshape(width,count).T.copy()
  out[key]=x.view(dtype).reshape(-1)
  pos+=count*width
 assert pos==len(plain)
 return out,m
def trace(sc):
 g,c=read(sc,'gs');d,meta=read(sc,'geo')
 assert c['geometry']==meta['geometry']=='safe'
 assert set(d)=={'confidence','surface','adj'}|{f"pick{x['view']}"for x in cams[sc]}
 n=c['n'];a=g['order'];assert np.array_equal(np.sort(a),np.arange(n))
 src=R.restore(sc,'safe_rgb')[1]
 geom=sha(src[:,:61])
 row=next(q for q in csv.DictReader((V/'metrics/w10display_safe.csv').open())if q['scene']==sc)
 assert geom==row['geometry']
 xyz=g['xyz'].reshape(n,3)*g['xyz1'].reshape(-1,3).repeat(128,axis=0)[:n]+g['xyz0'].reshape(-1,3).repeat(128,axis=0)[:n]
 e=np.linalg.norm(xyz-src[a,:3],axis=1)
 assert np.max(np.abs(g['shape'].reshape(6,n)[2]/255-1/(1+np.exp(-src[a,54]))))<=.5/255+1.e-6
 del src
 for view in cams[sc]:
  ids=d[f"pick{view['view']}"]
  assert len(ids)==math.prod(view['size']) and ids.min()>=-1 and ids.max()<n
 proof=json.loads((V/f'models/general10/proof/{sc}_geo.json').read_text())
 z=d['adj'].reshape(n,12)
 adj=a[((z>>1).astype('i4')^-(z&1).astype('i4'))+np.arange(n)[:,None]]
 inv=np.argsort(a)
 confidence=d['confidence'].reshape(15,n)
 assert sha(adj[inv])==proof['adj']
 assert sha(confidence[:,inv])==proof['c'] and sha(d['surface'].reshape(15,n)[:,inv])==proof['surface']
 entries=[]
 for t in TEACHERS:
  x,m=read(sc,t);kind=m['candidate']
  assert m['teacher']==t and m['n']==n and m['geometry']=='safe_'+t and m['field']=='local'
  patch,pm=read(sc,t+'-pose')
  assert pm['teacher']==t and pm['n']==n and pm['geometry']==m['geometry']
  assert set(x)=={'books','codes','stats','label','tokens','views','stop','reliability'}
  if os.getenv('W10_PRIOR'):
   # A concurrent physical verification may run before the final model is selected.
   # Reuse only the identical byte stream, geometry, field and source file.
   r=next(row for row in csv.DictReader((V/'metrics/w10physical.csv').open())if row['scene']==sc and row['teacher']==t)
   assert (r['ply'],r['field'],r['geometry'])==(m['plySha'],m['featureSha'],m['geometrySha'])
   assert (r['base'],r['cloud'],r['pose'])==(meta['sha'],c['sha'],pm['sha'])
   pixels=int(r['pixel_matches']);p99=float(r['xyz_err_p99'])
   assert pixels==sum(math.prod(view['size'])for view in cams[sc])
   f=R.field(sc,t,n)
  else:
   f,e,pixels=validate(sc,t,g,d,m,patch);p99=np.quantile(e,.99)
  assert sha(f)==sha(R.field(sc,t,n))==m['featureSha']
  codes=x['codes'].reshape(-1,n);b=x['books'].view('f2').reshape(-1,256,32)
  y=np.zeros_like(f)
  for book,indices in zip(b,codes):y+=book[indices]
  # Invert spatial coding before computing the per-Gaussian cosine.
  y=y[inv];alive=np.any(f!=0,1)
  assert not np.any(y[~alive])
  y/=np.maximum(1.e-8,np.linalg.norm(y,axis=1,keepdims=True))
  sim=(f*y).sum(1)[alive];assert np.isfinite(sim).all()and sim.mean()>.9
  assert np.allclose(f.mean(0,dtype='f8'),x['stats'][:32],rtol=1e-7,atol=1.e-8)
  labels=np.zeros((15,n),'u2');labels[confidence>0]=x['label'];labels=labels[:,inv]
  source=NET/sc/(t+('' if kind in ('native','local')else '_'+kind)+'.npz')
  with np.load(source)as raw:
   assert np.array_equal(raw['label'],labels)
   offset=0
   for i,(h,width,cols)in enumerate(x['views'].reshape(15,3)):
    assert raw[f'dict{i}'].shape==(h,width)and raw[f'quality{i}'].shape==(cols,)
    bts=raw[f'quality{i}'].tobytes()+raw[f'dict{i}'].tobytes()
    assert bts==x['tokens'][offset:offset+len(bts)].tobytes()
    offset+=len(bts)
   assert offset==len(x['tokens'])
  held='room_lounge' if sc in ('room','lounge')else sc
  for k in ['stop','reliability']:
   path=V/'models/general10'/kind/t/held/(k+'.json')
   rec=json.loads(path.read_text())
   assert rec['teacher']==t and rec['kind']==kind and rec['held']==held and sha(x[k])==rec['sha256']
   assert set(rec['train'])==set(SCENES)-set(held.split('_'))
   if k=='reliability':assert rec['stop']==sha(x['stop'])
  entries.append(dict(scene=sc,teacher=t,branch=kind,policy=m['graph'],points=n,holdout=held,levels=len(codes),xyz_err_p99=p99,cosine=sim.mean(),cosine_p05=np.quantile(sim,.05),source_geometry=m['geometrySha'],source_ply=m['plySha'],exact_camera_pixels=pixels,shared_geometry=geom,source_field=sha(f),candidate_ids=sha(labels),candidate_tokens=sha(x['tokens']),stop=sha(x['stop']),reliability=sha(x['reliability']),asset=m['sha']))
 for key in ['source_field','source_ply','source_geometry','candidate_tokens','asset','stop','reliability']:
  assert len(set(r[key]for r in entries))==len(TEACHERS),key
 print(sc,len(entries),flush=True);return entries
if __name__=='__main__':
 files={p.name for p in DATA.iterdir()if p.is_file()}
 assert files=={'manifest.json'}|{p for m in manifest.values()for p in m['parts']}
 total=sum(p.stat().st_size for p in APP.rglob('*')if p.is_file());assert total<=268435456
 assert not any((APP/name).exists()for name in ('heads','data9','rays'))
 print('total',total,'remaining',268435456-total,'entries',len(manifest),flush=True)
 with ProcessPoolExecutor(max_workers=int(os.environ.get('W10_JOBS','2')))as pool:rows=[v for r in pool.map(trace,SCENES)for v in r]
 assert len(rows)==32
 write('w10lineage',rows)
