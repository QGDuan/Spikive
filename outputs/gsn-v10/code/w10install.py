"""Install generated assets into the V10 working copy only. Publishing is separate."""
from w10base import *
import shutil
site=V/'ray';dest=site/'data10'
def combine(sc):
 n=g=None
 x=Pack()
 for root,kind in [('graph','geo'),(T_SRC,'rays')]:
  m,data=unpack(T/root,sc+'-'+kind)
  if n is not None:assert m==n
  n=m
  for k,v in data.items():x.add(k,v)
 x.save(n,T/'combine',sc+'-geo')
def install():
 dest.mkdir(exist_ok=True)
 old={}
 if(dest/'manifest.json').exists():old=json.loads((dest/'manifest.json').read_text())
 manifest={};sources={};assets=set()
 independent=FIELD=='local'
 if independent:
  receipts={(r['scene'],r['teacher']):r for r in csv.DictReader((V/'metrics/r10_independent.csv').open(encoding='utf-8-sig'))}
  assert T_SRC=='safe'
 for sc in SCENES:
  for tag in ['gs','geo',*TEACHERS]:
   name=sc+'-'+tag
   folder=T/(T_SRC if tag=='gs'else'combine'if tag=='geo'else MODEL)
   spec=json.loads((folder/(name+'.json')).read_text())
   manifest[name]=spec;manifest[name]['graph']=POLICY
   manifest[name]['field']=FIELD
   manifest[name]['geometry']=T_SRC
   manifest[name]['calibration']=os.getenv('W10_CALIBRATION','base')
   if tag in TEACHERS:
    branch=MODEL if tag in ('dinov3','radio')else ('local'if independent else'native')
    manifest[name]['teacher']=tag
    manifest[name]['candidate']=branch
    if independent:
     raw=receipts[(sc,tag)];proof=json.loads((T/'delta'/(name+'.proof.json')).read_text())
     for fld,col in [('plySha','ply_sha'),('featureSha','feature_sha'),('geometrySha','c0_61_sha')]:
      assert raw[col]==proof[fld]
      spec[fld]=raw[col]
     spec['geometry']='safe_'+tag
     pose=json.loads((T/'delta'/(name+'.json')).read_text())
     pose['teacher']=tag
     pose['calibration']=spec['calibration']
     pose['geometry']=spec['geometry']
     key=name+'-pose'
     manifest[key]=pose
     parts=[]
     for part in pose['parts']:
      assert part.startswith(name+'-')and Path(part).name==part
      leaf=key+part[len(name):]
      assets.add(leaf);sources[leaf]=T/'delta'/part;parts.append(leaf)
     pose['parts']=parts
   for part in spec['parts']:
    assert (folder/part).is_file()and Path(part).name==part
    assets.add(part);sources[part]=folder/part
 other=sum(p.stat().st_size for p in site.rglob('*')if p.is_file()and dest not in p.parents)
 meta=json.dumps(manifest,separators=(',',':'))
 total=sum(p.stat().st_size for p in sources.values())+len(meta)
 print('data',total,'other',other,'margin',268435456-total-other,'total',total+other,flush=True)
 if os.getenv('W10_DRY'):return
 assert total+other<=268435456,'site too large'
 # Only retire content-addressed parts owned by the previous local manifest.
 for m in old.values():
  for part in m['parts']:
   if part not in assets and Path(part).name==part and part.endswith('.bin'):(dest/part).unlink(missing_ok=True)
 for leaf,src in sources.items():
  if (dest/leaf).exists():assert (dest/leaf).stat().st_size==src.stat().st_size
  else:shutil.copyfile(src,dest/leaf)
 (dest/'manifest.json').write_text(meta)
 assert {p.name for p in dest.glob('*.bin')}==assets
 write('w10assets',[dict(scene=sc,asset=k,packed=manifest[sc+'-'+k]['packed'],raw=manifest[sc+'-'+k]['raw'],sha=manifest[sc+'-'+k]['sha'],src=T_SRC,graph=POLICY,field=FIELD,calibration=manifest[sc+'-'+k]['calibration'])for sc in SCENES for k in [n[len(sc)+1:] for n in manifest if n.startswith(sc+'-')]])
if __name__=='__main__':
 T_SRC,MODEL,POLICY,FIELD=sys.argv[1:5]
 if not os.getenv('W10_SKIP_COMBINE'):
  with ProcessPoolExecutor(3)as pool:list(pool.map(combine,SCENES))
 install()
