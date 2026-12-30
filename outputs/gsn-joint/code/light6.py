"""End-to-end held view comparison of raw and robust cold inputs, before and after appearance refinement."""
from table6 import *
import hashlib,shutil
from stage5 import SCENES
from render6_apply import digest
src=Path('/dev/shm/gsn6/cold_light')
def collect(final=True):
 items=[];long=[];summary=[]
 dest=ROOT/'render'/'cold'
 for sc in SCENES:
  splits=json.loads((ROOT/'input'/(sc+'.json')).read_text())
  if not all((src/arm/'runs/direction'/sc/'verify.json').is_file()for arm in ['raw','input']):
   if final:raise ValueError(sc)
   continue
  tables={};order=None
  for arm in ['raw','input']:
   root=src/arm/'runs'
   agg=[]
   for method in ['profile','angular','consensus']:
    base=root/method/sc
    meta=json.loads((base/'verify.json').read_text())
    assert meta['geometry_equal'] and meta['semantic_equal'] and meta['alpha_equal'] and meta['steps']==240
    assert sorted(map(int,splits['held']))==meta['held'] and sorted(map(int,splits['train']))==meta['train']
    assert set(meta['order'])<=set(meta['train']) and not set(meta['held'])&set(meta['train'])
    if order is None:order=meta['order']
    assert order==meta['order']
    with np.load(base/f'{sc}.npz')as a:
     assert digest(a['delta'])==meta['update_sha256'] and meta['original']==str(a['original'])
    agg+=[q for q in read(base/'views.csv') if q['subset']=='held']
    if method=='consensus':
     path=dest/arm;path.mkdir(parents=True,exist_ok=True)
     shutil.copyfile(base/'verify.json',path/f'{sc}.json')
     shutil.copyfile(base/f'{sc}.npz',path/f'{sc}.npz')
   raw={int(r['view']):r for r in read(ROOT/f'input/{sc}_{arm}.csv')if r['step']=='5500'}
   assert len(agg)==4*len(raw) and len(raw)>0
   for v,r in raw.items():
    a=[j for j in agg if int(j['view'])==v]
    assert len(set(j['alpha_sha256']for j in a))==1
    assert set(j['method']for j in a)=={'v5','profile','angular','consensus'}
    for j in a:
     key='before' if j['method']=='v5'else j['method']
     if key=='before':
      for k in ['psnr','ssim']:assert abs(float(j[k])-float(r[k]))<2e-5,(sc,v,j[k],r[k])
     tables[(arm,v,key)]=j
     long.append(dict(j,method=key,arm=arm))
  for view in sorted(map(int,splits['held'])):
   q=dict(scene=sc,view=view)
   for name,a,m in [('raw','raw','before'),('input','input','before'),('raw_light','raw','consensus'),('input_light','input','consensus')]:
    for k in ('psnr','ssim','mae','edge'):
     q[f'{name}_{k}']=float(tables[a,view,m][k])
   items.append(q)
 def report(name,sel):
  group=dict(scene=name,views=len(sel))
  for k in list(items[0])[2:]:group[k]=float(np.mean([z[k]for z in sel]))
  for k in ['psnr','ssim']:
   for a,b in [('raw','input'),('raw','raw_light'),('input','input_light'),('raw','input_light'),('raw_light','input_light')]:
    d=[z[b+'_'+k]-z[a+'_'+k]for z in sel]
    group[k+'_'+a+'_to_'+b]=float(np.mean(d))
    group[k+'_'+a+'_to_'+b+'_wins']=int(sum(v>0 for v in d))
  summary.append(group)
  print(name,len(sel),*(round(group[k+'_psnr'],4)for k in ('raw','input','raw_light','input_light')),round(group['ssim_raw_to_input_light'],6))
 for sc in dict.fromkeys(z['scene']for z in items):report(sc,[r for r in items if r['scene']==sc])
 report('views',items)
 if final:assert len(summary)==9
 write(ROOT/'metrics/light_views6.csv',items)
 write(ROOT/'metrics/light_detail6.csv',long)
 write(ROOT/'metrics/light6.csv',summary)
if __name__=='__main__':collect('--partial' not in sys.argv)
