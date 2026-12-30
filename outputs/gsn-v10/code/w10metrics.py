"""Compare independent source and production web predictions under the same projection."""
from w10base import *
def read(metric):return list(csv.DictReader((V/'metrics'/(metric+'.csv')).open(encoding='utf-8-sig')))
def matrix(metric,*columns):
 x=read(metric)
 y={tuple(row[col]for col in columns):row for row in x}
 assert len(y)==len(x)
 return y
def means(r,k):return float(np.mean([float(x[k])for x in r]))
columns=['teacher','scene','direction','idx','click','src','x','y','view','name']
z,w=[matrix('g10_'+tag+'_views',*columns)for tag in ('Z','WZ')]
assert z.keys()==w.keys()and len(z)==3044
out=[]
for key,ref in z.items():
 web=w[key];a,b=[float(x['iou'])for x in (ref,web)]
 assert ref['picked']==web['picked']
 out.append({k:ref[k]for k in columns}|dict(seed=ref['picked'],annotation_seed=ref['seed'],source=ref['source'],size=ref['size'],native_iou=a,web_iou=b,delta=b-a,absolute=abs(b-a)))
write('w10comparison',out)
r=sorted(out,key=lambda row:row['delta'])
print('all',len(out),'mean_abs',means(out,'absolute'),'worst',r[0],'best',r[-1])
c,d=[matrix('g10_'+tag,'teacher','group')for tag in ('Z','WZ')]
cols=[]
for t in TEACHERS+['mean']:
 for group in ['all','small','large','five','B','reverse','in','out',*SCENES,'all_projections']:
  key=t,group
  if key not in c:continue
  assert c[key]['n']==d[key]['n']
  a,b=float(c[key]['iou']),float(d[key]['iou'])
  cols.append(dict(teacher=t,group=group,n=c[key]['n'],native_iou=a,web_iou=b,delta=b-a))
  if t=='mean'or group=='all':print(t,group,c[key]['n'],*(round(u*100,3)for u in (a,b,b-a)))
write('w10groups',cols)
old=read('w10preview_v8');new=read('w10preview_independent');browser=read('w10chrome')
renders=[]
for sc in SCENES+['mean']:
 a=[r for r in old if sc in ('mean',r['scene'])]
 b=[r for r in new if sc in ('mean',r['scene'])]
 browser_rows=[r for r in browser if sc in ('mean',r['sc'])]
 row=dict(scene=sc,n=len(browser_rows))
 for k in ['v9','half','intersection','unclipped_dc','packed','raw']:
  row[k+'_psnr']=means([r for r in a if r['method']==k],'psnr')
 for k in TEACHERS:
  row[k+'_psnr']=means([r for r in b if r['method']==k],'psnr')
 row['chrome_sam1']=means(browser_rows,'psnr')
 row['v9_hit']=means([r for r in a if r['method']=='v9'],'pick_agreement')
 row['v10_hit']=means(b,'pick_agreement')
 renders.append(row)
write('w10render_summary',renders)
print('render',renders[-1])
groups=read('w10worker')
for term in ('false','true'):
 a=[r for r in groups if r['cached']==term]
 print('worker',term,len(a),*(np.round(np.percentile([float(x[k])for x in a],[50,95]),2)for k in ['first','repeat','load','setup']))
l=read('w10lineage')
print('entries',len(l),'pixels',sum(int(r['exact_camera_pixels']) for r in l),'cosine',means(l,'cosine'),'least cosine',min(float(r['cosine'])for r in l))
print('assets',sum(p.stat().st_size for p in (V/'ray').rglob('*')if p.is_file()))
