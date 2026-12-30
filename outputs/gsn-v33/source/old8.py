"""Independent CPU checks of the original 8 SAM2 PLYs, two optical trials, RGB triptychs, and actual V32 bytes."""
import csv,hashlib,json,zlib
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
O=HERE.parents[1];V=O/'gsn-v32/ray';A=O/'gsn-v29';U=A/'upgrade'
def read(p):return json.loads(p.read_text())
def js(k):
 x=(V/k).read_text()
 return json.JSONDecoder().raw_decode(x[x.index('{'):])[0]
def sha(a):return hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
def hd(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for a in iter(lambda:f.read(2**20),b''):h.update(a)
 return h.hexdigest()
def check_raster(m,d):
 z=b''.join((V/d/k).read_bytes()for k in m['parts'])
 assert sha(z)==m['sha'] and len(z)==m['packed']
 return zlib.decompress(z)
def disp(p):
 a=read(p.with_suffix('.json'));assert hd(p)==a['ply_sha']
 u=np.memmap(p,dtype='<f4',mode='r',offset=a['header'],shape=(a['n'],110))
 assert u.nbytes+a['header']==p.stat().st_size
 assert sha(u[:,61:93])==a['feature_sha']
 return a,u
def csvout(p,rows):
 with (HERE/p).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def ps(a,b):
 return float(-10*np.log10(np.mean(((a.astype(float)-b)/255)**2)+1e-12))
def multi(rows):
 return {k:float(np.mean([r[k]for r in rows])) for k in ['psnr_old','psnr_768','psnr_1860','ssim_old','ssim_768','ssim_1860','byte_old','byte_1860','web_original','web_black','web_native','web_id_agree']}
def main():
 calibration=read(O/'gsn-v23/objects/cameras.json'); first=read(O/'gsn-features/plan.json')
 line=read(U/'metrics/lineage.json');net=js('boot12.js')['packs']; native=js('colors29.js')
 web={(r['scene'],int(r['view'])):r for r in csv.DictReader((U/'studio/proof/core8/summary.csv').open())}
 assert len(web)==43 and set(calibration)==set(native)==set(first)
 rows=[];records=[];stats=[];labels=[]
 for s in sorted(calibration):
  source=O/f'gsn-v14/ply/{s}/sam2.ply';o,base=disp(source);n=len(base)
  assert o['ply_sha']==line[s]['geometry'] and sha(base[:,:61])==o['geometry_sha']
  f=net[s+'-sam2'];g=net[s+'-sam2-syn'];color=native[s]
  assert f['plySha']==color['plySha']==o['ply_sha'] and f['featureSha']==g['featureSha']==o['feature_sha'] and f['geometrySha']==color['geometrySha']==o['geometry_sha']
  for m in (f,g,net[s+'-sam2-pose']):assert len(check_raster(m,'data10'))==m['raw']
  raw=check_raster(color,'color29')
  z=np.frombuffer(raw,dtype='u1').reshape(4,-1).T.copy().view('<f4').ravel()
  assert sha(z)==color['colorSha'] and np.array_equal(z[:3*n].reshape(n,3),base[:,6:9]) and np.array_equal(z[3*n:].reshape(n,45),base[:,9:54])
  del z,raw
  basis=O/f'gsn-v9/models/general9/local/{s}_sam2.npz'
  proof=read(basis.with_suffix('.json')); assert proof['feature']==o['feature_sha']
  with np.load(basis)as b:
   assert b['W'].shape==(32,288)and sha(b['W'])==proof['projection']and sha(b['mean'])==proof['mean']
  cams={c['view']:c for c in calibration[s]}
  assert set(line[s]['train']).isdisjoint(line[s]['held']) and set(cams)==set(line[s]['train']+line[s]['held'])
  for i,c in cams.items():assert hd(Path(c['source']))==c['sha256']
  assert not {cams[i]['sha256']for i in line[s]['train']}&{cams[i]['sha256']for i in line[s]['held']}
  assert [q['view']for q in proof['frames']]==first[s]['train'] and set(first[s]['train'])<=set(line[s]['train'])
  for frame in proof['frames']:
   c=cams[frame['view']]
   assert frame['rgb']==sha(np.asarray(Image.open(c['source']).convert('RGB')))
  assert (V/'boot12.js').read_bytes()==(O/'gsn-v18/ray/boot12.js').read_bytes()
  labels.append(dict(scene=s,n=n,source=str(source.resolve()),xyzhash=sha(base[:,:3]),feature=proof['feature'],basis=str(basis),W=proof['projection'],valid=proof['valid'],synapse_weight=g['sourceW'],address=g['sourceIx'],old_ply=o['ply_sha'],color=sha(base[:,6:54]),web_color_equal=True,web_features_equal=True,web_w14_equal_v18=True))
  tests={}
  for trial,steps in [('core8',768),('long8',1860)]:
   folder=U/trial/s
   x,a=disp(folder/'sam2.ply');meta=read(folder/'metrics.json')
   assert x['ply_sha']==meta['cloud'] and meta['source']==o['ply_sha']
   assert len(a)==n and x['feature_sha']==o['feature_sha'] and all(np.array_equal(a[:,sl],base[:,sl])for sl in [slice(0,6),slice(61,None)])
   assert meta['steps'][-1]==steps and x['xyz_sha']==sha(base[:,:3])
   assert meta['train']==(first[s]['train']if trial=='core8' else line[s]['train'])
   tests[trial]={r['view']:r for r in meta['held']}
   assert set(line[s]['held'])<=set(tests[trial]) and set(meta['train']).isdisjoint(tests[trial])
   change={}
   for field,sl in [('xyz',slice(3)),('dc',slice(6,9)),('sh',slice(9,54)),('opacity',slice(54,55)),('radius',slice(55,57)),('quaternion',slice(57,61)),('feature',slice(61,93)),('snn',slice(93,None))]:
    change[field+'_changed']=int(np.count_nonzero(np.any(a[:,sl]!=base[:,sl],axis=1)))
   records.append(dict(scene=s,version=trial,source=o['ply_sha'],output=x['ply_sha'],n=n,steps=steps,n_train=len(meta['train']),reported_test=len(meta['held']),strict_test=len(line[s]['held']),**change))
   del a
  here=[]
  for i in line[s]['held']:
   c=cams[i]
   assert c['K'][2:]==[d/2 for d in c['size']]
   y=np.array(Image.open(U/f'long8/{s}/{i}.png').convert('RGB'))
   gt,old,new=np.split(y,3,axis=1)
   assert np.array_equal(gt,np.asarray(Image.open(c['source']).convert('RGB')))
   base0=tests['core8'][i]['base'];base1=tests['long8'][i]['base']
   assert max(abs(base0[k]-base1[k])for k in base0)<1e-4
   t1,t2=tests['core8'][i]['refined'],tests['long8'][i]['refined']
   raw=web[s,i]
   q0=ps(gt,old);q1=ps(gt,new)
   assert abs(float(raw['original'])-q0)<1e-4 and abs(float(raw['step10k'])-q1)<1e-4
   p=U/f'core8/{s}/{i}.png'
   delta=None
   if p.is_file():
    g0,o0,n0=np.split(np.array(Image.open(p).convert('RGB')),3,axis=1)
    assert np.array_equal(g0,gt) and np.array_equal(o0,old)
    delta=ps(gt,n0)
   here.append(dict(scene=s,view=i,source=c['source'],sha=c['sha256'],w=c['size'][0],h=c['size'][1],psnr_old=base1['psnr'],psnr_768=t1['psnr'],psnr_1860=t2['psnr'],ssim_old=base1['ssim'],ssim_768=t1['ssim'],ssim_1860=t2['ssim'],byte_old=q0,byte_768=delta,byte_1860=q1,web_original=float(raw['css']),web_black=float(raw['web']),web_native=float(raw['native']),web_id_agree=float(raw['nativeIdMatch'])))
  stats.append(dict(scene=s,n=n,frame_count=len(here),**multi(here)))
  print(s,n,len(here),stats[-1]['psnr_old'],stats[-1]['psnr_768'],stats[-1]['psnr_1860'],flush=True)
  rows.extend(here)
 assert len(rows)==43 and len(set(q['synapse_weight'] for q in labels))==8
 csvout('original8_views.csv',rows);csvout('original8_scene.csv',stats);csvout('original8_versions.csv',records)
 (HERE/'original8.json').write_text(json.dumps(dict(first=labels,nodes=sum(q['n']for q in stats),held=len(rows),trial_png=sum(q['byte_768']is not None for q in rows),frame_mean=multi(rows),scene_mean=multi(stats),weaker={k:sum(q[k]<q[k.split('_')[0]+'_old']for q in rows)for k in ['psnr_768','psnr_1860','ssim_768','ssim_1860','byte_1860']}),indent=2)+'\n')
if __name__=='__main__':main()
