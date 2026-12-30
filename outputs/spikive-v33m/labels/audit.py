"""Separate metadata-only split check. Training never reads test labels or clicks."""
from common import *
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
ext=read(O/'gsn-v35/metrics/plan.json')
ori=read(O/'gsn-features/plan.json')
cams=read(O/'gsn-v23/objects/cameras.json')
scenes=['d_kitchen']+[s for s in [*ori,*ext] if s!='d_kitchen']
def thumb(c):
 a=cv2.imread(c['source'],cv2.IMREAD_GRAYSCALE)
 assert a is not None,c['source']
 a=cv2.resize(a,(64,48),interpolation=cv2.INTER_AREA).astype('f4').ravel()
 a-=a.mean();return a/np.linalg.norm(a)
def train(s):
 spec=ext[s] if s in ext else ori[s]
 views=spec['train'];assert len(views)==15 and set(views).isdisjoint(spec['test'])
 orig={r['view']:r for r in cams.get(s,[])}
 meta=read(H/s/'input.json') if s in ext else None
 rows=[]
 for v in views:
  if meta is not None:
   c=meta['cameras'][str(v)]
   assert v in meta['train'] and v not in meta['held'] + meta['unused']
   path=str(F/f'rgb/{s}/images_undistorted/{v}.png'); h=c['rgb_sha']
  else:
   c=orig[v];assert c['trained']
   x=read(R/f'tokens/sam2/{s}_{v}.json')
   assert x['train'] and x['source_sha256']==c['sha256']
   path=x['source'];h=x['source_rgb_sha256']
  rows.append(dict(scene=s,view=v,source=path,rgb=h,size=c['size'],R=c['R'],T=c['T']))
 return rows
def audits():
 tests={}
 for root in [T/'judge',T/'judge/confirm',T/'timejudge']:
  for s,g in read(root/'cameras.json').items():
   for c in g:
    assert not c['trained']
    key=s,c['view']
    if key in tests:assert c['sha256']==tests[key]['sha256']
    else:tests[key]=dict(c,scene=s)
 labels=list(tests.values())
 trains=[x for s in scenes for x in train(s)]
 print('audit',len(trains),len(labels),flush=True)
 allrows=labels+trains
 with ThreadPoolExecutor(8)as pool:th=np.stack(list(pool.map(thumb,allrows)))
 sims=th[len(labels):]@th[:len(labels)].T
 used=defaultdict(list);reasons=[]
 for a,scores in zip(trains,sims):
  s=a['scene'];v=a['view'];assert (s,v) not in tests
  nearest=labels[int(scores.argmax())]
  samepose=any(alias(b['scene'])==alias(s) and np.max(np.abs(np.array(a['R'])-np.array(b['R'])))<1e-5 and np.max(np.abs(np.array(a['T'])-np.array(b['T'])))<1e-4 for b in labels)
  samefile=any(a['source']==b['source'] or a['rgb']==b.get('rgb_sha') for b in labels)
  keep=not(samepose or samefile or scores.max()>=.95)
  reasons.append(dict(scene=s,view=v,similarity=float(scores.max()),closest=nearest['scene'],closest_camera=nearest['view'],pose=samepose,samefile=samefile,allow=keep))
  used[s].append(dict(view=v,source=a['source'],rgb=a['rgb'],size=a['size'],allow=keep))
 writecsv('audit.csv',reasons)
 for s,g in used.items():print(s,sum(c['allow'] for c in g),flush=True)
 assert len(used)==28 and all(any(c['allow'] for c in g)for g in used.values())
 write('plan.json',dict(scenes=used,excluded=sum(not r['allow']for r in reasons),test_cameras=len(labels),source=hd(__file__)))
if __name__=='__main__':audits()
