"""Only change the seed: maximize pixel contribution times pooled prior instance support."""
import bridge6 as t
from table6 import *
def pick(z,ob,ray,scene,cam,rows):
 ids,mx,h=ob.render(ray,scene,cam,1,True)
 f=z.f
 for q in rows:
  x,y=q['x'],q['y'];pix=x+y*ids.shape[1]
  a,b=np.searchsorted(h['pix'],[pix,pix+1])
  old=int(ids[y,x]);q['original']=q['seed']=old;q['hits']=b-a
  if a==b:continue
  sample=h[a:b];idx=sample['id'];w=sample['w']
  votes=np.zeros(len(idx))
  for i in range(f.k):
   labels=f.winner[i,idx]
   votes+=f.c[i,idx].astype('f8')*f.quality[f.offset[i]+labels]*(labels>0)
  score=w*votes
  if score.max()>0:q['seed']=int(idx[score.argmax()])
def report():
 for trial,arms in [('cold',('raw','input')),('paired',('preserved','reset'))]:
  out=ROOT/f'experiment/ray_{trial}';changes=[]
  for sc in t.SCENES:
   for arm in arms:
    name=f'{sc}_{arm}';src=ROOT/f'experiment/relay_{trial}'
    baseline=read(src/(name+'.csv'));test=read(out/(name+'.csv'))
    assert len(baseline)==len(test)
    assert json.loads((out/(name+'.json')).read_text())==json.loads((src/(name+'.json')).read_text())
    for x,y in zip(baseline,test):
     assert all(x[k]==y[k] for k in ['src','x','y','idx','view','direction','gt_px','click'])
     assert x['seed']==y['original']
     if x['seed']==y['seed']:assert x['sha256']==y['sha256']
    prompts={(q['src'],q['x'],q['y'])for q in test}
    changed={(q['src'],q['x'],q['y'])for q in test if q['seed']!=q['original']}
    changes.append(dict(scene=sc,method=arm,pixels=len(prompts),changes=len(changed)))
  write(ROOT/f'metrics/ray_{trial}6.csv',summary(out))
  write(ROOT/f'metrics/picks_{trial}6.csv',changes)
if __name__=='__main__':
 if sys.argv[1]=='report':report()
 else:
  sc,arm=sys.argv[1:];trial='cold' if arm in ('raw','input')else 'paired'
  t.DEST=ROOT/f'experiment/ray_{trial}'
  t.measure(sc,arm,True,pick)
