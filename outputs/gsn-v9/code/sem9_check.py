"""Independent QA, after class labels are frozen. Fixture annotations only cover individual objects."""
from pathlib import Path
import tempfile,zipfile,numpy as np,hashlib,json,csv,gzip
from collections import defaultdict
from transport7 import V6,Teacher6,workspace,inputs,ob,rebuild
from grid7 import plan
from table6 import write
from sem9_labels import HOME,OUT,ROOT,ZH
# Human match between object name and ADE/CLIP labels. No scene-specific choices enter inference.
MATCH={'上罐':151,'左示宽灯':156,'右示宽灯':156,'左前灯':156,'右前灯':156,'前挡风玻璃':159,'前车牌':155,
'红色手柄':157,'桌上深色小盒':42,'浅色笔记本':68,'桌下黑色圆球':120,'盆景花盆':126,'蓝色座椅靠背':20,
'左侧铭牌':44,'正面铭牌':44,'右侧树干':158,'马雕塑':133,'底座正面':41,'底座侧面':41,
'花瓶':136,'干花':67,'左侧雕像':133,'门':15,'圆桌面':16,'门左侧木墙':1,
'左拖鞋':152,'右拖鞋':152,'金属碗':154,'红靠枕':40,'脚凳坐垫':40,'黑音箱':153,'单人椅':31,'深色地毯':29}
def assign(name):
 return 9 if name.startswith('窗 ') else MATCH.get(name,0)
def title(j):
 return ZH[j-1] if j else '未确定'
def main():
 Q=json.loads((ROOT.parent/'gsn-split/web/assets/data.js').read_text().split('=',1)[1].strip().rstrip(';'))['cases']
 scenes=list(dict.fromkeys(q['scene']for q in Q)); assert len(scenes)==8 and len(Q)==60
 group=defaultdict(list)
 for q in Q:
  for v in q['views']:group[q['scene'],v['camera']].append(q)
 with tempfile.TemporaryDirectory(dir=HOME)as tmp:
  path=Path(tmp);ray=ob.build(path);rows=[]
  for sc in scenes:
   t=Teacher6(sc)
   cfg=dict(t.cfg,workspace=workspace(sc),project=Path(t.cfg['project']),model=str(path/'source.ply'))
   with zipfile.ZipFile(t.path)as z:(path/'source.ply').write_bytes(rebuild(z))
   scene,old,views=inputs(cfg);cams={int(Path(v[0]).stem):v for v in views}
   assert hashlib.sha256(old).hexdigest()==json.loads((V6/f'models/surface_{sc}.json').read_text())['semantics']
   fields={t:np.frombuffer(gzip.decompress((OUT/f'{sc}-{t}.bin').read_bytes()),'u1')for t in ('sam1','sam2','dinov3','radio')}
   for t,a in fields.items():assert len(a)==len(old)
   for (s,v),qs in group.items():
    if s!=sc:continue
    assert v not in plan[sc]['train']
    ids=ob.render(ray,scene,cams[v],1,False)[0]
    assert ids.min()>=-1 and ids.max()<len(old)
    for q in qs:
     idx=q['idx'];k=assign(q['name']);x,y=q['xy']
     with np.load(V6/f'eval/masks/{sc}_{idx}_{v}.npz')as m: gt=m['gt'].astype(bool)
     assert gt.shape==ids.shape and gt.sum()>0
     ii=ids[gt];valid=ii>=0
     for t,a in fields.items():
      pred=np.where(valid,a[ii],0)
      counts=np.bincount(pred,minlength=len(ZH)+1)
      top=counts.argmax()
      click=int(a[ids[y,x]]) if q['src']==v and ids[y,x]>=0 else 0
      row=dict(scene=sc,idx=idx,camera=v,teacher=t,name=q['name'],size=q['size'],requested=title(k)if k else '',top=title(top),top_fraction=counts[top]/len(pred),click=title(click)if q['src']==v else '',pixels=len(pred),observed=float((pred>0).mean()),label_recall=counts[k]/len(pred)if k else '',click_ok=int(click==k)if k and q['src']==v else '',majority_ok=int(top==k)if k else '')
      rows.append(row)
      if t=='sam1' and q['src']==v and (sc!='scan24' or idx%5==0):print(sc,q['name'],row['click'],'top',row['top'],'recall',round(row['label_recall']or 0,2))
   write(ROOT/'metrics/semantic9_partial.csv',rows)
 for t in fields:
  valid=[r for r in rows if r['teacher']==t and r['label_recall']!='']
  click=[r['click_ok']for r in valid if r['click_ok']!='']
  print(t,len(valid),len(click),sum(click),np.mean([r['label_recall'] for r in valid]),np.mean([r['majority_ok'] for r in valid]))
if __name__=='__main__':main()
