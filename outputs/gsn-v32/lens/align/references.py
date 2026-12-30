"""Read JPEG headers only. Do not alter published camera records or official input data."""
from scaled import *
from pathlib import Path
from collections import Counter
from PIL import Image
import json
from fetch import five,S
def update():
 records={}
 for s in five:
  tag='tnt' if s in ('Truck','Train')else'mip'
  prefix=('tandt/'if tag=='tnt'else'')+s.lower()+'/'
  cap=json.loads((S/(tag+'.json')).read_text())
  ref=cap['cameras'][prefix+'sparse/0/cameras.bin']['cameras'][0];W,H=ref['size'];fx,fy,cx,cy=ref['params']
  groups=[]
  for folder in sorted((P.parent/'official'/s).glob('images*')):
   if not folder.is_dir():continue
   headers=Counter();examples={}
   for f in sorted(folder.iterdir()):
    if f.suffix.lower()not in ('.jpg','.jpeg','.png'):continue
    with Image.open(f)as h:headers[h.size]+=1;examples[h.size]=f.name
   for (w,h),n in headers.items():
    groups.append(dict(folder=folder.name,checked=n,example=examples[w,h],size=[w,h],K=[fx*w/W,fy*h/H,cx*w/W,cy*h/H]))
  records[s]=dict(reference_size=ref['size'],reference_K=ref['params'],observed_images=groups)
  print(s,[{'n':g['checked'],'size':g['size']} for g in groups])
 (P/'size_reference.json').write_text(json.dumps(records,indent=1))
if __name__=='__main__':update()
