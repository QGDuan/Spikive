from pathlib import Path
from collections import defaultdict
import numpy as np,csv,json,sys
ROOT=Path(__file__).resolve().parents[1]
def read(p):
 with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def group(z):
 if z['size']=='dtu':
  yield z['scene']
  if z['scene']=='scan97'and z['view']!='14':yield 'scan97_clean'
 elif z['direction']=='A'and z['source']=='True':
  yield 'five'
  if z['click']=='0':
   yield from ('all',z['size'],z['env'],z['scene'])
   if(z['scene'],z['idx'])==('truck','7'):yield 'plate'
   if(z['scene'],z['idx'])==('bonsai','0'):yield 'handle'
 elif z['click']=='0'and z['direction']=='A':yield 'B'
 elif z['click']=='0'and z['source']=='True':yield 'reverse'
def summary(folder,save=False):
 d=defaultdict(lambda:defaultdict(list));files=sorted(folder.glob('*.csv'))
 for p in files:
  for r in read(p):
   for k in group(r):d[k][r['method']].append(r)
 result=[]
 for k in ['all','small','large','five','B','reverse','in','out','horse','garden','room','truck','bonsai','lounge','plate','handle','scan97','scan97_clean','scan24']:
  if k not in d:continue
  line=[]
  for m,rows in d[k].items():
   r=dict(group=k,method=m,n=len(rows))
   for a in ['iou','precision','recall','coverage']:r[a]=float(np.mean([float(z[a])for z in rows]))
   r['bleed']=sum(int(z['bleed'] or '0')for z in rows)if rows[0]['size']=='dtu'else ''
   r.update(fp=sum(int(z['fp'])for z in rows),fn=sum(int(z['fn'])for z in rows))
   if 'v5'in d[k]:
    delta=np.array([float(z['iou'])-float(y['iou'])for z,y in zip(rows,d[k]['v5'])])
    r.update(wins=int((delta>1e-9).sum()),ties=int((abs(delta)<=1e-9).sum()),losses=int((delta<-1e-9).sum()))
   result.append(r);line.append(f'{r["iou"]*100:.2f}')
  if k=='all':print('group',' '.join(d[k]))
  print(k,*line)
 if save:
  assert len(files)==8 and len(d['all']['v5'])==43
  write(ROOT/'metrics/summary6.csv',result)
 return result
if __name__=='__main__':summary(Path(sys.argv[1])if len(sys.argv)>1 else ROOT/'eval','--save'in sys.argv)
