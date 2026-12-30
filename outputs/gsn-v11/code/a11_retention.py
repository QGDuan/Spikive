"""Per-click paired retention against V10 WZ. Uses only completed projection tables, never training labels.
Run python code/a11_retention.py W11symmetric [other_tag | path/to/p11_<tag>_views.csv ...].
An exact same-seed, same-GT, same-scene join is required. Output scores are percentages or percentage points.
"""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean,median
from math import isfinite
import re,argparse,csv,sys
root=Path(__file__).resolve().parents[1]
MET=root/'metrics'
REF=root.parent/'gsn-v10/metrics'
BASE=REF/'g10_WZ_views.csv'
PP=(0,3,5,10,20)
REL=(80,90,95,97,100)
TOL=1.e-10
TEACHERS=('sam1','sam2','dinov3','radio')
KEY=('scene','direction','idx','click','src','view')
EXTRA=('x','y','source','gt_px','picked','name','size','geometry')
COUNT={'main43':43,'total60':60,'click402':402,'dtu17':17,'dtu36':36,'views761':761,
       'small26':26,'large17':17,'five215':215,'other34':34,'reverse34':34}
def read(path):
 with path.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def save(path,rows):
 tmp=path.with_suffix('.part')
 with tmp.open('w',encoding='utf-8-sig',newline='')as f:
  d=csv.DictWriter(f,list(rows[0]));d.writeheader();d.writerows(rows)
 tmp.replace(path)
def groups(r):
 src=r['view']==r['src']
 assert r['source']==str(src)
 a=r['direction']=='A';center=r['click']=='0';dtu=r['size']=='dtu'
 yield 'views761'
 if src:yield 'click402'
 if src and a and center:yield 'total60'
 if dtu:
  yield 'dtu36'
  if src:yield 'dtu17'
 elif src and a:
  yield 'five215'
  if center:
   yield 'main43'
   yield {'small':'small26','large':'large17'}[r['size']]
 elif a and center:yield 'other34'
 elif src and center:yield 'reverse34'
def index(path):
 old={}
 for r in read(path):
  k=(r['teacher'],*(r[c]for c in KEY))
  assert k not in old and k[0]in TEACHERS,(path,'duplicate/teacher',k)
  iou=float(r['iou']);gt=int(r['gt_px']);fp=int(r['fp']);fn=int(r['fn'])
  assert isfinite(iou) and gt>0 and fp>=0 and 0<=fn<=gt and abs(iou-(gt-fn)/(gt+fp))<1e-12,(path,'iou',k)
  old[k]=r
 return old
def stats(rows):
 p=[r['old_pct']for r in rows];q=[r['new_pct']for r in rows]
 d=[r['delta_pp']for r in rows]
 rel=[100*b/a for a,b in zip(p,q)if a>0]
 scores=dict(n=len(p),old_pct=mean(p),new_pct=mean(q),delta_pp=mean(d),median_delta_pp=median(d),
             median_abs_delta_pp=median(map(abs,d)),mean_abs_delta_pp=mean(map(abs,d)),
             wins=sum(x>TOL for x in d),ties=sum(abs(x)<=TOL for x in d),losses=sum(x<-TOL for x in d),
             old_ge50_n=sum(x>=50 for x in p),new_ge50_n=sum(x>=50 for x in q),
             crossed_below50_n=sum(x>=50 and y<50 for x,y in zip(p,q)),zero_old_n=len(p)-len(rel),
             ratio_of_means_pct=100*sum(q)/sum(p) if sum(p)>0 else '',
             relative_median_pct=median(rel)if rel else '',relative_capped_mean_pct=mean(min(100,r)for r in rel)if rel else '')
 for t in PP:
  for tag,n in [(f'ret{t}',sum(a>=-t-TOL for a in d)),(f'near{t}',sum(abs(a)<=t+TOL for a in d))]:
   scores[tag+'_n']=n;scores[tag+'_pct']=100*n/len(p)
 for t in REL:
  n=sum(r>=t-TOL for r in rel)
  scores[f'rel{t}_n']=n;scores[f'rel{t}_pct']=100*n/len(rel) if rel else ''
 return scores
def paired(tag,path,base):
 new=index(path)
 teachers=tuple(t for t in TEACHERS if any(k[0]==t for k in new))
 assert teachers and set(new)=={k for k in base if k[0]in teachers},(path,'missing or changed projections')
 rows=[];cluster=defaultdict(list)
 for k,b in new.items():
  a=base[k]
  for c in EXTRA:assert a[c]==b[c],(path,k,c,a[c],b[c])
  x,y=100*float(a['iou']),100*float(b['iou'])
  row=dict(tag=tag,teacher=a['teacher'],**{h:a[h]for h in KEY+EXTRA},groups='|'.join(groups(a)),old_pct=x,new_pct=y,delta_pp=y-x,
           relative_pct=100*y/x if x>0 else '',baseline_ids=a['sha256'],new_ids=b['sha256'])
  rows.append(row);cluster[k[1:]].append(row)
 assert len(cluster)==761
 targets={(r['scene'],r['idx'])for r in read(REF/'web10_semantic.csv')}
 assert len(targets)==60 and {(r['scene'],r['idx'])for r in rows if 'total60'in r['groups'].split('|')}==targets
 units=[]
 for points in cluster.values():
  assert len(points)==len(teachers)
  for c in ('x','y','name','groups','gt_px'):assert len({r[c]for r in points})==1
  z=points[0]
  p,q=mean(r['old_pct']for r in points),mean(r['new_pct']for r in points)
  u=dict(tag=tag,**{k:z[k]for k in (*KEY,'x','y','name','size','source','groups')},teachers=len(teachers),
         old_pct=p,new_pct=q,delta_pp=q-p)
  for t in PP:
   u[f'n_ret{t}']=sum(r['delta_pp']>=-t-TOL for r in points)
  units.append(u)
 assert Counter(g for u in units for g in u['groups'].split('|'))==COUNT
 sets=defaultdict(list)
 for r in rows:
  for k in r['groups'].split('|'):
   for sc in ('all',r['scene']):
    for t in ('all',r['teacher']):sets[k,sc,t].append(r)
 for u in units:
  for k in u['groups'].split('|'):
   for sc in ('all',u['scene']):sets[k,sc,'case_mean'].append(u)
 out=[]
 for (group,sc,t),subset in sorted(sets.items()):
  row=dict(baseline='WZ',tag=tag,group=group,scene=sc,teacher=t,models=len(teachers),**stats(subset))
  if sc=='all':assert row['n']==COUNT[group]*(len(teachers)if t=='all'else 1)
  for tol in PP:
   majority=all_ok=''
   if t=='case_mean':
    majority=sum(u[f'n_ret{tol}']>len(teachers)/2 for u in subset)
    all_ok=sum(u[f'n_ret{tol}']==len(teachers)for u in subset)
   row[f'majority_ret{tol}_n']=majority;row[f'unanimous_ret{tol}_n']=all_ok
  out.append(row)
 return out,rows,units
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('tags',nargs='*',default=['W11symmetric'])
 p.add_argument('--out',type=Path,default=MET)
 a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 base=index(BASE);assert len(base)==4*761 and all(r['method']=='WZ'for r in base.values())
 for item in a.tags:
  path=Path(item)
  if not path.is_file():
   path=MET/(item if item.startswith('p11_')and item.endswith('_views.csv')else f'p11_{item}_views.csv')
  m=re.fullmatch('p11_([A-Za-z0-9_-]+)_views[.]csv',path.name)
  if not m:p.error('Supply a decoder tag or p11_<tag>_views.csv')
  tag=m.group(1)
  result=paired(tag,path,base)
  for rows,suffix in zip(result,('','_pairs','_cases')):save(a.out/f'a11_retention_{tag}{suffix}.csv',rows)
  print('tag group models unit n old% new% dpp median_dpp ret0/3/5/10/20% abs_le5% rel90%')
  for r in result[0]:
   if r['scene']=='all'and r['teacher']in ('all','case_mean','sam1')and r['group']in ('main43','total60','click402','dtu17','dtu36'):
    print(tag,r['group'],r['models'],r['teacher'],r['n'],*['%.2f'%r[k]if r[k]!=''else 'NA'for k in ('old_pct','new_pct','delta_pp','median_delta_pp',*[f'ret{t}_pct'for t in PP],'near5_pct','rel90_pct')])
if __name__=='__main__':main()
