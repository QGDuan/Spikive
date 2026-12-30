"""Direct new predictions. Source hits are locked by preflight.py. No target image, metric, target mask or parent."""
from inputs import *
def execute(s,official):
 z=selected(s);tag=z['tag'];n=z['n'];q=z['queries'];seeds=[x['hit']for x in q if x['hit']>=0];f=K/f'ready/{tag}.json'
 m=read(f);assert m['scene']==tag and m['teacher']=='sam2'and m['n']==n and m['geometry_sha']==z['geometry']
 folder=K/'ply'/tag
 j,raw=data(folder);assert j['ply_sha']==m['ply_sha']and j['feature_sha']==m['feature_sha']and j['geometry_sha']==m['geometry_sha']
 a=K/f'eval/learn/srisk8/{tag}_sam2'
 for k,p in [('adj_sha',K/f'eval/{tag}.adj'),('time_sha',K/f'models/time12/{tag}_sam2.json'),('end_sha',K/f'models/end14/{tag}_sam2.json'),('idx',a.with_suffix('.idx')),('W',a.with_suffix('.aff'))]:assert m[k]==hd(p)
 hits=node(V/'code/pixel.cjs',HERE/'frozen',s,folder,'new')
 assert [x[0]for x in hits]==[x['hit']for x in q]
 reader=HERE.parent/'judge/decode35.cjs'if official else HERE/'independent.cjs'
 r=node(reader,tag,input=seeds);assert r['n']==n and r['scene']==tag and len(r['results'])==len(seeds)
 valid=iter(r['results']);result={};events=[]
 for row in q:
  v=row['hit'];i=row['q'];x=np.zeros(n,'u1')
  if v>=0:
   a=next(valid);assert a['seed']==v
   ids=np.asarray(a['ids'],dtype='<u4')
   assert ids[0]==v and ids.max()<n and len(np.unique(ids))==len(ids)
   assert sha(ids)==a['sha'];x[ids]=1
  else:
   ids=np.array([],dtype='<u4');a=dict(ms=0)
  y=np.packbits(x);result[f'W14_{i}']=y
  events.append(dict(q=i,hit=v,seed=v,forced=False,selected=len(ids),members=sha(y),order=sha(ids),ms=a['ms'],events=a.get('events'),waves=a.get('waves')))
 dst=T/('direct'if official else 'independent')/s
 path=dst/'masks.npz';savez(path,**result)
 out=HERE/('direct'if official else 'independent')/(s+'.json')
 proof=dict(source_input=hd(HERE/f'inputs/{s}.json'),reader_sha=hd(reader),reader=str(reader),tag=tag,pred=hd(path),ready=hd(f),ply=m['ply_sha'],feature=m['feature_sha'],geometry=m['geometry_sha'],events=events)
 if official:
  b=read(HERE/f'independent/{s}.json')
  proof['same_as_independent']=sum(u['order']==v['order']for u,v in zip(events,b['events']))
 save(out,proof)
 print(s,'official'if official else'independent',len(q),'ordered matches',proof.get('same_as_independent'),'counts',[e['selected']for e in events],flush=True)
if __name__=='__main__':
 for s in [k for k in names if k in sys.argv]or list(names):
  while not (K/f'ready/d_{s}.json').is_file():time.sleep(3)
  for official in (False,True):
   d='direct'if official else'independent'
   if not(HERE/d/f'{s}.json').is_file()and(not official or (HERE.parent/'judge/decode35.cjs').is_file()):execute(s,official)
