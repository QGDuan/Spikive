"""Build a single globally selected W14 descendant. Never consume the test clicks here."""
from emit import *
B=D.parent/'spikive-v30/masked'
R=V/'work';meta=V/'metrics'
def link(src,p):
 p.parent.mkdir(parents=True,exist_ok=True)
 assert src.exists()
 if not p.exists():p.symlink_to(src)
 assert p.samefile(src)
def prepare(s,name,config,rule):
 dst=R/name;tag=s+'_sam2'
 ref=R/'fix45'
 data=js(ref/f'ready/{s}.json')
 assert config['base']=='dense'
 source=R/'arc' if name=='adapt' else D/'coverage'
 clock=f'models/time12/{tag}.json';end=f'models/end14/{tag}.json';adj=f'eval/{s}.adj'
 assert (config.get('file')==str(source/adj))==(name=='adapt')
 assert js(source/clock)['w']==config.get('weights',js(B/clock)['w'])
 assert js(source/end)['sphere']==config.get('read14',js(B/end)['sphere'])
 for p,k in [(clock,'time_sha'),(end,'end_sha'),(adj,'adj_sha')]:
    link(source/p,dst/p);data[k]=sha((dst/p).read_bytes())
 if name=='control':assert data['adj_sha']==js(B/f'ready/{s}.json')['adj_sha']
 child=dst/'eval/learn/V30'/tag
 idx=ref/f'eval/learn/srisk8/{tag}.idx';w=Path(config['matrix'])
 assert sha(idx.read_bytes())==js(B/f'ready/{s}.json')['idx']==data['idx']
 link(idx,child.with_suffix('.idx'));link(w,child.with_suffix('.aff'))
 data.update(W=sha(w.read_bytes()),method='V30',rule=rule,ablation=name)
 save(child.with_suffix('.json'),dict(scene=s,method='V30',teacher='sam2',feature=data['feature_sha'],geometry=data['geometry_sha'],idx=data['idx'],W=data['W'],rule=rule))
 save(dst/f'ready/{s}.json',data)
 return {k:data[k]for k in ['W','feature_sha','xyz_sha','idx','adj_sha','time_sha','end_sha','method','rule']}
def seal(rule):
 items={}
 for name in ['adapt','control']:link(B/'ply',R/name/'ply')
 for s in sorted(js(meta/'masked/plan.json')):
  dir=R/'models'/s;options=js(dir/'check.json')
  conf=options[rule];assert conf.get('file') and conf['matrix']
  base=dict(base='dense',matrix=conf['matrix'])
  data=dict(W14={},Fix15=options['Fix15'],SwapF=dict(F='coverage'),Range=dict(adj='stride'),Cover15=options['FixCover'],Dense45=options['FixDense'],V30base=base,V30masked=conf)
  save(dir/'main.json',data)
  items[s]={k:prepare(s,k,data[key],rule)for k,key in [('adapt','V30masked'),('control','V30base')]}
  items[s]['methods']=sha((dir/'main.json').read_bytes())
 manifest=dict(scope='W14 SAM2 / 20 extended / global',rule=rule,items=items,inputs={n:sha((V/n).read_bytes()) for n in ['code/contrast.py','code/pulse.cjs','code/repair.py','code/graph.py','code/seal.py','code/pack.cjs','code/emit.py','code/clock30.py','metrics/check.csv']},worker=sha((Q/'ray/worker29.js').read_bytes()))
 lock=meta/'freeze.json'
 if lock.exists():assert js(lock)==manifest
 else:save(lock,manifest)
 print('Frozen',sha(lock.read_bytes()),rule,len(items))
def pack(task):
 s,name=task
 f=V/'studio/work'/name/'meta'/(s+'.json');ready=R/name/f'ready/{s}.json'
 if f.exists() and js(f)['ready']==sha(ready.read_bytes()):return
 subprocess.run(['node','code/pack.cjs',s,'--name',name,'--fit',R/name],check=True)
 p=js(f);row=js(ready)
 assert (p['W'],p['idx'],p['adj'],p['trainingFeature'])==(row['W'],row['idx'],row['adj_sha'],row['feature_sha'])
if __name__=='__main__':
 if sys.argv[1]=='pack':
  with ProcessPoolExecutor(4)as pool:list(pool.map(pack,[(s,k)for s in js(meta/'freeze.json')['items']for k in ['adapt','control']]))
 else:seal(sys.argv[1])

