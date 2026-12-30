"""Replay two sealed SAM2 3-D fields only. No images, prompts, reference masks or scores."""
import os,sys,hashlib,json,time,csv,platform,subprocess,tempfile,argparse
from pathlib import Path
if not __debug__: raise RuntimeError("Assertions are mandatory for the audit")
sys.dont_write_bytecode=True
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
B=Path(__file__).resolve().parents[1];L=B.parent;O=L.parent
X=O/'gsn-v25';N=O/'gsn-v26';H=N/'radius_fresh'
HIST=H/'metrics/predictions.json'
SCENES='horse truck garden bonsai room lounge scan24 scan97'.split()
ARMS=('F25','Radius')
os.environ['SPIKIVE_ARCHIVE']=str(O)
def hd(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for piece in iter(lambda:f.read(1048576),b''):h.update(piece)
 return h.hexdigest()
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,obj):
 assert B in p.resolve().parents
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
 tmp.replace(p)
def pinned_files(root,plan,names,seen):
 m=read(root/plan)['sha']
 for k in names:
  p=root/k
  actual=hd(p)
  assert actual==m[k],(k,actual,m[k])
  seen[str(p.relative_to(O))]=actual
def check_src():
 seen={}
 pinned_files(X,'metrics/plan.json',['code/forward.cjs','code/paths.py','code/run.py','ref24/code/core.cjs'],seen)
 pinned_files(N,'raw/plan.json',['raw/code/{0}.py'.format(x) for x in ['base','direct']],seen)
 pinned_files(N,'radius/plan.json',['radius/code/'+i for i in ('fit_radius.py','radial_base.py','run.py','step.cpp')]+['radius/work/step.so'],seen)
 return seen
def init():
 global paths,rr
 sys.path[:0]=[str(N/'radius/code'),str(X/'code')]
 import paths
 import run as rr
 assert paths.R==X and paths.PLY==O/'gsn-v14/ply' and rr.Y==N/'radius'
 assert 'torch' not in sys.modules
def hwm():
 return int(Path('/proc/self/status').read_text().split('VmHWM:')[1].split()[0])
def f25(s,seeds,td):
 k=s+'_sam2';x,f,_,meta=paths.inputs(s,'sam2');n=len(x)
 a=X/'models/native';o=X/'models/own';src={}
 files=[f'models/native/adj/sam2/{s}.adj',f'models/native/time12/{k}.json',f'models/native/end14/{k}.json',
        f'models/own/{k}.json',f'models/own/{k}.npz',f'models/receiver/{k}.json']
 pinned_files(X,'metrics/plan.json',files,src)
 g=np.fromfile(a/f'adj/sam2/{s}.adj','<u4').reshape(n,12)
 gate=read(a/f'time12/{k}.json');end=read(a/f'end14/{k}.json')
 model=read(o/f'{k}.json');receiver=read(X/f'models/receiver/{k}.json')
 with np.load(o/f'{k}.npz',allow_pickle=False) as z:
  c,W=z['codes'],z['F25']
 assert c.dtype==np.uint16 and W.dtype==np.uint8 and len(c)==n
 arrays=dict(xyz=x,f=f,adj=g,codes=c,W=W)
 hashes={key:sha(v) for key,v in arrays.items()}
 assert hashes['xyz']==model['xyz']==gate['xyz_sha']
 assert hashes['f']==gate['feature_sha']==end['feature']==model['feature']==receiver['feature']
 assert hashes['adj']==gate['adj_sha']==end['adj']==model['adj']
 assert hashes['codes']==model['codes']==receiver['codes'] and hashes['W']==model['F25']==receiver['W']
 core=X/'ref24/code/core.cjs'
 req=dict(scene=s,teacher='sam2',method='F25',seeds=seeds,check=False,reference=None,core=str(core),core_sha=hd(core),sha=hashes,w=receiver['w'],end=end['sphere'])
 write(td/'req.json',req)
 for key,v in arrays.items():v.tofile(td/key)
 subprocess.run(['node',str(B/'code/f25.cjs'),str(td),str(X/'code/forward.cjs')],check=True)
 out=read(td/'timing.json')
 assert n==out['n'] and out['release']==hd(X/'code/forward.cjs')
 out.update(sources=src,arrays=hashes,feature_dim=f.shape[1],geometry=meta['geometry_sha'],xyz=hashes['xyz'])
 ids=[np.fromfile(td/f'ids{i}','<i4') for i in range(len(seeds))]
 hit=[np.fromfile(td/f'touch{i}','u1') for i in range(len(seeds))]
 return out,ids,hit
def radius(s,seeds):
 k=s+'_sam2';src={}
 rec=read(N/f'radius/models/{k}_Radius.json')
 assert (rec['scene'],rec['teacher'],rec['channels'])==(s,'sam2',256)
 pinned_files(N,'radius/plan.json',[f'radius/models/{k}_Radius.{ext}' for ext in ('json','npz')],src)
 names=[f'raw/graph/{k}.npz',f'raw/optics/map/{k}.npz']
 assert len(rec['tokens'])==15
 names += [f'raw/tokens/sam2/{s}_{view}.{ext}' for view in rec['tokens'] for ext in ('json','npy')]
 pinned_files(N,'raw/plan.json',names,src)
 tokens=[read(N/f'raw/tokens/sam2/{s}_{view}.json') for view in rec['tokens']]
 for tok in tokens:
  assert tok['train'] and tok['teacher']=='sam2' and tok['feature_postprocess']=='none'
  for key in ['model','tap','checkpoint_sha256']:assert tok[key]==tokens[0][key]
 record=rr.loaded(s,'sam2');net=rr.Field(record,'Radius')
 data=record[1];raw,obs,valid,best,g=data
 try:
  par=net.par
  assert par[3]>0 and 0<par[6]<1
  assert sha(net.refs[-2][:,:3])==rec['coordinate_sha']
  assert ((g>=0)&(g<net.n)).all()
  syn=net.refs[-3]
  assert not (syn[valid==0]>0).any()
  out=dict(n=net.n,raw=[],expected=[],load_ms=record[3],build_ms=net.build_ms,prepared_kib=hwm(),sources=src,engine='step.so',
     feature_dim=raw.shape[1],weights=par,xyz=rec['coordinate_sha'],encoder=tokens[0]['model'],tap=tokens[0]['tap'],
     checkpoint=tokens[0]['checkpoint_sha256'],valid=int(np.count_nonzero(valid)),positive_edges=int((syn>0).sum()),
     n_no_incoming=int((syn.sum(1)==0).sum()),compile_fd_max=rec['fd'])
  ids=[];hit=[]
  for rd in range(-3,7):
   for j in range(len(seeds)):
    q=(j+rd+3)%len(seeds);seed=seeds[q]
    c0=time.process_time_ns();t0=time.perf_counter_ns()
    z=net.click(seed,bound=True,diagnostics=False)
    wall=time.perf_counter_ns()-t0;cpu=time.process_time_ns()-c0
    out['raw'].append(dict(q=q,round=rd,ms=z.pop('ms'),cpu_ms=cpu/1e6,wall_ms=wall/1e6))
    y=net.ids[:z['n']];z.update(terminal=0,ids=sha(y))
    if rd==-3:out['expected'].append(z)
    else:assert out['expected'][q]==z,(s,rd,q)
  # Export the auxiliary bitset separately. No diagnostic copy is charged to the timing path.
  for q,seed in enumerate(seeds):
   z=net.click(seed,bound=True,diagnostics=True)
   ids.append(z.pop('ids'));hit.append(z.pop('touch'));z.pop('ms')
   z.update(terminal=0,ids=sha(ids[-1]))
   assert z==out['expected'][q]
  out['peak_kib']=hwm()
  return out,ids,hit
 finally:net.close()
def pack(n,ids):
 marks=np.zeros(n,'u1');marks[ids]=1
 assert marks.sum()==len(ids)
 return np.packbits(marks,bitorder='big')
def bundle(s,arm,seeds,out,ids,hit):
 m=len(seeds);n=out['n'];expected=out['expected']
 assert len(ids)==len(hit)==len(expected)==m
 assert len(out['raw'])==10*m
 cols={k:np.array([z[k] for z in expected],'i4') for k in ['same','cross','terminal']}
 fire=[];member=[];medians=[]
 for q,seed in enumerate(seeds):
  z=expected[q];x=ids[q];touch=hit[q]
  assert z['seed']==seed and -1<=seed<n
  assert x.dtype==np.int32 and x.ndim==1 and sha(x)==z['ids']
  assert touch.dtype==np.uint8 and touch.shape==((n+7)//8,)
  assert len(x)==(seed>=0)+z['same']+z['cross']+z['terminal']
  assert z['terminal']>=0 and z['same']>=0 and z['cross']>=0
  assert (not len(x) and seed<0) or (seed>=0 and x[0]==seed and x.min()>=0 and x.max()<n)
  assert np.unpackbits(touch).sum()==z['touched'] and not np.unpackbits(touch)[n:].any()
  y=x[:len(x)-z['terminal']]
  member.append(pack(n,x));fire.append(pack(n,y))
  assert not (member[-1]&~touch).any()
  assert not (fire[-1]&~member[-1]).any()
  timings=[v for v in out['raw'] if v['q']==q and v['round']>=0]
  assert [t['round'] for t in timings]==list(range(7))
  md={k:float(np.median([t[k] for t in timings])) for k in ('ms','cpu_ms','wall_ms')}
  assert all(np.isfinite(v) and v>=0 for v in md.values())
  z['median']=md
  medians.append(md['ms'])
 out.update(scene=s,teacher='sam2',arm=arm,seed_sha=sha(np.array(seeds,'i4')))
 arrays=dict(ids=np.concatenate(ids),offsets=np.cumsum([0]+list(map(len,ids)),dtype='i8'),seeds=np.array(seeds,'i4'),
     ms=np.asarray(medians,'f8'),touched_bits=np.stack(hit),fired_bits=np.stack(fire),relay_bits=np.stack(fire),member_bits=np.stack(member),**cols)
 out['array_sha']={k:sha(v) for k,v in arrays.items()}
 return arrays
def prior(s):
 source={}
 names=[f'predictions/{s}_sam2_{arm}.npz' for arm in ARMS]
 pinned_files(H,'metrics/predictions.json',names,source)
 with np.load(H/names[0]) as a,np.load(H/names[1]) as b:
  assert np.array_equal(a['seeds'],b['seeds'])
  return a['seeds'].tolist()
def verify_old(s,arm,arrays):
 p=H/f'predictions/{s}_sam2_{arm}.npz'
 with np.load(p,allow_pickle=False) as old:
  assert set(old)==set(arrays)-{'relay_bits','member_bits'}
  for k in old:
   assert old[k].dtype==arrays[k].dtype and old[k].shape==arrays[k].shape
   if k!='ms':assert np.array_equal(old[k],arrays[k]),(s,arm,k)
 return dict(target=str(p.relative_to(O)),sha=hd(p),identical=sorted(set(arrays)-{'relay_bits','member_bits','ms'}))
def load_seeds(lock):
 path=L/'judge/seeds.csv'
 assert lock and len(lock)==64 and hd(path)==lock,'must pass --lock <SHA256 of approved V27 seeds.csv>'
 with path.open(encoding='utf-8-sig') as stream:
  table=[(r['scene'],r['teacher'],int(r['q']),int(r['seed'])) for r in csv.DictReader(stream)]
 assert {v[0] for v in table}==set(SCENES) and {v[1] for v in table}=={'sam2'}
 ans={}
 for s in SCENES:
  rows=sorted((q,seed) for scene,teacher,q,seed in table if scene==s)
  assert rows and [q for q,k in rows]==list(range(len(rows)))
  ans[s]=[k for q,k in rows]
 assert hd(path)==lock
 return ans
def main():
 p=argparse.ArgumentParser()
 p.add_argument('batch',choices=['selfcheck','official']);p.add_argument('--lock');p.add_argument('--core',type=int,default=7)
 args=p.parse_args()
 os.sched_setaffinity(0,{args.core});assert os.sched_getaffinity(0)=={args.core}
 md=B/'metrics'/args.batch
 outdir=B/'predictions';md.mkdir(exist_ok=True,parents=True)
 old=args.batch=='selfcheck'
 if old:assert args.lock is None
 else:
  assert not list(outdir.glob('*.npz')),'refusing overwrite'
  assert read(B/'metrics/selfcheck/summary.json')['matched_archives']==16
 src=check_src();init()
 path=Path(f'/sys/devices/system/cpu/cpu{args.core}/topology/thread_siblings_list')
 pre=dict(batch=args.batch,seed_lock=args.lock,runtime=sys.version,system=platform.platform(),affinity=list(os.sched_getaffinity(0)),
          siblings=path.read_text().strip(),processor=next(a.split(':',1)[1].strip() for a in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in a),
          source=src,local={p.name:hd(p) for p in [B/'code/replay.py',B/'code/f25.cjs']},warm=3,measured=7,
          old_prediction_manifest=hd(HIST) if old else None,started_epoch=time.time())
 write(md/'environment.json',pre)
 seed_by_scene={s:prior(s) for s in SCENES} if old else load_seeds(args.lock)
 stats=[];files={};logs={}
 for i,s in enumerate(SCENES):
  seeds=seed_by_scene[s];pairs=[]
  for arm in ARMS[::1 if i%2==0 else -1]:
   t0=time.perf_counter()
   with tempfile.TemporaryDirectory(dir=B/'work') as d:
    out,ids,hit=f25(s,seeds,Path(d)) if arm=='F25' else radius(s,seeds)
   data=bundle(s,arm,seeds,out,ids,hit)
   out['elapsed_s']=time.perf_counter()-t0
   name=f'{s}_sam2_{arm}';pairs.append((out['n'],out['xyz'],out['seed_sha']))
   if old:out['old_check']=verify_old(s,arm,data)
   else:
    p=outdir/(name+'.npz');tmp=p.with_suffix('.part')
    assert not p.exists() and hd(L/'judge/seeds.csv')==args.lock
    with tmp.open('xb') as stream:np.savez_compressed(stream,**data)
    with np.load(tmp) as check:
     assert set(check)==set(data) and all(np.array_equal(check[k],data[k]) for k in check)
    tmp.replace(p);out['prediction_sha']=hd(p);files[str(p.relative_to(B))]=out['prediction_sha']
   log=md/(name+'.json');write(log,out);logs[str(log.relative_to(B))]=hd(log)
   for q,z in enumerate(out['expected']):
    stats.append({**{k:z[k]for k in ('seed','same','cross','terminal','touched','events','waves')},**z['median'], 'scene':s,'arm':arm,'q':q,
      'selected':int(data['offsets'][q+1]-data['offsets'][q]),'fired':int(z['same']+z['cross']+(z['seed']>=0))})
   print(args.batch,name,len(seeds),f"{out['elapsed_s']:.2f}s",flush=True)
  assert pairs[0]==pairs[1],(s,pairs)
 summary=dict(batch=args.batch,matched_archives=len(logs) if old else 0,seed_sha=args.lock,clicks=sum(map(len,seed_by_scene.values())),
      by_scene={s:len(v) for s,v in seed_by_scene.items()},archives=files,logs=logs,by_arm={})
 for arm in ARMS:
  rows=[z for z in stats if z['arm']==arm]
  times={k:np.percentile([z[k] for z in rows],[50,95,100]).tolist() for k in ('ms','cpu_ms','wall_ms')}
  summary['by_arm'][arm]=dict(p50_p95_max=times,**{k:sum(z[k] for z in rows) for k in ('same','cross','terminal','touched','events','selected','fired')})
 with (md/'clicks.csv').open('w',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
 if not old:assert hd(L/'judge/seeds.csv')==args.lock
 assert pre['local']=={p.name:hd(p) for p in [B/'code/replay.py',B/'code/f25.cjs']}
 write(md/'summary.json',summary);print(json.dumps(summary['by_arm']),flush=True)
if __name__=='__main__':main()
