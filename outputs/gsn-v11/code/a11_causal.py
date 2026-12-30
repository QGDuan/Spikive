"""SAM1-only paired ablation of the previous public release.
Keep source geometry, all other-teacher data and previous releases read-only.
Run source code/a11_env.sh && "$py" -Bu code/a11_causal.py [scene...].
"""
from pathlib import Path
import os,sys,tempfile,shutil,json,gc,csv,zipfile,zstandard as zstd
import numpy as np
import base8 as B
TMP=Path(os.environ['S11'])
assert B.TMP==TMP
# The inherited g10 module asserts a literal V10 path at import. Redirect its
# runtime caches immediately. No code for inference or its weights changes.
B.TMP=Path('/dev/shm/gsn10/general')
import g10_common as v
B.TMP=v.TMP=TMP
def readonly_proof(sc,which,row):
 assert row==json.loads((v.W/f'proof/{sc}_{which}.json').read_text())
v.proof=readonly_proof
import g10_eval as G,g10_click as C,g10_geometry as D
from g10_eval import ev,stat8,audit,sha,g,torch,E
ev.TMP=TMP/'tmp'
root=Path(__file__).resolve().parents[1]
N=root.parent/'gsn-v9'
dest=root/'metrics'
os.environ['GSN10_SOURCE']='safe'
TEACHER='sam1'
def native(sc):
 meta=json.loads((v.H/f'ply/{sc}/sam1.json').read_text())
 f=v.H/'ply'/meta['path']
 a=np.memmap(f,'<f4',mode='r',offset=meta['header'],shape=(meta['n'],110))
 assert sha(a[:,:61])==meta['geometry_sha'] and sha(a[:,61:93])==meta['feature_sha']
 return a,meta
def geometry(sc,t):
 assert t=='sam1'
 a,m=native(sc)
 return a,dict(geometry=m['geometry_sha'])
D.geometry=geometry
def old(sc):
 raw=(E.STORE/sc/'fixed.zst').read_bytes()
 with zipfile.ZipFile(E.V5/f'checkpoints/relief/{sc}.zip')as z:assert raw==z.read('feature.zst')
 a=np.frombuffer(zstd.ZstdDecompressor().decompress(raw),'<f4').reshape(-1,49)[:,:32].copy()
 assert sha(a)==E.receipt(sc,'rgb')['feature_sha256'] and np.all(np.linalg.norm(a,axis=1)>0)
 return a
def bank8(sc):
 rec=E.receipt(sc,'sam1')
 n=rec['n']
 f=E.unshuffle(zstd.ZstdDecompressor().decompress(E.read_part(E.STORE/sc,rec,'sam1.zst'),max_output_size=44*n*4),n,44)[:,12:].copy()
 assert sha(f)==rec['feature_sha256']
 return f
def head9(sc):
 group=v.ENV[sc];base=N/f'models/general9/fixed/sam1/{group}'
 out=[]
 for k in ('stop','reliability'):
  m=json.loads((base/f'{k}.json').read_text());a=np.fromfile(base/f'{k}.bin','<f4')
  assert m['teacher']=='sam1' and set(m['train'])==set(v.SC)-set(v.GROUPS[group])
  assert a.size==417 and sha(a)==m['sha256']
  out.append(a)
 return np.concatenate(out)
def seqcheck(seq,path,seeds):
 with np.load(path)as f:
  assert np.array_equal(f['seeds'],seeds)
  assert np.array_equal(np.concatenate(seq),f['ids'])
  assert np.array_equal(np.r_[0,np.cumsum(list(map(len,seq)))],f['offsets'])
def labels(sc):
 t='sam1'
 a,m=native(sc);n=len(a)
 f10=np.ascontiguousarray(a[:,61:93]);del a
 f8=bank8(sc)
 f5=old(sc);f5=(f5/np.linalg.norm(f5,axis=1,keepdims=True)).astype('<f4')
 seeds10=np.load(v.ROOT/f'ids/{sc}_sam1_Z.npz')['seeds']
 seeds9=np.load(N/f'general9/ids/{sc}_sam1_I.npz')['seeds']
 proof=json.loads((v.W/f'proof/{sc}_sam1_release.json').read_text())
 assert sha(seeds10)==proof['seed_sha'] and proof['fields']==sha(f10)
 assert np.array_equal(seeds9,np.load(N/f'general9/ids/{sc}_sam1_WI.npz')['seeds'])
 stop9=head9(sc);stop10=C.model('local',t,sc,False)
 assert sha(stop10)==proof['decoder']
 seqs={};ids={};tags=[]
 def execute(z,tag,f,weights,seeds,consensus=False):
  z.prompts=None;B.data.rebind(z,f)
  z.f.f.flags.writeable=False;z.frozen_sha=sha(f)
  z.prompts=C.Calibrated(z,'CA') if consensus else C.fast8.Anchor(z,C.neutral(),True)
  z.params['joint']=weights;C.evidence.bind(z)
  seq=[z.clicks([int(i)],'joint',1,mode=13)[0]for i in seeds]
  assert z.frozen_sha==sha(f) and not z.prompts.retries
  Q=[dict(q,seed=int(i))for q,i in zip(ev.tasks(sc),seeds)]
  seqs.update(ev.checked_predictions({tag:seq},Q,n));ids[tag]=seeds
  print(sc,tag,len(seq),sum(map(len,seq)),flush=True)
  tags.append(dict(scene=sc,method=tag,geometry=m['geometry_sha'],feature=sha(f),stop=sha(weights),graph=sha(z.p.remote),dictionary=sha(z.p.buf),surface=sha(z.surface),policy=sha(z.p.model),calibration='CA'if consensus else'base',seeds=sha(seeds),picked=len(seeds),changed=int((seeds9!=seeds10).sum()),result=sha(np.concatenate(seq))))
  return seq
 k=B.j.Decoder(sc,training=True,threads=2)
 q=execute(k,'P9',f8,stop9,seeds9)
 seqcheck(q,N/f'general9/ids/{sc}_sam1_I.npz',seeds9)
 execute(k,'S9',f8,stop9,seeds10)
 execute(k,'F9',f10,stop9,seeds10)
 k.prompts=None;del k;gc.collect()
 kind=C.restore(sc,t)
 z=C.load(sc,t,kind)
 assert kind=='local'and all(proof[h]==j for h,j in z.meta.items())
 graph,_,relay=C.variants(sc,z,amplitude=False)
 assert sha(relay)==proof['deployed_graph']
 C.set_graph(z,graph,relay)
 execute(z,'Graph',f10,stop9,seeds10)
 q=execute(z,'Gate',f10,stop10,seeds10)
 seqcheck(q,v.ROOT/f'ids/{sc}_sam1_U.npz',seeds10)
 q=execute(z,'CA',f10,stop10,seeds10,True)
 seqcheck(q,v.ROOT/f'ids/{sc}_sam1_Z.npz',seeds10)
 execute(z,'CA8',f8,stop10,seeds10,True)
 execute(z,'CA5',f5,stop10,seeds10,True)
 z.prompts=None;del z;gc.collect()
 assert all((TMP/'net'/sc/f).exists()for f in ['geo.npz','sam1.npz'])
 for f in ['geo.npz','sam1.npz']:(TMP/'net'/sc/f).unlink()
 return seqs,ids,tags
def predict(sc):
 seqs,ids,tags=labels(sc)
 data={}
 for k,x in seqs.items():
  data[k+'_seq']=np.concatenate(x)
  data[k+'_ix']=np.r_[0,np.cumsum(list(map(len,x)))]
  data[k+'_s']=ids[k]
 np.savez(TMP/(sc+'.npz'),**data)
 (TMP/(sc+'.json')).write_text(json.dumps(tags))
def measure(sc,S):
 seqs={};ids={}
 tags=json.loads((TMP/(sc+'.json')).read_text())
 with np.load(TMP/(sc+'.npz'))as data:
  for tag in tags:
   k=tag['method'];seq=data[k+'_seq'];ix=data[k+'_ix']
   seqs[k]=[seq[i:j]for i,j in zip(ix,ix[1:])]
   ids[k]=data[k+'_s'];assert sha(seq)==tag['result']and sha(ids[k])==tag['seeds']
 with tempfile.TemporaryDirectory()as td:
  folder=Path(td)
  qs=ev.tasks(sc);meta=ev._prepare(sc,folder,qs)
  R=S.Renderer(folder);n=len(R.rgb)
  import non_diff_mechanism
  assert n==meta['n'] and str(S.RUN/'corrected') in non_diff_mechanism._C.__file__
  truth=list(S.ground_truth(S.RUN/'scenes'/sc,R))
  a,m=native(sc)
  R.m._opacity.copy_(torch.from_numpy(a[:,54:55].copy()))
  g.install(R.m,dict(xyz=a[:,:3].copy(),scale=a[:,55:57].copy(),quat=a[:,57:61].copy(),dc=a[:,6:9].copy().reshape(-1,1,3)))
  check=json.loads((v.W/f'proof/{sc}_safe_sam1_alpha.json').read_text())
  assert check['geometry']==m['geometry_sha']
  scores,_=G.project(R,truth,qs,seqs,{int(i):h for i,h in check['views'].items()})
  prior=audit.reference(sc);ref={audit.key(r):r for r in ev.read_csv(v.MET/'g10_Z_views.csv')if r['teacher']=='sam1' and r['scene']==sc}
  rows=[]
  for (tag,i,view),raw in scores.items():
   q=qs[i];k=audit.key(dict(q,view=view));r=prior[k];x=seqs[tag][i]
   row=dict(method=tag,**q,environment=v.ENV[sc],view=view,name=r['name'],size=r['size'],source=view==q['src'],picked=ids[tag][i],n=len(x),sha256=sha(x),**raw)
   if tag=='CA':assert all(str(row[k])==ref[audit.key(row)][k]for k in ('sha256','picked','n','px','gt_px','fp','fn','bleed','coverage','iou'))
   rows.append(row)
  assert len(rows)==len(prior)*len(seqs)
  print(sc,'projected',len(rows),flush=True)
  return rows,tags
def run():
 if sys.argv[1]=='predict':
  for sc in sys.argv[2:]or v.SC:predict(sc)
 elif sys.argv[1]=='measure':
  S=ev._runtime()
  torch.cuda.set_per_process_memory_fraction(1900*2**20/torch.cuda.get_device_properties(0).total_memory)
  rows=[];meta=[]
  with torch.no_grad():
   for sc in sys.argv[2:]or v.SC:
    rs,files=measure(sc,S);rows+=rs;meta+=files
    gc.collect();torch.cuda.empty_cache()
  print('allocated / reserved MiB',torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
  if not sys.argv[2:]:
   assert len(rows)==761*8
   audit.save_csv(dest/'a11_control_views.csv',rows)
   audit.save_csv(dest/'a11_control_check.csv',meta)
if __name__=='__main__':run()
