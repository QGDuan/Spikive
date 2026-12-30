"""SAM2-only highest-quality targets on the W14 training cameras and actual physical addresses."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import sys,hashlib,os,inspect,time,json,csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;N=here.parent;O=N.parent;D=Path((_sp_data))
M=O/'spikive-v33m/labels';original=D/'spikive-v33m/labels';out=D/'spikive-0/with-mask'
def deny(ev,args):
 if ev=='open' and isinstance(args[0],str):
  p=str(Path(args[0]).absolute())
  if any(k in p for k in ['/judge/','/timejudge/','/references/','/new-seeds.json','/held/','/evaluation/','/predictions/','/stim/','/eval/learn/','/learn/','/models/','/boot12.js','/boot33.js']) and 'site-packages' not in p and '.cache' not in p:raise PermissionError(p)
sys.addaudithook(deny)
def read(p):return json.loads(p.read_bytes())
def hd(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for block in iter(lambda:f.read(2097152),b''):h.update(block)
 return h.hexdigest()
def save(p,obj):
 t=p.with_suffix('.jsontmp');t.write_text(json.dumps(obj,indent=1,ensure_ascii=False));t.replace(p)
def npz(p,**kw):
 t=p.with_suffix('.tmp.npz')
 with t.open('wb')as f:np.savez(f,**kw)
 t.replace(p)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def source(s):
 cfg=read(N/f'inputs/{s}.json')
 seeds=np.asarray(cfg['anchors'],dtype=np.int32)
 assert len(seeds)==len(set(seeds))==32 and (seeds>=0).all() and (seeds<cfg['n']).all()
 plan=read(M/'plan.json')['scenes'][s]
 r=D/('gsn-v35/fit'if s.startswith('d_')else'gsn-v34/full14')/f'eval/rays/{s}.npz'
 assert hd(r)==cfg['rays']
 with np.load(r,allow_pickle=False)as z:
  assert list(z['views'])==[c['view']for c in plan]==[c['view']for c in cfg['cameras']]
  assert [c['size'] for c in plan]==[c['size']for c in cfg['cameras']]
  xy=z['xy'];peaks=z['peak']
 assert np.isfinite(peaks).all() and peaks.min()>=0 and peaks.shape==(15,cfg['n'])
 return cfg,seeds,plan,xy,peaks>0
def work(s,pred=None):
 start=time.monotonic();b=out/s;path=b/'target.npz';jsonfile=b/'target.json';extra=s.startswith('d_')
 cfg,seeds,plan,xy,valid=source(s);n=cfg['n']
 sampled=np.asarray([p['allow']for p in plan])
 if jsonfile.is_file():
  old=read(jsonfile)
  assert hd(path)==old['sha'] and old['rays']==cfg['rays'] and old['input']==hd(N/f'inputs/{s}.json')
  return
 prior=read(M/f'{s}.json');assert prior['plan']==hd(M/'plan.json')
 assert [c['view'] for c in prior['photos']]==[c['view'] for c in plan if c['allow']]
 nf=0;calls=0;info={};log=[]
 if extra:
  assert cfg['rays']==prior['address']
  p=original/f'{s}.npz'
  assert hd(p)==prior['labels']
  with np.load(p,allow_pickle=False) as z:
   assert np.array_equal(z['seeds'],seeds) and list(z['views'])==[c['view']for c in plan]
   yes=z['yes'][:,3,:].copy();den=z['den']
  calls=prior['prompts'];nf=len(prior['photos']);info=dict(source=prior['labels'],MiB=0)
 else:
  import cv2,torch as t
  cv2.setNumThreads(1);t.cuda.reset_peak_memory_stats()
  y=t.zeros((32,n),dtype=t.uint8,device='cuda');d=t.zeros_like(y)
  predmod=hd(inspect.getfile(type(pred)));assert prior['predictor']==predmod
  for k,c in enumerate(plan):
   if not c['allow']:continue
   v=c['view'];w,h=c['size'];nf+=1
   rgb=cv2.cvtColor(cv2.imread(c['source']),cv2.COLOR_BGR2RGB)
   assert sha(rgb)==c['rgb'] and rgb.shape==(h,w,3)
   ok=valid[k];pos=np.flatnonzero(ok[seeds]);assert (xy[k,ok]<[w,h]).all()
   pix=t.as_tensor((xy[k,:,1].astype('i8')*w+xy[k,:,0]).clip(0,h*w-1),device='cuda');vis=t.as_tensor(ok,device='cuda')
   matrix=[];tokens=[]
   if len(pos):pred.set_image(rgb)
   for j,i in enumerate(pos.tolist()):
    seed=int(seeds[i]);u,r=map(int,xy[k,seed]);coords=np.array([[u,r]],'f4');labels=np.ones(1,'i4')
    m0,xx,ll,z=pred._prep_prompts(coords,labels,None,None,True)
    seg,score,lo=pred._predict(xx,ll,z,m0,True,False);q=score[0].cpu().numpy()
    assert seg.shape==(1,3,h,w) and seg.dtype==t.bool and np.isfinite(q).all() and t.isfinite(lo).all()
    if j==0:
     ref,rs,_=pred.predict(point_coords=coords,point_labels=labels,multimask_output=True,normalize_coords=True)
     assert np.array_equal(seg[0].cpu().numpy(),ref) and np.array_equal(q,rs)
    top=int(q.argmax());m=seg[0,top];a=m.reshape(-1)[pix]&vis;y[i]+=a.byte();d[i]+=vis.byte()
    bits=np.packbits(m.cpu().numpy().reshape(-1))
    matrix.append(bits);tokens.append(top)
    log.append(dict(view=v,slot=k,source_index=i,seed=seed,x=u,y=r,winner=top,s0=float(q[0]),s1=float(q[1]),s2=float(q[2]),hit=int(m[r,u]),packed=sha(bits)))
   if len(pos):pred.reset_predictor()
   calls+=len(pos)
   folder=b/'aligned';folder.mkdir(exist_ok=True)
   npz(folder/f'{v}.npz',rows=pos,size=np.array([w,h]),token=np.asarray(tokens,dtype='i1'),masks=np.asarray(matrix,dtype='u1'))
  yes=y.cpu().numpy();den=d.cpu().numpy()
  with (b/'aligned.csv').open('w')as f:
   wr=csv.DictWriter(f,fieldnames=log[0]);wr.writeheader();wr.writerows(log)
  info=dict(predictor=predmod,MiB=t.cuda.max_memory_reserved()//2**20,ledger=hd(b/'aligned.csv'))
 assert yes.shape==den.shape==(32,n) and yes.dtype==den.dtype==np.uint8
 assert (yes<=den).all() and calls==int(valid[sampled][:,seeds].sum())
 assert np.array_equal(valid[sampled][:,seeds].astype('u1').T@valid[sampled].astype('u1'),den)
 npz(path,yes=yes,den=den,seeds=seeds)
 record=dict(scene=s,n=n,sha=hd(path),prompts=calls,calls=calls,new_calls=0 if extra else calls,frames=nf,weights=prior['weights'],plan=prior['plan'],rays=cfg['rays'],input=hd(N/f'inputs/{s}.json'),seeds=sha(seeds),valid=int((den>0).sum()),blind_seeds=int((den.max(1)==0).sum()),hits=int(yes[np.arange(32),seeds].sum()),method='Reuse verified top' if extra else 'Regenerate at historical optical peak',code=hd(__file__),seconds=time.monotonic()-start,**info)
 save(jsonfile,record);print(s,n,calls,nf,info['MiB'],record['blind_seeds'],record['hits'],flush=True)
def main():
 all_s=sorted(read(M/'plan.json')['scenes'])
 assert len(all_s)==28
 if sys.argv[1]=='extra':
  for s in all_s:
   if s.startswith('d_'):work(s)
 else:
  import torch as t
  from core.gsn_features.sam_family import SAM2
  t.cuda.set_per_process_memory_fraction(3072*2**20/t.cuda.get_device_properties(0).total_memory)
  t.set_num_threads(1)
  with t.inference_mode():
   sam=SAM2('cuda')
   assert not sam.model.training and not any(p.requires_grad for p in sam.model.parameters())
   assert hd(sam.checkpoint)=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
   for s in all_s:
    if not s.startswith('d_'):work(s,sam.predictor);t.cuda.empty_cache()
if __name__=='__main__':main()
