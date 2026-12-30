"""Independent V12 -> V14 refit on a new field. No archived activation or test click as input."""
import os,sys,json,hashlib,time,shutil,types
from pathlib import Path
import numpy as np, torch
Z=Path(__file__).resolve().parent
V=Z.parents[1]/'gsn-v14';R=Path(os.environ['PULSE'])
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def refit(sc,t,reference=False):
 tag=sc+'_'+t
 model=V if reference else Z.parent
 d=R/('old' if reference else 'prepared')/tag
 meta=json.loads((model/'ply'/sc/(t+'.json')).read_text())
 report=json.loads((d/'ready.json').read_text())
 assert report['feature']==meta['feature_sha'] and report['geometry']==meta['geometry_sha']
 os.environ.update(R12=str(d),SELF12_PHYSICAL=str(d/'eval'),SELF12_ROOT=str(d/'heat'))
 import spatial12,groups12,fit12,ensembles12,syn12,fusion12,self12_diff,self12_fit,self12_multi,calibrate12,recurrent12,release_fit12,sparse12
 for module in [spatial12,groups12,fit12,ensembles12,syn12,fusion12,calibrate12,recurrent12,release_fit12]:
  module.Z=model;module.R=d;module.T=d/'spatial'
  module.heat=d/'heat'
 for module in [self12_diff,self12_fit,self12_multi]:
  module.tmp=d/'heat';module.pub=model/'ply';module.base=d/'learn'
 # Train and discard the same intermediate responses V12 used. Every receipt is model-specific.
 tic=time.monotonic()
 torch.backends.cuda.matmul.allow_tf32=False
 for kind in ('spatial','native'):fit12.training(sc,t,kind)
 ensembles12.compress(sc,t)
 syn12.train(sc,t,['assoc','contrast'])
 fusion12.calc(sc,t,['vote'])
 torch.cuda.empty_cache()
 self12_fit.run(sc,t,24,8)
 torch.cuda.empty_cache()
 self12_multi.run(sc,t,(.5,4,2),'h')
 torch.cuda.empty_cache()
 if not t.startswith('sam'):recurrent12.run(sc,t)
 release_fit12.fit_one(sc,t,'linked')
 # Reuse V13's exact neighborhood-physics operators and V14's calibrated reciprocal correction.
 import fields,return13,scale13,area13,scale14,predict14
 kw={}
 def local(sc0,t0,names):
  assert (sc0,t0)==(sc,t)
  maps={};c=None
  for name in names:
   p=d/('heat' if name in ('link24','hsmall','hlarge','hwide','heat24') else 'learn')/name/tag
   r=json.loads(p.with_suffix('.json').read_text())
   assert (r['scene'],r['teacher'],r['feature'])==(sc,t,meta['feature_sha'])
   a=np.fromfile(p.with_suffix('.aff'),'u1').reshape(2048,2048)
   k=np.fromfile(p.with_suffix('.idx'),'<u2')
   assert r['idx']==sha(k) and r['W']==sha(a) and len(k)==meta['n']
   if c is None:c=k
   assert np.array_equal(c,k)
   maps[name]=a;kw[name]=r['W']
  return meta,c,maps
 for module in [fields,return13,scale13,area13,scale14,predict14]:
  module.cache=d;module.base=model;module.load=local
 if not (d/(sc+'.adj')).is_symlink():(d/(sc+'.adj')).symlink_to(d/'eval'/(sc+'.adj'))
 # field() in scale14.py asserts an old V13 receipt for the old geometry. Skip that audit only.
 torch.backends.cuda.matmul.allow_tf32=True
 (meta0,c,M,W,S,H,m,area,_),p=area13.profiles(sc,t,False)
 G=return13.edge_graph(meta0,c,W)
 L,F=scale14.graph_fit(G,W,m)
 a,r,b,small,v=(q[:,None] for q in p)
 risk=(1.-scale14.either(L))*(1.-scale14.either(S))
 cut=scale14.pair(a*small)*risk.square()*scale14.pair(a)
 extend=(1-v).square()*torch.maximum(H,W.T)
 trace=dict(reference=sha(M['linked']),area=sha(area.cpu().numpy()),operator=sha(G.cpu().numpy()),scale=sha(torch.cat([a,small,v],1).cpu().numpy()))
 peer,risk,*_=predict14.supports(sc,t,W,m,cut,c)
 Y=scale14.odds(W*(1-cut*(1-peer*(1-risk))),extend)
 scale14.output((sc,t,c,meta,trace),'srisk',Y)
 sparse12.Z=d;sparse12.R=d/'learn';sparse12.sparse('srisk')
 p=d/'learn/srisk8'/tag
 info=json.loads(p.with_suffix('.json').read_text())
 codes=np.fromfile(p.with_suffix('.idx'),'<u2');gain=np.fromfile(p.with_suffix('.aff'),'u1')
 assert info['idx']==sha(codes) and info['W']==sha(gain)
 assert len(codes)==meta['n'] and len(gain)==2048**2
 ptime=json.loads((d/'models/time12'/(tag+'.json')).read_text())
 pend=json.loads((d/'models/end14'/(tag+'.json')).read_text())
 assert ptime['feature_sha']==pend['feature']==info['feature']==meta['feature_sha']
 assert ptime['adj_sha']==pend['adj']==hashlib.sha256((d/'eval'/(sc+'.adj')).read_bytes()).hexdigest()
 link={'weights':ptime['w'],'read14':pend['sphere'],'adj_sha':ptime['adj_sha'],'feature_sha':ptime['feature_sha']}
 report.update(fit_elapsed=time.monotonic()-tic,peak_memory=torch.cuda.max_memory_allocated()//2**20,peak_reserved=torch.cuda.max_memory_reserved()//2**20,source=kw,weights=info,time=ptime,end=pend)
 verify,_=spatial12.readcloud(sc,t)
 assert sha(verify)==report['feature']
 if reference:
  old=json.loads((V/'models/scale14'/(tag+'.json')).read_text())
  report['old_match']={k:old[k]==info[k] for k in ('feature','geometry','idx','W','reference','operator','area','scale','original')}
  report['old_match']['time']=json.loads((V/'models/time12'/(tag+'.json')).read_text())['w']==ptime['w']
  report['old_match']['end']=json.loads((V/'models/end14'/(tag+'.json')).read_text())['sphere']==pend['sphere']
  print('Checks',report['old_match'])
  (Z/'checks'/(tag+'_reference.json')).write_text(json.dumps(report,indent=1))
 else:
  target=Z/'models'/tag
  with target.with_suffix('.part').open('wb')as f:np.savez_compressed(f,codes=codes,gain=gain,link=json.dumps(link))
  target.with_suffix('.part').replace(target.with_suffix('.npz'))
  report['packed']=hashlib.sha256(target.with_suffix('.npz').read_bytes()).hexdigest()
  target.with_suffix('.tmp').write_text(json.dumps(report,indent=1))
  target.with_suffix('.tmp').replace(target.with_suffix('.json'))
 print('Learned',tag,info['W'],round(report['fit_elapsed'],2),report['peak_memory'],report['peak_reserved'])
if __name__=='__main__':
 torch.set_num_threads(1)
 torch.cuda.set_per_process_memory_fraction(3340*2**20/torch.cuda.get_device_properties(0).total_memory)
 with torch.no_grad():refit(sys.argv[1],sys.argv[2],bool(os.environ.get('REFERENCE')))
