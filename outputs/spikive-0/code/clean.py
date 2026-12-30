"""Replay the W14 address and synaptic training. All evidence is continuous here, no mask or mask-trained address."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from base import *
guard('U')
import inspect,gc
os.environ.update(R12=str(K),SELF12_ROOT=str(K/'heat'),SELF12_PHYSICAL=str(K/'eval'),GSN7_TMP=str(K/'input'),GSN6_TMP=str(K/'eval'),GSN5_TMP=str(K/'scratch'),P11_TMP=str(K/'eval'),GSN_PROJECT=str(Path(_sp_project)),T=str(K/'eval'))
for k in ('MULTI12','SELF12_PURE_ONLY'):os.environ.pop(k,None)
sys.path.extend(str(O/s/'code')for s in 'gsn-v12 gsn-v11 gsn-v10 gsn-v9 gsn-split gsn-features gsn-joint gsn-online gsn-adaptive gsn-rbf-pulse gsn-synapse gsn-lab gsn-interactive'.split())
sys.path.extend([str(O/'gsn-interactive/code/frozen'),os.environ['GSN_PROJECT']])
import torch as t
from torch.nn.functional import normalize
import fit12 as fit, ensembles12 as cue, syn12 as syn,spatial12 as sp,calibrate12 as cal,release_fit12 as rel,self12_fit as heat,self12_multi as multi
plan={s:dict(train=[i['view']for i in inputs(s)['cameras']],test=[]) for s in scenes}
for mod in (sp,fit,cue,syn,cal,rel):mod.Z=K;mod.plan=plan
rel.heat=cal.heat=K/'heat';heat.pub=multi.pub=K/'ply'
assert heat.tmp==rel.heat and fit.R==K
sys.path[:0]=[str(O/'gsn-v13/boundary'),str(B/'scale'),str(B/'code')]
import fields
fields.base=K
def load(s,teacher,keys):
 meta=read(K/f'ply/{s}/sam2.json');ref=None;maps={}
 for name in keys:
    assert name in ('linked','hsmall','hlarge','assoc','contrast')
    tag=K/('heat'if name.startswith('h')else'learn')/name/(s+'_sam2')
    c=np.fromfile(tag.with_suffix('.idx'),'u2')
    w=np.fromfile(tag.with_suffix('.aff'),'u1').reshape(2048,2048)
    x=read(tag.with_suffix('.json'))
    assert sha(c)==x['idx'] and sha(w)==x['W'] and x['feature']==meta['feature_sha']
    if ref is None:ref=c
    assert np.array_equal(ref,c)
    maps[name]=w
 return meta,ref,maps
fields.load=load
import scale14 as scale,predict14 as train
src=inspect.getsource(scale.field)
# Original historical assertion compared W13 bytes with a previous release. No such values may be read here.
for line in src.splitlines():
 if 'old_stamp='in line:src=src.replace(line,"    old_stamp=dict(original=sh(raw(old)),idx=sh(c))")
 if 'assert sh(raw(old))' in line:src=src.replace(line,'')
exec(compile(src,'<W14 field without historical assertion>','exec'),scale.__dict__)
train.field=scale.field
assert fields.cache==K/'eval'
def link(a,b):
 b.parent.mkdir(exist_ok=True,parents=True)
 if not b.exists():b.symlink_to(a)
 assert b.resolve()==a.resolve()and b.exists()
def mount(s):
 r=root(s)
 for p in (f'ply/{s}/sam2.ply',f'ply/{s}/sam2.json',f'eval/{s}.adj',f'eval/rays/{s}.npz',f'heat/{s}_sam2_A_64.npz'):link(r/p,K/p)
def camera(s,k):
 item=inputs(s)['cameras'][k]
 a=np.load(tok(s,item['view']))
 assert a.shape==(64,64,576) and item['hash']==sha(a)
 return normalize(t.as_tensor(a,device='cuda',dtype=t.float32).reshape(-1,576))
def kernel(s,teacher,v):
 # W14's cosine current evaluated on a uniform 32x32 click lattice. No thresholded region proposals.
 k=plan[s]['train'].index(v);x=camera(s,k)
 i=t.arange(len(x),device='cuda')
 j=(i*2654435761)%(2**32)%len(x)
 near=(x*x[i^1]).sum(1)
 null=(x*x[j]).sum(1)
 diff=t.histc(null,256,-1,1)-t.histc(near,256,-1,1)
 width=(int(diff[128:].cumsum(0).argmax())+1)/128
 width=width if width<1 else .85
 a=t.sigmoid(4*((x.reshape(64,64,576)[1::2,1::2].reshape(1024,576)@x.T)-width)/max(.05,1.-width))
 info=t.stack((t.ones(len(a),device='cuda'),a.mean(1)),1)
 w,h=inputs(s)['cameras'][k]['size']
 return a.cpu().numpy(),info.cpu().numpy(),(h,w,64,64)
cue.cues=kernel
def fuse(s):
 # Omit native SAM region membership and 2D superpixel priors. Replace those two inputs by the original same-field heat estimates.
 c=np.fromfile(K/f'learn/contrast/{s}_sam2.idx','u2')
 keys=('assoc','contrast','link24','hsmall')
 mats=[]
 for key in keys:
    path=K/('heat'if key in keys[2:]else'learn')/key/f'{s}_sam2.aff'
    assert np.array_equal(c,np.fromfile(path.with_suffix('.idx'),'u2'))
    mats.append(np.fromfile(path,'u1').reshape(2048,2048).astype('f4'))
 w=np.rint(sum(mats)/len(mats)).astype('u1')
 meta=read(K/f'ply/{s}/sam2.json');dest=K/f'learn/vote/{s}_sam2'
 dest.parent.mkdir(exist_ok=True,parents=True)
 w.tofile(dest.with_suffix('.aff'));c.tofile(dest.with_suffix('.idx'))
 save(dest.with_suffix('.json'),dict(scene=s,teacher='sam2',feature=meta['feature_sha'],idx=sha(c),W=sha(w),sources=keys))
@t.no_grad()
def run(s):
 final=N/f'fit/clean/{s}.json'
 if final.exists():return
 now=time.monotonic();t.cuda.reset_peak_memory_stats();mount(s)
 t.backends.cuda.matmul.allow_tf32=False
 cue.compress(s,'sam2');syn.train(s,'sam2',['assoc','contrast'])
 t.cuda.empty_cache()
 tag=s+'_sam2';meta=read(K/f'ply/{s}/sam2.json')
 p=K/f'heat/{tag}_A_64.npz'
 with np.load(p)as z:g={k:z[k]for k in z.files}
 assert int(g['N'])==meta['n']
 c=np.fromfile(K/f'learn/contrast/{tag}.idx','u2')
 result=heat.project(heat.estimate(g,24,8),g,c)
 heat.output('link24',tag,c,result,dict(scene=s,teacher='sam2',n=len(c),feature=meta['feature_sha'],geometry=meta['geometry_sha'],pool=hs(p),steps=24,probe=8))
 del result,g;t.cuda.empty_cache()
 multi.run(s,'sam2',(.5,4.,2.),'h');t.cuda.empty_cache()
 fuse(s);rel.fit_one(s,'sam2','linked')
 t.backends.cuda.matmul.allow_tf32=True
 train.learn(s,'sam2',['srisk'])
 fn=K/f'eval/learn/srisk/{tag}'
 w=np.fromfile(fn.with_suffix('.aff'),'u1').reshape(2048,2048)
 assert sha(w)==read(fn.with_suffix('.json'))['W']
 # W14 sparse12.py saturation floor, based on the original non-mask unlabelled competition.
 b,u,a,g,rho=read(raw(s)/'base.json')['weights']
 v=np.arange(256)/255.
 odds=v**2/(v**2+(1-v)**2)
 unreachable=(b+u*(2*(.75*odds+.25)-1)+a+g < -1e-5)&(v<.5)
 w[unreachable[w]]=0
 target=E/'init'/s;target.mkdir(exist_ok=True,parents=True)
 c.tofile(target/'codes.u16');w.tofile(target/'W.u8')
 info=dict(n=len(c),scene=s,codes=sha(c),W=sha(w),density=float((w>0).mean()),addresses=len(np.unique(c)),elapsed=time.monotonic()-now,peak=int(t.cuda.max_memory_reserved()/2**20))
 save(target/'meta.json',info);save(final,info);print('OK',info,flush=True)
if __name__=='__main__':
 t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.47)
 for s in sys.argv[1:] or scenes:run(s);gc.collect();t.cuda.empty_cache()
