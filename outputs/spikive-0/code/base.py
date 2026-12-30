import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import json,os,sys,hashlib,numpy as np,time
N=Path(__file__).resolve().parents[1]; O=N.parent; D=Path((_sp_data)); E=D/'spikive-0'
A=O/'gsn-v33s-release/ray'; B=O/'gsn-v14'; S=O/'gsn-v01-direct-release/ray'; K=E/'clean'
def root(s):return D/('gsn-v35/fit' if s.startswith('d_')else 'gsn-v34/full14')
def raw(s):return E/'training'/s
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.pending')
 tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1));tmp.replace(p)
def sha(a):return hashlib.sha256(a if isinstance(a,bytes)else np.ascontiguousarray(a)).hexdigest()
def hs(p):return sha(Path(p).read_bytes())
def tok(s,v):return D/'gsn-v35/free'/('extra'if s.startswith('d_')else '')/f'layers/{s}/V43_{v}.npy'
scenes=sorted(x.parent.name for x in (E/'training').glob('*/base.json'))
assert len(scenes)==28
def inputdata(s):
 out=read(raw(s)/'base.json')
 for k,t,width in [('f','f32',32),('xyz','f32',3),('adj','u32',12)]:
    a=np.fromfile(raw(s)/f'{k}.{t}',t[0]+'4').reshape(out['n'],width)
    assert sha(a)==out[k]
    out[k]=a
 return out
def guard(mode):
 def hook(ev,args):
    if ev!='open' or not isinstance(args[0],str):return
    p=str(Path(args[0]).absolute())
    if any(z in p for z in ['/judge/','/timejudge/','/references/','/predictions/','/new-seeds.json','/held/','/evaluation/']):raise PermissionError(p)
    if mode=='U' and (any(z in p for z in ['/with-mask/','/stim/','/labels/','/masks/','/eval_features/','/spikive-v33m/','/gsn-v14/ray/','/learn/native/','/spikive-0/fit/M/','/spikive-0/fit/C/']) or (('gsn-v35/fit/' in p or 'gsn-v34/full14/' in p) and any(z in p for z in ['/v12cue/','/native/','/eval/learn/','/learn/linked/','/learn/assoc/','/learn/contrast/']))):raise PermissionError(p)
 sys.addaudithook(hook)
def inputs(s):return read(N/f'inputs/{s}.json')
def starts(peak):
 eligible=np.flatnonzero((peak[::2]>0).any(0)&(peak[1::2]>0).any(0))
 seq=np.random.default_rng(310407).choice(eligible,32,replace=False)
 return np.r_[seq[::2],seq[1::2]].tolist()
if __name__=='__main__':
 from PIL import Image
 plan=read(O/'spikive-v33m/labels/plan.json')['scenes']
 for s in scenes:
    r=root(s)
    with np.load(r/f'eval/rays/{s}.npz')as z:
        views=z['views'].tolist();peak=z['peak'];seeds=starts(peak)
    expected=seeds if s.startswith('d_')else starts(np.load(O/f'gsn-v26/raw/optics/map/{s}_sam2.npz')['peak'])
    seeds=expected
    assert views==[i['view']for i in plan[s]]
    assert all(0<=v<peak.shape[1]for v in expected)
    layers=[]
    for i,v in enumerate(views):
        h=read(O/f'gsn-v35/free/metrics/extraLayers/{s}.json')['inputs'][str(v)]['V43'] if s.startswith('d_')else read(O/f'gsn-v35/free/metrics/layers/{s}_{v}.json')['sha']['V43']
        layers.append(dict(view=v,size=plan[s][i]['size'],hash=h))
    meta=read(r/f'ply/{s}/sam2.json')
    assert meta['n']==peak.shape[1]==read(raw(s)/'base.json')['n']
    save(N/f'inputs/{s}.json',dict(scene=s,n=meta['n'],cameras=layers,anchors=expected,selection='seed 310407, mutually visible from both training halves',xyz=read(raw(s)/'base.json')['xyz'],rays=hs(r/f'eval/rays/{s}.npz')))
 print('scenes',len(scenes))
