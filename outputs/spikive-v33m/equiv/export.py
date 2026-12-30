"""One-time read-only V33 training-anchor export. No masks, judge, outcome selection or tuning."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import json,sys,os,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parent.parent/'spikive-v33'
data=Path((_sp_data + '/spikive-v33m/equiv'))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
def guard(event,args):
    if event=='open' and isinstance(args[0],str) and any(k in args[0] for k in ('/judge/','/timejudge/','/references/','/masks/','/masked-main/','/labels/','/predictions/','/spikive-v33m/models/')):
        raise PermissionError(args[0])
sys.addaudithook(guard)
sys.path.insert(0,str(old/'code'))
import tri as v
import torch as t,numpy as np
from train import train_guard
sys.addaudithook(train_guard)
s='d_kitchen'
f=old/'learn/models'/f'{s}.json'
config=json.loads(f.read_text())
assert not (data/f'{s}.npz').exists()
free,capacity=t.cuda.mem_get_info()
print('Free',free,'bytes',flush=True)
assert free>=10*2**30
v.setup()
data.mkdir(exist_ok=True,parents=True)
meta={'scene':s,'cfg_sha':v.hd(f),'tokens':config['source']['token'],'m':config['models']['V33'],'cases':[]}
out={}
original=v.fire
def capture(seed,dst,w,b,amp,G,rho,launch):
    out[f'b{seed}']=b
    out[f'a{seed}']=amp
    return original(seed,dst,w,b,amp,G,rho,launch)
v.fire=capture
with t.inference_mode():
    net=v.Three(s,config)
    out['dst']=net.dst
    out['weights']=net.prepare('V33')
    out['pos']=net.x
    out['link']=v.cpu(net.ctx.link)
    out['shared']=v.cpu(net.ctx.shared)
    for item in config['trace']['starts'][:6]:
        seed=item['seed']
        branches,d=net.branches(seed,'V33')
        out[f'd{seed}']=v.cpu(d['debt'])
        hashes={}
        for level,h in zip(v.names,branches):
            hashes[level]={k:v.sha(h[k]) for k in ('ids','ticks','needs','seen','block')}
            hashes[level].update(n=len(h['ids']),updates=h['updates'],events=h['events'])
        meta['cases'].append(dict(seed=seed,proof=hashes))
        print(seed,[len(h['ids']) for h in branches],flush=True)
    assert not net.e.token.requires_grad and v.sha(v.cpu(net.e.token))==meta['tokens']
    meta['peak_MiB']=t.cuda.max_memory_reserved()//2**20
    assert meta['peak_MiB']<=3950
    meta['arrays']={k:v.sha(value) for k,value in out.items()}
path=data/f'{s}.npz'
with path.open('xb') as stream:np.savez(stream,**out)
meta['npz_sha']=v.hd(path)
(root/'source.json').write_text(json.dumps(meta,indent=1)+'\n')
print(meta['peak_MiB'],path.stat().st_size,meta['npz_sha'])

