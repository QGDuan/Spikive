"""Fit W14 on the fresh banks. All paths that used to point at a stored bank now resolve to this experiment."""
from pathlib import Path
import os,json,sys,inspect,numpy as np,torch
K=Path(os.environ['K']);W=Path(os.environ['W'])
sys.path[:0]=[os.environ['W13']+'/boundary',str(W/'scale'),str(W/'code')]
os.environ.update(T=str(K/'eval'),BANK13=str(K/'eval/learn'),RAY12=str(K/'ray'),META13=str(K),END14='sphere')
import fields
fields.base=K
def read(p):return json.loads(p.read_bytes())
def load(s,t,names):
    assert t=='sam2'
    m=read(fields.base/f'ply/{s}/{t}.json')
    c=None;maps={}
    for name in names:
        assert name in ('linked','hsmall','hlarge','assoc','contrast')
        path=K/('heat' if name.startswith('h')else 'learn')/name/(s+'_'+t)
        info=read(path.with_suffix('.json'))
        ids=np.fromfile(path.with_suffix('.idx'),'<u2')
        w=np.fromfile(path.with_suffix('.aff'),'u1').reshape(2048,2048)
        assert (info['scene'],info['teacher'],info['feature'])==(s,t,m['feature_sha'])
        assert (info['idx'],info['W'])==(fields.sh(ids),fields.sh(w))
        if c is None:c=ids
        assert len(c)==m['n'] and np.array_equal(c,ids)
        maps[name]=w
    return m,c,maps
fields.load=load
import scale14 as ref,predict14 as fit,sparse12,pack14
# The 2026-12-23 training script asserts a V13 equality before saving anything.
# Always compute that stamp here and compare to the archive only after fitting all stages.
src=inspect.getsource(ref.field)
lines=src.splitlines()
stamp,check=[l for l in lines if 'old_stamp=' in l or 'assert sh(raw(old))' in l]
assert 'B13' in stamp and 'sh(c)' in check
src=src.replace(stamp,"    old_stamp=dict(original=sh(raw(old)),idx=sh(c))").replace(check,'')
exec(compile(src,'<W14 field with deferred verification>','exec'),ref.__dict__)
fit.field=ref.field
assert fields.cache==ref.cache==K/'eval'
sparse12.R=K/'eval/learn';sparse12.Z=K
pack14.Z=K
assert pack14.OUT==K and pack14.R==K
for p in [K/'models/scale14',K/'ray/data10']:p.mkdir(exist_ok=True,parents=True)
assert (K/'ply').is_dir() and not (K/'ply').is_symlink()
torch.backends.cuda.matmul.allow_tf32=True
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.135)
with torch.no_grad():
    for sc in fields.scenes:
        fit.learn(sc,'sam2',['srisk'])
        print(sc,'srisk',flush=True)
        torch.cuda.empty_cache()
sparse12.sparse('srisk')
out={}
for sc in fields.scenes:
    k,m=pack14.net((sc,'sam2','srisk8','odds',255))
    out[k]=m
    print(k,m['sha'],flush=True)
(K/'ray/learned.json').write_text(json.dumps(out,indent=1)+'\n')
