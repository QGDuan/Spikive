"""Exploratory structural check of out-of-fold DC proposals. No test view in the critic."""
from train16 import *
import zstandard as zstd
from utils.training import _ssim
import inspect,torch.nn.functional as F
WORK=Path(__file__).resolve().parent
# Keep the exact renderer SSIM formula and obtain its spatial contributions before the reduction.
func=inspect.getsource(_ssim)
assert func.count('return ssim_map.mean()')==1
exec(func.replace('def _ssim(', 'def structural(').replace('return ssim_map.mean()', 'return ssim_map'))
def joint(m,d,base,proposal):
    S=torch.zeros_like(m._xyz)
    # Use the sign of the actual structural change, not the magnitude of RGB error,
    # to estimate how much of the DC step is supported by repeated observations.
    for i in d.train:
        with torch.no_grad():
            m._features_dc.copy_(base)
            y=rgb(d,m,i).clamp(0,1)
            m._features_dc.copy_(proposal)
            p=rgb(d,m,i).clamp(0,1)
            before=structural(y,d.gt[i],d.window,11,3)
            after=structural(p,d.gt[i],d.window,11,3)
            g=(after-before).mean(0)
            coeff=torch.stack((g,g.abs(),torch.ones_like(g)))
        S+=adjoint(d,m,i,coeff)
    ratio=(S[:,0]/S[:,1].clamp_min(1e-15)).clamp(0,1)
    return base+ratio[:,None,None]*(proposal-base),float(ratio.mean())
def one(sc,t,d):
    key=job(sc,t);start=time.monotonic()
    src=R.parent/f'ply/{sc}/{t}.ply';m=from_ply(src,3)
    h,x=ply(src);ref=meta(src);assert not m._semantic.requires_grad
    old=WORK.parent/'dc/models'/key
    z=zstd.ZstdDecompressor().decompress(old.with_suffix('.zst').read_bytes())
    delta=np.frombuffer(z,'u1').reshape(3,4,len(x)).transpose(2,0,1).copy().view('<u4')[:,:,0]
    proposal=(x[:,6:9].view('<u4')+delta).view('f4')
    assert sha(proposal)==meta(old)['dc_sha'] and ref['ply_sha']==meta(old)['source']
    base=m._features_dc.detach().clone()
    p,weight=joint(m,training_data(d),base,torch.tensor(proposal,device='cuda')[:,None])
    with torch.no_grad():m._features_dc.copy_(p)
    y=matrix(x,m)
    assert np.array_equal(y[:,:6],x[:,:6])and np.array_equal(y[:,9:],x[:,9:]) and np.isfinite(y).all()
    diff=np.ascontiguousarray(y[:,6:9].view('<u4')-x[:,6:9].view('<u4'))
    raw=diff.view('u1').reshape(len(x),3,4).transpose(1,2,0).copy()
    out=WORK/'models'/key
    out.with_suffix('.zst').write_bytes(zstd.ZstdCompressor(level=4).compress(raw))
    digest=hashlib.sha256(h);digest.update(y)
    log=dict(scene=sc,teacher=t,n=len(y),source=ref['ply_sha'],dc_sha=sha(y[:,6:9]),ply_sha=digest.hexdigest(),weight=weight,train=d.train)
    out.with_suffix('.json').write_text(json.dumps(log,indent=1))
    rows=[];measure(m,d,sc,t,'Joint16',1,rows)
    dump(WORK/f'metrics/{key}.csv',rows)
    print('DONE',key,weight,time.monotonic()-start)
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(3200*2**20/torch.cuda.get_device_properties(0).total_memory)
    for s in SCENES:
        d=prepare(s)
        for t in FIELDS:one(s,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
