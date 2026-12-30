"""Camera-invariant appearance fit. Only the RGB degree-zero coefficients change."""
from linear19 import *
from compile19 import k as kernel
import zstandard as zstd
DC_ARMS=('D19','F19','L19')
MET=ROOT19/'metrics'
MODELS=ROOT19/'models'
METHOD='two-octaves-chroma-ray-DC-v1'
def signature():
    return {f:sha((ROOT19/f).read_bytes()) for f in ['dc19.py','linear19.py','neural19.py','common19.py','compile19.py','env.sh']}
def dcpath(s,t):
    return MODELS/(job(s,t)+'_dc')
def weights(B,r,ridge=.3):
    return torch.linalg.solve(B+ridge*torch.diag(B.diag()+1e-8),r)
def make_dc(m,d,trace,mat):
    assert not d.held and set(d.cam)==set(d.train)
    y0,b,c,lev=statistics(m,d,d.train)
    K=torch.zeros(6,6,device='cuda');q=torch.zeros(6,device='cuda')
    checks={}
    with torch.no_grad():
        for v in d.train:
            # RGB compositing is linear on override colors, hence commutes with chroma projection.
            s=torch.stack([rgb(d,m,v,x.contiguous()) for x in b[::2]])
            h=torch.stack([s,s-s.mean(1,keepdim=True)],dim=1).reshape(6,-1)
            K+=h@h.T;q+=h@(d.gt[v]-y0[v]).flatten()
            if v==d.train[0]:
                ids=torch.arange(len(m._xyz),device='cuda',dtype=torch.int32)
                y,pa=trace(ids,d,m,v)
                pix=lambda z:z.permute(1,2,0).reshape(-1,3).contiguous()
                diff=lambda x,z:float((x-z).norm()/z.norm().clamp_min(1e-14))
                projected=mat(pa,b[0].contiguous(),y.numel()//3,1)
                checks['projection']=diff(projected,pix(s[0]))
                e=low(y.clamp(0,1))-y.clamp(0,1)
                with torch.enable_grad():adj=adjoint(d,m,v,e)
                checks['adjoint']=diff(mat(pa,pix(e),len(ids),2),adj)
                checks['color']=diff(y.clamp(0,1),y0[v])
                checks['chroma']=diff(rgb(d,m,v,b[1].contiguous()).flatten(),h[1])
                assert max(checks.values())<1e-4,checks
                checks['trace_paths']=len(pa)
                del pa
        w=weights(K,q)
        h=weights(K[:4,:4],q[:4])
        z=torch.stack([(w[:,None,None]*b).sum(0),(h[:,None,None]*b[:4]).sum(0)])/C0
        assert torch.isfinite(z).all()
        return z.cpu().numpy(),w.tolist(),h.tolist(),checks
def encode(z):
    a=np.ascontiguousarray(z,dtype='<f2')
    assert np.isfinite(a).all()
    buf=np.ascontiguousarray(a.view('u1').reshape(2,-1,3,2).transpose(0,2,3,1))
    return zstd.ZstdCompressor(level=3).compress(buf)
def decode(blob,n):
    buf=zstd.ZstdDecompressor().decompress(blob)
    return np.frombuffer(buf,'u1').reshape(2,3,2,n).transpose(0,3,1,2).copy().view('<f2')[:,:,:,0].astype('<f4')
def apply_dc(y0,z,arm):
    assert arm in DC_ARMS
    y=y0.copy()
    y[:,6:9]+=z[int(arm=='L19')]*(1. if arm=='F19' else .5)
    assert prev.only_dc(y0,y) and np.isfinite(y[:,6:9]).all()
    return y
def run(s,t,d,trace,mat,code):
    now=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    m,h,x,y0,ref=model19(s,t)
    assert d.train==ref['train']
    prop,w,h0,checks=make_dc(m,d,trace,mat)
    blob=encode(prop);z=decode(blob,len(x))
    assert np.array_equal(z,prop.astype('f2').astype('f4'))
    results={}
    for arm in DC_ARMS:
        y=apply_dc(y0,z,arm)
        assert prev.invariant(x,y) and sha(y[:,61:93])==ref['feature_sha']
        dy=y[:,6:9]-y0[:,6:9]
        results[arm]=dict(ply_sha=digest(h,y),geometry_sha=sha(y[:,:61]),changed_DC=int(np.any(dy!=0,1).sum()),
             max_DC=float(abs(dy).max()),rms_DC=float(np.mean(dy*dy)**.5))
    assert digest(h,matrix(x,m))==digest(h,y0)
    r=dict(scene=s,teacher=t,n=len(x),base_sha=digest(h,y0),source=ref['source'],train=d.train,
        parent_sha=ref['parent_sha'],feature_sha=ref['feature_sha'],method=METHOD,results=results,
        full_weights=w,low_weights=h0,checks=checks,rounding_max=float(abs(prop-z).max()),payload_sha=sha(blob),
        bytes=len(blob),seconds=round(time.monotonic()-now,3),peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        fit=code,sealed=stamp())
    p=dcpath(s,t)
    write(p.with_suffix('.zst'),blob);write(p.with_suffix('.json'),json.dumps(r,indent=1).encode())
    print(s,t,len(x),r['bytes'],r['seconds'],r['peak_reserved_mib'],r['checks'],r['sealed'],flush=True)
def lock_dc():
    names=signature()
    for s in SCENES:
        for t in FIELDS:
            p=dcpath(s,t)
            for ext in ['.zst','.json']:
                x=p.with_suffix(ext)
                names[str(x.relative_to(ROOT19))]=sha(x.read_bytes())
    return names
if __name__=='__main__':
    assert not (ROOT19/'lock_dc.json').exists()
    prev.check_lock()
    begin=stamp()
    code=signature()
    driver=init19();trace,mat=kernel.load()
    print('DC primary D19 half step. F19 full step. L19 omit intraray chromatic contrast.',begin,code,flush=True)
    for s in SCENES:
        d=trace19(s)
        for t in FIELDS:
            p=dcpath(s,t)
            if p.with_suffix('.json').exists():
                info=meta(p)
                assert info['fit']==code and info['train']==d.train and info['payload_sha']==sha(p.with_suffix('.zst').read_bytes())
                continue
            run(s,t,d,trace,mat,code);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert signature()==code
    lock=dict(start=begin,sealed=stamp(),main='D19',arms=DC_ARMS,input='R18',files=lock_dc(),
        method=METHOD,protocol='Training images only. Identical scenes, teachers, camera splits. Six predictors on composited rays. Leave out final two for L19. Equal scene means after teacher and view means.',
        build=json.loads((kernel.RUN/'build.json').read_text()))
    write(ROOT19/'lock_dc.json',json.dumps(lock,indent=1).encode())
    print('DC models sealed',lock['sealed'])
