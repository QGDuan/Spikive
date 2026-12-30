"""Check the new frozen vector adjoint against the unchanged RGB kernel.
Three random linear probes of 32 features yield equivalent RGB primitives.
"""
from render9_train import *
from render9_backend import overlay

def check(sc,S,td):
    t,R=boot(sc,td,S)
    rng=torch.Generator(device='cuda');rng.manual_seed(24)
    camera=R.camera(t.views[0])
    m=R.m
    for p in parameters(m):p.requires_grad_(True)
    f=torch.from_numpy(np.load(TMP/f'local/{sc}_sam2.npy')).cuda()
    m._semantic=f
    camera._semantic_cuda_cache=torch.zeros((32,camera.image_height,camera.image_width),device='cuda')
    linear=torch.randn((32,3),generator=rng,device='cuda')/np.sqrt(32.)
    z=overlay()(camera,m,R.pipe,R.bg)
    q=z['frozen_render']
    assert q.shape[0]==32 and not f.requires_grad
    test=torch.einsum('cpq,cd->dpq',q,linear)
    direction=torch.randn(test.shape,generator=rng,device='cuda')
    dz=torch.autograd.grad((test*direction).mean(),parameters(m)[:3])
    old=R.render(camera,m,R.pipe,R.bg,override_color=(F.normalize(f,dim=1)@linear).contiguous())
    oracle=old['render']-R.bg.view(3,1,1)*(1.-old['rend_alpha'])
    dg=torch.autograd.grad((oracle*direction).mean(),parameters(m)[:3])
    with torch.no_grad():
        err=(test-oracle)
        orig=R.render(camera,m,R.pipe,R.bg)
        drgb=(orig['render']-z['render']).abs().max()
    rows=[dict(scene=sc,view=t.views[0],probe='sam2',attr=k,mae=float(err.abs().mean()),max=float(err.abs().max()),rgb_max=float(drgb),relerr=float((d-e).norm()/e.norm()),cos=float(F.cosine_similarity(d.flatten(),e.flatten(),dim=0)))for k,d,e in zip(KEYS,dz,dg)]
    print(sc,rows,flush=True)
    assert float(err.abs().max())<1.e-5 and float(drgb)<1.e-5 and max(x['relerr']for x in rows)<.001
    return rows
if __name__=='__main__':
    S,driver=device();rows=[]
    for sc in sys.argv[1:]or list(plan):
        with tempfile.TemporaryDirectory(dir=TMP)as td:rows.extend(check(sc,S,Path(td)))
        gc.collect();torch.cuda.empty_cache()
    atomic_rows(ROOT/'metrics/render9_kernel.csv',rows)
