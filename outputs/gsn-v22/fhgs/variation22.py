"""Full per-pixel source variation relative to a D19 raster, including transmission."""
import ctypes as C
from fit20 import ptr,alloc,arguments,torch,np,live_render,sha,R
class Rays(C.Structure):
    _fields_=[(name,C.c_void_p) for name in 'ranges ids xy m normal rgb uid'.split()]

def identity_tag(m,uid,groups,d,v):
    code=(groups[uid]<24).float()[:,None].repeat(1,3)
    out=live_render(d.cam[v],m,d.pipe,d.bg,override_color=code)
    return out['render'][0]

@torch.no_grad()
def exact(a,b,d,v,uid,debug=False):
    n=a.num_points
    assert uid.dtype==torch.int32 and uid.is_contiguous()
    assert uid.min()>=0 and uid.max()<n
    cells=(np.random.Generator(np.random.PCG64(20261224)).permutation(n)%48).astype('i4')
    groups=torch.tensor(cells,device='cuda')
    aa,raw0=arguments(a,d,v)
    bb,raw1=arguments(b,d,v)
    h,w=aa[:2]
    assert bb[:2]==(h,w)
    m0,m1=Rays(*aa[2:8],None),Rays(*bb[2:8],ptr(uid))
    f=C.CDLL(str(R/'variation.so')).variation
    i,p=C.c_int,C.c_void_p
    f.argtypes=[i,i,Rays,Rays,p,p,i,i,p,p]
    use=32768
    result=alloc(h,w,16)
    cap=512
    while True:
        arr=alloc(use,cap,2)
        overflow=torch.zeros(1,dtype=torch.int32,device='cuda')
        assert f(h,w,m0,m1,ptr(groups),ptr(arr),cap,use,ptr(result),ptr(overflow))==0
        del arr
        if int(overflow)==0:break
        if cap>=4096:raise RuntimeError('source path larger than available scratch')
        cap*=2
        use//=2
    m=result.permute(2,0,1)
    assert m.isfinite().all()
    worst_c=max(float((m[j:j+3]-raw[0][1]).abs().max()) for j,raw in [(0,raw0),(4,raw1)])
    worst_a=max(float((m[j]-raw[0][3][1]).abs().max()) for j,raw in [(3,raw0),(7,raw1)])
    al0=sha(raw0[0][3][1].cpu().numpy())
    al1=sha(raw1[0][3][1].cpu().numpy())
    del raw0,raw1
    subset=identity_tag(b,uid,groups,d,v)-identity_tag(a,torch.arange(n,device='cuda'),groups,d,v)
    worst_tag=float((m[10]-subset).abs().max())
    balance=float(m[11].abs().max())
    tv,lower=m[8:10]
    trans=(m[3]-m[7]).abs()
    if debug:print('Residuals',worst_c,worst_a,worst_tag,balance,'cap',cap,flush=True)
    assert max(worst_c,worst_a,worst_tag,balance)<2.e-5,(worst_c,worst_a,worst_tag,balance)
    assert float(tv.max())<=1.00002 and float(tv.min())>=0
    assert (tv+2.e-5>=lower).all() and (lower+2.e-5>=trans).all() and (lower+2.e-5>=subset.abs()).all()
    avg=lambda x:float(x.mean(dtype=torch.float64))
    met=dict(count=h*w,tv_uid=avg(tv),tv48=avg(lower),alpha_abs=avg(trans),
         mean_tag=avg(subset.abs()),p50=float(tv.median()),p95=float(torch.quantile(tv,.95)),
         above_1pct=avg((tv>.01).float()),above_10pct=avg((tv>.1).float()),above_half=avg((tv>=.5).float()),
         peak0=avg(m[14]),peak1=avg(m[15]),max_path0=int(m[12].max()),max_path1=int(m[13].max()),
         capacity=cap,rgb_error=worst_c,alpha_error=worst_a,tag_error=worst_tag,conservation=balance,
         cells_sha=sha(cells),src_alpha=al0,dest_alpha=al1)
    return met,tv.contiguous()
if __name__=='__main__':
    from archive22 import load,original
    from frames21 import model
    from fit20 import setup,load_views
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(3000*2**20/torch.cuda.get_device_properties(0).total_memory)
    s,t='scan97','sam1'
    h,x,r=original(s,t)
    data=load_views(s,True)
    _,y,idx,_,_=load(s,t,'BoundShort',(h,x,r))
    m0,m1=model(x),model(y)
    uid=torch.tensor(idx,device='cuda')
    print(exact(m0,m0,data,data.held[0],torch.arange(len(x),device='cuda').int(),True)[0])
    print(exact(m0,m1,data,data.held[0],uid,True)[0])
