"""Native FHGS inputs, immutable R18, image and split audit."""
from field18 import *
from utils.math import eval_sh
from pack18 import digest,stamp,write
import pack18 as prev
ROOT19=Path(__file__).resolve().parent
DATA=Path(os.environ.get('PLY19','/dev/shm/gsn18/ply'))
def init19():
    driver=setup_device()
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(5400*2**20/torch.cuda.get_device_properties(0).total_memory)
    return driver

def read19(s,t):
    p=DATA/s/(t+'.ply')
    h,x=ply(p)
    y0,a,r=prev.read_model(s,t,h,x)
    y=prev.apply_delta(a,y0,'R18')
    assert digest(h,y)==r['results']['R18']['ply_sha']
    assert prev.invariant(x,y)
    return p,h,x,y,r
def model19(s,t):
    p,h,x,y,r=read19(s,t)
    m=from_ply(p,3)
    m._features_dc[:,0].copy_(torch.tensor(y[:,6:9],device='cuda'))
    m._features_rest[:,:3].copy_(torch.tensor(y[:,9:54].reshape(len(x),3,15).transpose(0,2,1)[:,:3],device='cuda'))
    assert not any(z.requires_grad for z in [m._semantic,m._xyz,m._features_dc,m._features_rest,m._snn_sh_weights,m._snn_thresholds])
    assert digest(h,matrix(x,m))==digest(h,y)
    return m,h,x,y,r
def trace19(s,test=False):
    root,inputs,train,held,teachers,photos=cameras(s)
    assert not {photos[i]['sha'] for i in train}&{photos[i]['sha'] for i in held}
    d=load_views(s,holdout=test)
    assert set(d.gt)==set(d.cam)==set(held if test else train)
    return d
def pilot_rows(sc,t,d,fn):
    valid=d.train[::5]
    train=[v for v in d.train if v not in valid]
    assert not d.held and not set(train)&set(valid)
    vals={}
    m,h,x,y,r=model19(sc,t)
    st=time.monotonic()
    for v,name,pred in fn(m,d,train,valid):
        assert v in valid
        vals.setdefault(name,[]).append(view(pred,d.gt[v],d))
    assert all(len(a)==len(valid) for a in vals.values())
    out=[dict(scene=sc,teacher=t,method=k,**dict(zip(['psnr','ssim','mae','edge_mae'],torch.stack(a).mean(0).tolist()))) for k,a in vals.items()]
    print(sc,[(a['method'],*np.round([(a[k]-out[0][k])*u for k,u in zip(['psnr','ssim','mae','edge_mae'],[1e3,1e5,1e6,1e6])],3)) for a in out],round(time.monotonic()-st,2),torch.cuda.max_memory_reserved()/2**20,flush=True)
    return out
def pilot(name,fn):
    driver=init19()
    rows=[]
    for sc in SCENES:
        d=trace19(sc);rows+=pilot_rows(sc,'sam1',d,fn);del d;gc.collect();torch.cuda.empty_cache()
        dump(ROOT19/f'metrics/{name}.csv',rows)
