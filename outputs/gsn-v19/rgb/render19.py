"""Apply a frozen color head to an FHGS CUDA render. No reference image or camera ID needed."""
from heads19 import HEADS,make,predict,low,torch,render,direction,eval_sh,np,SimpleNamespace,io
def single_head(blob,arm):
    net=make().eval()
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[arm+'/'+k])for k in net.state_dict()},strict=True)
    return net.requires_grad_(False)
def input_tensor(y):
    x=low(y)
    c=y-y.mean(0,keepdim=True)
    return torch.cat([(y-.5)*2,(x-y)*25,(low(x)-x)*50,(low(c)-c)*50,
            y.new_zeros((8,*y.shape[1:]))],0).clamp(-5,5)
@torch.no_grad()
def apply_head(raw,alpha,net,arm):
    assert arm in ('R19','B19','C19')
    y=raw.clamp(0,1)
    x=input_tensor(y)[None].contiguous(memory_format=torch.channels_last)
    return (y+alpha*predict(net,x,HEADS[arm])[0]).clamp_(0,1)
@torch.no_grad()
def render_with_head(cam,m,pipe,bg,net,arm='R19'):
    """Return RGB and original alpha, using the original black-background convention."""
    assert torch.count_nonzero(bg).item()==0 and m.active_sh_degree==3
    p=render(cam,m,pipe,bg)
    y=p['render'];a=p['rend_alpha']
    if arm!='O19':
        return apply_head(y,a,net,arm),a
    # O19 only. The second moment is integrated on exactly the same ray.
    d=SimpleNamespace(cam={0:cam})
    c=(eval_sh(3,m.get_features.transpose(1,2),direction(d,m,0))+.5).clamp_min(0)
    m2=render(cam,m,pipe,bg,override_color=c.square())['render']
    r=(a*m2-y.square()).clamp(0,.25).sqrt()
    x=input_tensor(y.clamp(0,1))
    x[12:]=torch.cat([p['rend_normal']*2,(1-a)*4,(r-low(r))*16,r.mean(0,keepdim=True)*4]).clamp(-5,5)
    q=predict(net,x[None].contiguous(memory_format=torch.channels_last),'ray')[0]
    return (y.clamp(0,1)+q*a).clamp(0,1),a
