from neural19 import *
from compile19 import k
def collect(m,d,train,net,trace,mat):
    assert set(train)<=set(d.train) and not d.held
    M=len(m._xyz)
    ids=torch.arange(M,device='cuda',dtype=torch.int32)
    den=m._xyz.new_zeros((M,1))
    A=torch.zeros_like(m._xyz);B=A.clone();D=A.clone()
    checks={}
    with torch.no_grad():
        for v in train:
            y,a,x=ray(m,d,v)
            raw,pa=trace(ids,d,m,v)
            q=predict(net,x[None].contiguous(memory_format=torch.channels_last),'ray')[0]*a
            pix=lambda z:z.permute(1,2,0).reshape(-1,3).contiguous()
            mass=mat(pa,pix(y),M,3)
            den+=mass[:,:1]
            A+=mat(pa,pix(q),M,2)
            B+=mat(pa,pix(d.gt[v]-y),M,2)
            D+=mat(pa,pix(low(y)-y),M,2)
            if v==train[0]:
                c=(eval_sh(3,m.get_features.transpose(1,2),direction(d,m,v))+.5).clamp_min(0)
                err=lambda s,v:(s-v).norm()/v.norm().clamp_min(1e-15)
                checks['raw']=float(err(y,raw.clamp(0,1)))
                checks['replay']=float(err(mat(pa,c.contiguous(),raw.numel()//3,1),pix(raw)))
                checks['alpha']=float(err(mat(pa,torch.ones_like(c),raw.numel()//3,1)[:,0],a.flatten()))
                assert max(checks.values())<1e-5,checks
            checks['nnz']=checks.get('nnz',0)+len(pa)
            del pa
    den.clamp_min_(1e-9)
    return A/den,B/den,D/den,checks
def dev(m,d,train,valid):
    data=pool(m,d,train)
    net,loss=train_net(data,'ray',steps=320)
    del data
    t,b,z,ch=collect(m,d,train,net,trace,mat)
    print(ch,flush=True)
    with torch.no_grad():
        y0=m._features_dc[:,0].clone()
        for mode,x in [('R18',0),('oracleRGB',b),('smallRGB',b*.125),('blur',z*.125),('dc',t),('dc2',t*2),('dc4',t*4)]:
            m._features_dc[:,0].copy_(y0+x/C0)
            for v in valid:
                yield v,mode,rgb(d,m,v)
if __name__=='__main__':
    trace,mat=k.load()
    pilot('native19',dev)
