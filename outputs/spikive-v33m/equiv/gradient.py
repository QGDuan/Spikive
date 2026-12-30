"""Differentiate the signed arrival-time mapping in the physical and MLP coordinates.
No optimizer is run. A fixed scalar probe tests gradients without supervision.
"""
import route as r
import torch as t, numpy as np
from unroll import root,table
t.set_num_threads(1)
def val(z):return t.as_tensor(z,dtype=t.float64)
def rel(g,ref):
    return float((g-ref).norm()/ref.norm().clamp(min=1e-30))
def out(Z,params,mode):
    f=Z
    for j,(w,b,c) in enumerate(params):
        if mode=='time':
            # Equivalent to transporting 1 pulse at S-h through d unit relay hops, verified in route.py.
            packets=c[None,:,:]-f[:,None,:]
            f=(packets*w).sum(2)+b
        else:f=f@w.T+b
        if j<2:f=t.relu(f)
    return f
def run():
    rng=np.random.default_rng(330720);rows=[]
    lengths=np.load(root/'embedding.npz')
    for h in [1,2,3]:
        data=r.u[:,h-1,:];sub=r.mlp(h)
        z=val(data).requires_grad_()
        direction=val(rng.standard_normal((16,32)))
        bounds=np.full(256,16.);base=[];spike=[]
        for layer,(w,b) in enumerate(sub):
            s=2.**np.ceil(np.log2(max(1.,float(bounds.max()))))
            c=val(s+lengths[f'd{layer}'].T)
            bounds=np.abs(w)@bounds+np.abs(b)
            # Independent coordinates, no automatic gradient transfer between V and W.
            base.append((val(w).requires_grad_(),val(b).requires_grad_(),c))
            spike.append((val(-w).requires_grad_(),(val(b).detach()+(val(w).detach()*c).sum(1)).requires_grad_(),c))
        x=out(z,base,'relu');y=out(z,spike,'time')
        assert (x-y).abs().max().item()<1e-8
        q=(x*direction).sum()/direction.numel();p=(y*direction).sum()/direction.numel()
        g0=t.autograd.grad(q,[z]+[v for cols in base for v in cols[:2]])
        g1=t.autograd.grad(p,[z]+[v for cols in spike for v in cols[:2]])
        for j in range(3):
            gw,gb=g0[2*j+1:2*j+3]
            gv,ga=g1[2*j+1:2*j+3]
            c=base[j][2];pulled=-gv+c*ga[:,None]
            rows.append(dict(head=h,layer=j,rank=int(np.linalg.matrix_rank(sub[j][0])),W_pullback=rel(pulled,gw),
                B_pullback=rel(ga,gb),forget_bias_coupling=rel(-gv,gw),input_grad=rel(g1[0],g0[0]),
                delta=float((p-q).detach())))
            assert max(rows[-1][k] for k in ('W_pullback','B_pullback','input_grad'))<1e-8
    table(rows,'gradients.csv')
    for k in ['W_pullback','B_pullback','forget_bias_coupling','input_grad']:
        print(k,min(a[k] for a in rows),max(a[k] for a in rows))
if __name__=='__main__':run()

