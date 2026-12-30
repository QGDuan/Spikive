"""Isolated conversion of the true mask hypernetwork, conditioning on identical transformer outputs.
The integer implementation equals IF with a common unit threshold per vector and reset by subtraction.
There is no quantization of the 3D SAM2 features or the transformer."""
import torch as t
import torch.nn.functional as F
import numpy as np
def convert(dec,state,which,k,source):
 layers=[h.layers for h in dec.output_hypernetworks_mlps]
 X=t.stack([state['input'+str(j)]for j in range(4)])[:,0]
 W=[t.stack([h[r].weight for h in layers])for r in range(3)]
 B=[t.stack([h[r].bias for h in layers])for r in range(3)]
 steps=[0,1,2,4,8,16,32,64,128]
 counts=t.tensor(steps,device=X.device).reshape(-1,1,1).clamp_min(1)
 def layer(x,i):return t.einsum('...ji,joi->...jo',x,W[i])+B[i]
 def quant(z):
    z=z.relu()
    gain=z.amax(-1,keepdim=True).clamp_min(1.e-9)
    unit=z/gain
    n=t.floor(unit*counts+.5)
    if source==0:
        # Independent discrete membrane trajectory; explicit binary, one spike per time step.
        for offset in (1,3,5,7):
            u=unit[offset].double()
            v=t.full_like(u,.5);total=t.zeros_like(u)
            for _ in range(steps[offset]):
                v+=u;event=(v>=1).double();v-=event;total+=event
            assert ((n[offset]-total).abs()*(.5-(u*steps[offset]-n[offset]).abs()).abs()).max()<1e-4
    out=n*gain/counts;out[0]=z[0]
    return out,n
 h,a=quant(layer(X,0).expand(len(steps),-1,-1))
 o,b=quant(layer(h,1));out=layer(o,2)
 ref=t.stack([state[j]for j in range(4)])[:,0]
 assert (ref-out[0]).abs().max()<2.e-4
 p=state['field'][0].flatten(1)
 truth=ref@p>0
 pred=(out.reshape(-1,32)@p>0).view(len(steps),4,-1)
 i=(pred&truth).sum(-1);u=(pred|truth).sum(-1);iou=t.where(u>0,i/u,1.)
 flips=(pred^truth).float().mean(-1)
 cos=F.cosine_similarity(ref,out,dim=-1)
 average=(a+b).sum(-1)/512
 data=t.stack([iou,flips,cos,average,t.linalg.vector_norm(out-ref,dim=-1)/t.linalg.vector_norm(ref,dim=-1).clamp_min(1.e-8)],-1).cpu().numpy()
 return [dict(model=which,source=source,token=j,top=int(j==k+1),steps=steps[s],iou=float(values[0]),flip=float(values[1]),cosine=float(values[2]),count=float(values[3]) if s>0 else None,relative=float(values[4]))for s,items in enumerate(data) for j,values in enumerate(items)]

