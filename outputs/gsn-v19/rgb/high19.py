from common19 import *
from torch import nn

def low(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)
def ray(m,d,v):
    out=render(d.cam[v],m,d.pipe,d.bg)
    raw=out['render']
    al=out['rend_alpha']
    z=raw.clamp(0,1)
    c=(eval_sh(3,m.get_features.transpose(1,2),direction(d,m,v))+.5).clamp_min(0)
    m2=rgb(d,m,v,c.square())
    rms=(al*m2-raw.square()).clamp(0,.25).sqrt()
    x=low(z)
    dc=z.mean(0,keepdim=True)
    n=out['rend_normal']
    obs=torch.cat([(z-.5)*2, (x-z)*25,(low(x)-x)*50,(low(z-dc)-(z-dc))*50,n*2,(1.-al)*4,(rms-low(rms))*16,rms.mean(dim=0,keepdim=True)*4],0)
    return z,al,obs.clamp(-5,5)
def make():
    torch.manual_seed(157)
    net=nn.Sequential(nn.Conv2d(20,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,3,padding=1))
    return net.cuda().to(memory_format=torch.channels_last)
def pool(m,d,train):
    assert set(train)<=set(d.train) and not d.held
    with torch.no_grad():
        hw=torch.tensor([d.gt[v].shape[-2:] for v in train],device='cuda')
        data=torch.empty((len(train),*hw.amax(0).tolist(),27),device='cuda',dtype=torch.float16)
        for j,v in enumerate(train):
            y,a,x=ray(m,d,v)
            o=torch.cat([x,y,d.gt[v],a],0).permute(1,2,0)
            data[j,:o.size(0),:o.size(1)]=o
    return data,hw
def predict(net,x,mode):
    if mode in ('rgb','base'):
        x=x.clone();x[:,12:]=0
    if mode=='base':
        x=x.clone();x[:,3:]=0
    if mode=='direct':
        x=x.clone();x[:,12:]=0
        return .125*net(x).tanh()
    # Learn a signed redistribution with zero response to a constant field.
    z=net(x)
    return .125*(z-low(z)).tanh()
def train_net(data,mode,steps=256):
    model=make()
    opt=torch.optim.Adam(model.parameters(),lr=.003,fused=True)
    data,hw=data
    N,H,W,C=data.shape
    R=48;B=8
    rng=torch.Generator(device='cuda').manual_seed(19)
    rnd=lambda n:torch.randint(n,(steps,B,1,1),generator=rng,device='cuda')
    b=rnd(N);start=lambda j:(torch.rand(b.shape,device='cuda',generator=rng)*(hw[:,j][b]-R+1)).long();h=start(0)+torch.arange(R,device='cuda')[:,None];w=start(1)+torch.arange(R,device='cuda')[None,:]
    vals=[]
    for k in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.003*(.08+.92*math.cos(math.pi/2*k/steps)**2)
        vals0=data[b[k],h[k],w[k]].float().permute(0,3,1,2)
        x=vals0[:,:20].contiguous(memory_format=torch.channels_last)
        y=vals0[:,20:23];gt=vals0[:,23:26];mask=vals0[:,26:]
        dy=predict(model,x,mode)*mask
        q=((y+dy-gt)*50.)[:,:,4:-4,4:-4]
        h1=lambda z:(z.square()+.04).sqrt().mean()
        loss=.35*q.square().mean()+.45*h1(q)+.1*(h1(q.diff(dim=2))+h1(q.diff(dim=3)))
        loss.backward();opt.step()
        if k==0 or k==steps-1:vals.append(float(loss.detach()))
    assert all(math.isfinite(v) for v in vals)
    return model.eval(),vals
def run(m,d,train,valid):
    data=pool(m,d,train)
    models={a:train_net(data,a,steps=512)[0] for a in ['base','rgb','ray']}
    del data
    with torch.no_grad():
        for v in valid:
            z,al,x=ray(m,d,v)
            yield v,'R18',z
            for mode,model in models.items():
                q=predict(model,x[None].contiguous(memory_format=torch.channels_last),mode)[0]*al
                yield v,mode,z+q
if __name__=='__main__':pilot('high19',run)
