"""V0.1-M. Zero effective synapses at step zero. Only mask loss updates the network."""
from base import *
import argparse, math
import torch
from torch import nn
import torch.nn.functional as F

WIDTH, RANK, TICKS = 96, 16, 3
SEED = 310407

class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(nn.Linear(35,WIDTH), nn.SiLU(), nn.Linear(WIDTH,WIDTH),nn.SiLU())
        self.key = nn.Linear(WIDTH,RANK,bias=False)
        # The random hidden layer is not a connection. All effective currents
        # and both receiver and source offsets start identically at zero.
        self.out = nn.Linear(WIDTH,RANK+3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.memory = nn.Parameter(torch.zeros(2))

    def forward(self,x):
        h = self.core(x)
        a = self.out(h)
        return a[:,:RANK], self.key(h), a[:,RANK:]

def current(x,y,a,b):
    q,_,source = a
    _,k,receiver = b
    dist2 = ((x[:,None,:3]-y[None,:,:3])**2).sum(2)
    return q@k.T + source[:,0:1] + receiver[:,1] + source[:,2:3]*torch.log(dist2+1e-8)

def kernel(x,adj):
    unit = F.normalize(x[adj,:3]-x[:,None,:3],dim=-1)
    weight = (1+torch.bmm(unit,unit.transpose(1,2))).clamp_min_(0).pow_(3)
    weight /= weight.sum(-1,keepdim=True).clamp_min_(1e-12)
    affinity = torch.empty_like(adj,dtype=x.dtype)
    for j in range(12):
        affinity[:,j] = ((x[adj[:,j],3:]*x[:,3:]).sum(1)+1).clamp(0,2)*.5
    return weight, affinity

def synapse(x,adj,a,geo):
    # The third order kernel mixes only directions from the same emitter.
    # There are no stored categories, cluster addresses or preassigned weights.
    q,k,b = a
    d2 = ((x[adj,:3]-x[:,None,:3])**2).sum(-1)
    raw = torch.bmm(k[adj],q.unsqueeze(-1)).squeeze(-1)+b[:,2:3]*torch.log(d2+1e-8)
    weight,affinity = geo
    lobe = torch.tanh(raw).clamp_min(0)
    amp = torch.bmm(weight,lobe[:,:,None]).squeeze(-1)
    quant = (amp*4095).round()/4095
    return lobe, (amp+(quant-amp).detach())*affinity

def recurrence(x,a,adj,edge,src,mem,ticks=TICKS):
    u = current(x[src],x,[v[src] for v in a],a)
    selfhit = torch.arange(len(x),device=x.device)[None,:]==src[:,None]
    rho,gain = mem[0].sigmoid(), F.softplus(mem[1])
    def spike(v):
        surrogate = torch.sigmoid(v)
        return (v>0).float() + (surrogate-surrogate.detach())
    sent = torch.where(selfhit,1.,spike(u))
    new = sent
    margin,trace = u,0.
    dst = adj.view(1,-1).expand(len(src),-1)
    for t in range(ticks):
        arrive = torch.zeros_like(u).scatter_add_(1,dst,(new[:,:,None]*edge).flatten(1))
        trace = rho*trace+arrive
        v = u+gain*trace/(1+trace)
        new = torch.where(sent.detach()>0,0.,spike(v))
        margin = torch.where((sent.detach()==0)&(v>margin),v,margin)
        sent = sent+new
    return margin

def objective(logit, truth, valid):
    w = valid.float()
    cost = (F.binary_cross_entropy_with_logits(logit,truth,reduction='none')*w).sum(1)
    prob = logit.sigmoid()*w
    overlap = (2*(prob*truth).sum(1)+1)/((prob+truth*w).sum(1)+1)
    return (cost/w.sum(1).clamp_min(1)+1-overlap).mean()

def samples(s,device):
    ph,grid,ids = labels(s)
    put = lambda v: torch.as_tensor(v,device=device)
    seed = put(ph['seeds']).long()
    den,yes = put(ph['den']), put(ph['yes'])
    grids = [tuple(map(put,t)) for t in grid]
    n = den.shape[1]
    order = np.random.default_rng(SEED)
    def draw(step,batch,count):
        rand = lambda n,k: torch.randint(n,(k,),device=device)
        if step%4==0 or not grids:
            slots = rand(len(seed),batch)
            src = seed[slots]
            dst = rand(n,count) if count else torch.arange(n,device=device)
            ix = (slots[:,None],dst[None,:])
            d = den[ix]
            y = yes[ix].float()/d.clamp_min(1)
            visible = d>0
        else:
            q,good,idx,bits = grids[order.integers(len(grids))]
            slots = rand(len(q),batch)
            src = q[slots].long()
            rows = rand(len(good),count) if count else slice(None)
            dst,pixel = good[rows],idx[rows]
            y = ((bits[slots[:,None],pixel[None,:]>>3]>>(7-(pixel[None,:]&7)))&1).float()
            visible = torch.ones_like(y,dtype=torch.bool)
        return src,dst.long(),y,visible & (src[:,None]!=dst[None,:])
    return draw,ids,sha(ph['seeds']),sha(ph['yes']),sha(ph['den'])

def train(s,steps,unroll,trial=False):
    device='cuda'
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    data = raw(s)
    xyz,feat = (torch.tensor(data[k],device=device) for k in ('xyz','f'))
    adj = torch.as_tensor(data['adj'].astype('i8'),device=device)
    n = len(feat)
    mean = xyz.mean(0)
    scale = (xyz-mean).square().sum(1).mean().sqrt().clamp_min(1e-8)
    x = torch.cat([(xyz-mean)/scale,feat],1)
    assert torch.isfinite(x).all() and torch.equal(x[:,3:],feat) and not x.requires_grad
    draw,ids,*physical = samples(s,device)
    model = Cell().to(device)
    assert (model(x[:256])[0]==0).all() and (model(x[:256])[2]==0).all()
    opt = torch.optim.Adam(model.parameters(),lr=.003,fused=True)
    record = []
    def step(loss,part,i,last):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        if i==0 or (i+1)%200==0 or i==last-1:
            assert torch.isfinite(loss).item()
            record.append([part,i+1,loss.item(),model.memory.detach().tolist()])
    for i in range(steps):
        src,dst,y,known = draw(i,64,4096)
        a,b = x[src],x[dst]
        logit = current(a,b,model(a),model(b))
        step(objective(logit,y,known),'first',i,steps)
    torch.cuda.synchronize()
    t1=time.perf_counter()
    geo=kernel(x,adj)
    opt = torch.optim.Adam([{'params':[p for p in model.parameters() if p is not model.memory],'lr':.00018},
                            {'params':[model.memory],'lr':.03}],fused=True)
    for i in range(unroll):
        src,dst,y,known = draw(i,6,0)
        a=model(x)
        _,edge=synapse(x,adj,a,geo)
        score=recurrence(x,a,adj,edge,src,model.memory)
        step(objective(score[:,dst],y,known),'ticks',i,unroll)
        del a,edge,score
    torch.cuda.synchronize()
    t2=time.perf_counter()
    info=dict(scene=s,n=n,steps=steps,unroll=unroll,ticks=TICKS,seed=SEED,width=WIDTH,rank=RANK,
              data={k:sha(v) for k,v in data.items()},physical=physical,grid=ids,
              prompts=sum(k[1] for k in ids),history=record,
              rho=model.memory[0].sigmoid().item(),gain=F.softplus(model.memory[1]).item(),
              elapsed=[t1-t0,t2-t1],vram=torch.cuda.max_memory_allocated(),initial_W=0,initial_B=0,
              feature_grad=False,loss='visible SAM2 masks only: BCE + soft Dice',sha_code=sha(Path(__file__).read_bytes()))
    print(s,n,steps,unroll,np.round(info['elapsed'],2),info['vram']//2**20,record[-1],flush=True)
    if trial: return
    path=J/f'model/{s}.npz'
    path.parent.mkdir(exist_ok=True,parents=True)
    params={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
    assert all(np.isfinite(v).all() for v in params.values())
    info['model']={k:sha(v) for k,v in params.items()}
    np.savez(path,**params,mean=mean.cpu().numpy(),scale=scale.cpu().numpy())
    save(C/f'fit/{s}.json',info)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scenes',nargs='*')
    parser.add_argument('--steps',type=int,default=1600)
    parser.add_argument('--unroll',type=int,default=24)
    parser.add_argument('--trial',action='store_true')
    args=parser.parse_args()
    if not scenes: parser.error(f'Required training manifest is missing: {PLAN}')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(.72)
    # Initialize the optimiser before installing the file access guard.
    torch.optim.Adam(Cell().parameters())
    protect()
    priority=['scan97','d_kitchen','d_Truck','bonsai']
    for s in args.scenes or sorted(scenes,key=lambda v:v not in priority):
        assert s in scenes
        train(s,args.steps,args.unroll,args.trial)
        torch.cuda.empty_cache()
