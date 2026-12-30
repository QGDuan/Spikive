"""Export trained factors. Archive records are opened only after training, for packaging."""
from base import *
from packet import pack
from train import Cell, kernel, RANK
import torch

def manifest(path):
    return json.loads(path.read_text().split('=',1)[1].strip().rstrip(';'))

def assemble(archive):
    obj={'v0.1':archive['v0.1'],
         'v0.0-wb':{s:{**p,'version':'v0.0-wb'} for s,p in archive['v0.1-m'].items()},
         'v0.1-m':{s:read(C/f'net/{s}.json') for s in scenes if (C/f'net/{s}.json').exists()}}
    path=S/'joint01.js'
    t=path.with_suffix('.partial')
    t.write_text('const Joint01='+json.dumps(obj,separators=(',',':'))+';\n')
    t.replace(path)
    return len(obj['v0.1-m'])

@torch.inference_mode()
def export(s,reference):
    info=read(C/f'fit/{s}.json')
    data=raw(s)
    assert info['data']=={k:sha(v) for k,v in data.items()}
    assert reference['n']==info['n'] and info['data']['f']==reference['featureSha'] and info['data']['xyz']==reference['xyzSha']
    with np.load(J/f'model/{s}.npz') as z:
        net=Cell().cuda().eval()
        state={k:torch.from_numpy(z[k]) for k in net.state_dict()}
        assert info['model']=={k:sha(v.numpy()) for k,v in state.items()}
        net.load_state_dict(state)
        mean,scale=torch.from_numpy(z['mean']).cuda(),float(z['scale'])
    f,xyz,adj=(torch.as_tensor(data[k],device='cuda') for k in ('f','xyz','adj'))
    adj=adj.long()
    x=torch.cat([(xyz-mean)/scale,f],1)
    q,k,b=net(x)
    def compress(a):
        step=a.abs().amax().clamp_min(1e-10)/32767
        value=(a/step).round().short()
        return value.cpu().numpy(),value.float()*step,step.item()
    Q,q,dq=compress(q)
    K,k,dk=compress(k)
    geo,_=kernel(x,adj)
    d2=((xyz[adj]-xyz[:,None])**2).sum(-1)/(scale**2)
    current=torch.bmm(k[adj],q.unsqueeze(-1)).squeeze(-1)+b[:,2:3]*torch.log(d2+1e-8)
    lobes=current.tanh().clamp_min_(0)
    w=torch.bmm(geo,lobes.unsqueeze(-1)).squeeze(-1)
    weights=(w*4095).round().clip_(0,4095).cpu().numpy().astype('u2')
    params=np.array([dq*dk,1/scale**2,info['rho'],info['gain'],info['ticks'],RANK],np.float64)
    desc=pack(s,dict(query=Q,key=K,bias=b.contiguous().cpu().numpy(),w12=weights,params=params))
    desc.update({k:reference[k] for k in ('n','scene','featureSha','xyzSha','geometrySha')})
    desc.update(mode='direct01',version='v0.1-m',graphSha=desc['sha'],adjSha=info['data']['adj'])
    if 'shared' in reference:
        desc.update(shared=reference['shared'],packedNet=desc['packed'])
        desc['packed']+=desc['shared']['packed']
    save(C/f'net/{s}.json',desc)
    print(s,desc['packed'],float((weights>0).mean()),flush=True)

if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.22)
    archive=manifest(O/'gsn-v0-1-release/ray/joint01.js')
    for s in sorted(scenes,key=lambda s:s not in {'scan97','d_kitchen','d_Truck','bonsai'}):
        if (C/f'net/{s}.json').exists(): continue
        start=time.time()
        while not (C/f'fit/{s}.json').exists():
            time.sleep(1)
            if time.time()-start>300: raise RuntimeError(s)
        export(s,archive['v0.1'][s])
        assemble(archive)
    assert assemble(archive)==28
