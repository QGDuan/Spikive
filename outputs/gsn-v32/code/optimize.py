"""FHGS RGB surface reconstruction, train-only extra rays, independent of segmentation."""
from surface import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def seed_inputs(s,m,views,recipe):
    f=N/'data'/('d_'+s)
    cam=read(f/('camera'+recipe+'.json'))
    g=N/('seeds'+recipe)/s;info=read(g/'info.json')
    assert set(info['train'])==set(views)
    assert not set(views)&set(CONFIG['d_'+s]['held']+CONFIG['d_'+s]['unused'])
    assert info['hash']==sha((g/'rgb.npz').read_bytes())
    a=np.load(g/'rgb.npz');b=np.load(f/('extra'+recipe+'.npz'))
    assert set(np.unique(b['obs_view'])).issubset(views)
    assert set(a['view']).issubset(views)
    rng=np.random.default_rng(3203)
    ix=rng.choice(len(a['xyz']),min(118000,len(a['xyz'])),replace=False)
    # Triangulated keypoints are represented in their supporting train cameras.
    c={**read_plan(s)[1],**{int(k):v for k,v in cam['cameras'].items()}}
    obs=b['obs_view'][b['obs_offsets'][:-1]]
    rots=np.stack([np.array(c[k]['R']).reshape(3,3)for k in obs])
    t=np.stack([c[k]['T']for k in obs])
    fx=np.array([c[k]['K'][0]*320/c[k]['size'][0]for k in obs])
    pitch=((rots[:,2]*b['xyz']).sum(1)+t[:,2])/fx
    q=Rotation.from_matrix(rots.transpose(0,2,1)).as_quat()[:,[3,0,1,2]]
    x=np.concatenate((a['xyz'][ix],b['xyz']));rgb=np.concatenate((a['rgb'][ix],b['rgb']/255.))
    scale=np.concatenate((a['pitch'][ix],pitch))
    quat=np.concatenate((a['quat'][ix],q))
    # New photometric samples have no SAM labels. Attach each in world coordinates to its closest
    # address. This transports frozen payloads only; it does not influence RGB, growth or optimization.
    t=cKDTree(m.base[:,:3]);dist,prior=t.query(x,workers=4)
    rr=(scale*.84).clip(.00015*m.extent,.065*m.extent)
    meta=dict(stereo=len(ix),sparse=len(obs),anchor_q=np.quantile(dist,[.1,.5,.9,.99,1]).tolist(),median_pitch=float(np.median(scale)),
          parent_sha=sha(prior.astype('<i4')),xyz_sha=sha(x),camera_sha=sha((f/('camera'+recipe+'.json')).read_bytes()),
          sparse_sha=sha((f/('extra'+recipe+'.npz')).read_bytes()),stereo_sha=info['hash'])
    return x,rgb,rr,quat,prior,meta

class Field(Surface):
    @torch.no_grad()
    def add(self,s,views,recipe):
        x,rgb,r,q,parent,meta=seed_inputs(s,self,views,recipe)
        p=torch.as_tensor(parent,device='cuda',dtype=torch.long)
        self.origin=torch.cat((self.origin,p))
        # Conservative opacity reopening gives under-observed surfaces nonzero transmittance.
        self.op.clamp_(max=1.1)
        self.radius.clamp_(max=math.log(self.extent*.20))
        k=len(x)
        for name,val in zip(self.variables,[tensor(x),tensor(((rgb-.5)/.28209479177387814)[:,None]),torch.zeros((k,15,3),device='cuda'),
                    torch.full((k,1),-1.73,device='cuda'),tensor(np.log(r[:,None]).repeat(2,axis=1)),tensor(q)]):
            setattr(self,name,torch.nn.Parameter(torch.cat([getattr(self,name),val],0)))
        self.n+=k
        self.reset()
        self.family=torch.cat([torch.zeros(self.baseN,device='cuda',dtype=torch.uint8),torch.ones(meta['stereo'],device='cuda',dtype=torch.uint8),
                               torch.full((meta['sparse'],),2,device='cuda',dtype=torch.uint8)])
        return meta
def fit_field(s,args):
    dest=N/args.out/s;dest.mkdir(exist_ok=True,parents=True)
    if (dest/'metrics.json').exists():return
    v=CONFIG['d_'+s];train=v['train']
    start=time.monotonic()
    p,frames=getframes(s,train,args.recipe)
    views=sorted(frames)
    torch.cuda.reset_peak_memory_stats()
    base=U/'long'/s/'sam2.ply'
    m=Field(base,p['extent'])
    init=m.add(s,views,args.recipe)
    lr=[.00019*p['extent'],.0045,.00028,.038,.005,.0018]
    m.setup(lr)
    torch.manual_seed(3201);rng=np.random.default_rng(3201)
    n0=m.n
    target=min(args.cap,max(n0,int(m.baseN*1.65)+225000))
    steps=args.steps;until=int(steps*.57);period=max(40,until//12)
    schedule=np.concatenate([rng.permutation(views)for _ in range(steps//len(views)+1)])[:steps]
    logs=[];print('start',s,len(views),m.baseN,m.n,steps,target,flush=True)
    for i,vw in enumerate(schedule,1):
        high=int((i%6!=0 or i>steps*.72) and i>steps*.08)
        gt,cfg=frames[vw][high]
        frac=i/steps
        for j,(group,rate)in enumerate(zip(m.opt.param_groups,lr)):
            group['lr']=rate*(.022**frac if j==0 else .11+.89*(1+math.cos(math.pi*frac))/2)
        m.opt.zero_grad(set_to_none=True)
        rgb,rad,aux,uv=draw(m,cfg,i<=until)
        l1=F.l1_loss(rgb,gt)
        loss=.8*l1+.2*(1-structural(rgb,gt))
        loss.backward()
        if i<=until:m.observe(uv,rad)
        m.opt.step()
        if i<=until and i%period==0:
            m.grow(round(n0*(target/n0)**min(1.,i/(period*12))),lr)
        if i%250==0 or i==steps:
            assert math.isfinite(float(loss))
            rec=dict(step=i,loss=float(loss),l1=float(l1),n=m.n,elapsed=time.monotonic()-start)
            logs.append(rec);print(s,i,round(rec['elapsed'],1),m.n,round(rec['l1'],4),flush=True)
    del frames,aux,rgb,uv,m.opt
    info=m.freeze(dest,s)
    birth=from_tensor(m.family);birth.tofile(dest/'birth.u8')
    info.update(source=sha(base.read_bytes()),scene=s,steps=steps,total_steps=8000+steps,train=views,order=sha(schedule),logs=logs,
       init=init,birth=sha(birth),counts=np.bincount(birth).tolist(),peak_mib=torch.cuda.max_memory_allocated()/2**20,recipe=args.recipe)
    write(dest/'metrics.json',info)
    print('done',s,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    parser.add_argument('--out',default='fields')
    parser.add_argument('--recipe',default='_safe')
    parser.add_argument('--steps',type=int,default=4800)
    parser.add_argument('--cap',type=int,default=615000)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.55)
    for s in args.scenes:
        while args.follow and not (N/('seeds'+args.recipe)/s/'info.json').exists():time.sleep(4)
        fit_field(s,args);torch.cuda.empty_cache()

