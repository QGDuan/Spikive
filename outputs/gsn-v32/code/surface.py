"""Moving disk reconstruction with explicit parent lineage. No prompt/semantic losses."""
from pathlib import Path
import sys,re,os,csv,argparse,json,math,time,hashlib
N=Path(__file__).resolve().parents[1];U=N.parent/'gsn-v29/upgrade'
sys.path.insert(0,str(U/'code'))
from reconstruct import Scene,read,read_plan,calibrated,setting,torch,F,tensor,from_tensor,sha,write,image,metrics,pic,Image,np,cv2
import diff_surfel_rasterization as raster
CONFIG=read(U/'metrics/train.json')
GROUPS=read(U.parent/'extended/metrics/maps.json')
SCENES=[s[2:]for s in CONFIG if GROUPS[s]['group']!='DTU']
def rot(q):
    a,b,c,d=F.normalize(q,dim=1).unbind(1)
    return torch.stack((1-2*(c*c+d*d),2*(b*c+a*d),2*(b*d-a*c),2*(b*c-a*d),1-2*(b*b+d*d),2*(c*d+a*b)),1).view(-1,2,3)
def rs(cam,d=3):
    return raster.GaussianRasterizationSettings(**setting(cam,d)._asdict())
def draw(m,cfg,track=False):
    uv=torch.zeros_like(m.xyz,requires_grad=track)
    vals=raster.GaussianRasterizer(raster_settings=cfg)(means3D=m.xyz,means2D=uv,
          shs=torch.cat((m.dc,m.rest),1),opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=F.normalize(m.quat,dim=1))
    return *vals,uv
def structural(x,y):
    # local structural loss in one pooling operation; evaluation uses the historical 11x11 Gaussian window.
    if x.shape[2]>600:x,y=(F.avg_pool2d(v,2)for v in (x,y))
    u,v,xx,yy,xy=F.avg_pool2d(torch.cat([x,y,x*x,y*y,x*y],0),5,1,2,count_include_pad=False).chunk(5)
    a=u*u+v*v;b=2*u*v
    return ((b+.0001)*(2*xy-b+.0009)/((a+.0001)*(xx+yy-a+.0009))).mean()
class Surface(Scene):
    variables=('xyz','dc','rest','op','radius','quat')
    def __init__(self,path,extent):
        super().__init__(path)
        self.xyz=torch.nn.Parameter(self.xyz)
        self.origin=torch.arange(self.n,device='cuda')
        self.extent=extent
        self.baseN=self.n
        self.reset()
    def setup(self,lr,old=None,index=None,split=None):
        self.opt=torch.optim.Adam([dict(params=[getattr(self,k)],lr=rate)for k,rate in zip(self.variables,lr)],eps=1.e-15,fused=True)
        if old is not None:
            for group,prev in zip(self.opt.param_groups,old.param_groups):
                src=old.state[prev['params'][0]];dst=self.opt.state[group['params'][0]]
                dst['step']=src['step']
                for name in ['exp_avg','exp_avg_sq']:
                    v=src[name][index].contiguous()
                    v[split]=0
                    dst[name]=v
    def reset(self):
        self.score=torch.zeros(self.n,device='cuda')
        self.seen=torch.zeros_like(self.score)
    @torch.no_grad()
    def observe(self,uv,rad):
        v=uv.grad[:,:2].norm(dim=1)
        self.score+=v.nan_to_num(0.,0.,0.)
        self.seen+=(rad>0)
    @torch.no_grad()
    def grow(self,target,lr):
        # Keep one or more descendants of every seed. A split acts along the longer tangent.
        k=target-self.n
        if k<1:return
        merit=self.score/(self.seen+1).sqrt()
        merit.masked_fill_(self.seen<2,0.)
        k=min(k,int((merit>0).sum()),int(.30*self.n))
        if k<1:return
        ix=merit.topk(k,sorted=False).indices
        add=torch.arange(self.n,self.n+k,device='cuda')
        idx=torch.cat((torch.arange(self.n,device='cuda'),ix))
        pair=torch.cat((ix,add))
        self.origin=self.origin[idx]
        if hasattr(self,'family'):self.family=self.family[idx]
        for name in self.variables:
            setattr(self,name,torch.nn.Parameter(getattr(self,name)[idx].contiguous()))
        axis=self.radius[ix].argmax(1)
        major=rot(self.quat[ix])[torch.arange(k,device='cuda'),axis]
        dr=self.radius[ix,axis].exp()[:,None]*major*.68
        self.xyz[ix]-=dr;self.xyz[add]+=dr
        self.radius[pair,axis.repeat(2)]+=math.log(math.sqrt(1-.68**2))
        alpha=self.op[ix].sigmoid().clamp(.0001,.995)
        self.op[pair]=torch.logit(1-(1-alpha).pow(.68)).repeat(2,1)
        self.n+=k
        self.setup(lr,self.opt,idx,pair);self.reset()
    @torch.no_grad()
    def freeze(self,dest,s):
        dest.mkdir(exist_ok=True,parents=True)
        h=re.sub(rb'element vertex \d+',b'element vertex '+str(self.n).encode(),self.header)
        labels=from_tensor(self.origin).astype('<i4')
        data=self.base[labels].copy()
        for sl,x in [(slice(0,3),self.xyz),(slice(6,9),self.dc[:,0]),(slice(9,54),self.rest.transpose(1,2).flatten(1)),(slice(54,55),self.op),(slice(55,57),self.radius),(slice(57,61),self.quat)]:
            data[:,sl]=from_tensor(x)
        assert np.isfinite(data).all() and np.bincount(labels,minlength=self.baseN).min()>=1
        assert np.array_equal(data[:,61:],self.base[labels,61:])
        tmp=dest/'surface.part'
        with tmp.open('wb')as f:f.write(h);data.tofile(f)
        p=dest/'sam2.ply';tmp.replace(p)
        labels.tofile(dest/'parent.i32')
        g=dict(n=self.n,header=len(h),scene=s,teacher='sam2',frozen=True,ply_sha=sha(p.read_bytes()),xyz_sha=sha(data[:,:3]),feature_sha=sha(data[:,61:93]),geometry_sha=sha(data[:,:61]),sh_degree=3)
        write(p.with_suffix('.json'),g)
        return dict(n=self.n,cloud=g['ply_sha'],parent=sha(labels),base_n=self.baseN,cameras='v31')
def addframes(s,cams,frames,recipe=''):
    info=read(N/'data'/('d_'+s)/('camera'+recipe+'.json'))
    assert info['finished']
    names={c['name'].split('.')[0]for c in cams.values()}
    hashes={c['file_sha'] for c in cams.values()}
    count=0
    for idx,a in info['cameras'].items():
        v=int(idx);path=Path(a['path'])
        assert v>=10000 and v not in cams and path.stem not in names and a['file_sha'] not in hashes
        assert sha(path.read_bytes())==a['file_sha']
        x=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        w,h=a['size'];assert x.shape==(h,w,3)
        sz=[512,round(512*h/w)]
        b=dict(a,size=sz,K=[a['K'][0]*512/w,a['K'][1]*sz[1]/h,256.,sz[1]/2])
        frames[v]=[cv2.resize(x,tuple(sz),interpolation=cv2.INTER_AREA),x,a]
        cams[v]=b;count+=1
    assert count==info['registered']
def getframes(s,vs,expand=False):
    p,c=read_plan(s)
    frames=calibrated(s,c,p,vs)
    if expand is not False:addframes(s,c,frames,expand if isinstance(expand,str) else '')
    return p,{v:[(image(small),rs(c[v])),(image(large.copy()),rs(cfg))] for v,(small,large,cfg)in frames.items()}
def fit(s,args):
    dest=N/args.out/s
    if (dest/'metrics.json').exists():return
    v=CONFIG['d_'+s];views=v['train']
    assert not set(views).intersection(v['held']+v['unused'])
    start=time.monotonic()
    p,frames=getframes(s,views,args.expand)
    views=sorted(frames)
    torch.cuda.reset_peak_memory_stats()
    base=U/'long'/s/'sam2.ply'
    m=Surface(base,p['extent'])
    lr=[.000125*p['extent'],.0028,.00018,.028,.004,.0015]
    m.setup(lr)
    torch.manual_seed(3201);rng=np.random.default_rng(3201)
    target=min(args.cap,int(m.n*args.factor))
    steps=args.steps;until=int(steps*.55);period=max(40,until//12)
    schedule=np.concatenate([rng.permutation(views)for _ in range(steps//len(views)+1)])[:steps]
    logs=[];print('start',s,len(views),m.n,steps,target,flush=True)
    for i,vw in enumerate(schedule,1):
        high=int(i%4!=0 and i>steps*.12)
        gt,cfg=frames[vw][high]
        frac=i/steps
        for j,(group,rate)in enumerate(zip(m.opt.param_groups,lr)):
            group['lr']=rate*(.018**frac if j==0 else .12+.88*(1+math.cos(math.pi*frac))/2)
        m.opt.zero_grad(set_to_none=True)
        rgb,rad,aux,uv=draw(m,cfg,i<=until)
        l1=F.l1_loss(rgb,gt)
        loss=.8*l1+.2*(1-structural(rgb,gt))
        loss.backward()
        if i<=until:m.observe(uv,rad)
        m.opt.step()
        if i<=until and i%period==0:
            m.grow(round(m.baseN*(target/m.baseN)**min(1.,i/(period*12))),lr)
        if i%250==0 or i==steps:
            assert math.isfinite(float(loss))
            rec=dict(step=i,loss=float(loss),l1=float(l1),n=m.n,elapsed=time.monotonic()-start)
            logs.append(rec);print(s,i,round(rec['elapsed'],1),m.n,round(rec['l1'],4),flush=True)
    del frames,aux,rgb,uv,m.opt
    info=m.freeze(dest,s)
    info.update(source=sha(base.read_bytes()),scene=s,steps=steps,train=views,order=sha(schedule),logs=logs,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(dest/'metrics.json',info)
    print('done',s,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    parser.add_argument('--expand',action='store_true')
    parser.add_argument('--out',default='trial')
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--factor',type=float,default=2.35)
    parser.add_argument('--cap',type=int,default=540000)
    args=parser.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.50)
    for s in args.scenes:fit(s,args);torch.cuda.empty_cache()
