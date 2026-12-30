"""Progressive re-acquisition at the sensor, preserving all previous parent addresses."""
from optimize import *
import concurrent.futures
sys.path.insert(0,str(N/'data'))
from high32 import frame

def sources(s):
    p,c=read_plan(s);cfg=CONFIG['d_'+s]
    t={i:c[i] for i in cfg['train']}
    final=read(N/'data'/('d_'+s)/'camera_final.json')
    raw={a['name'].split('.')[0] for a in c.values()}
    for k,v in final['cameras'].items():
        assert int(k)>=10000 and Path(v['raw_name']).stem not in raw
        t[int(k)]=v
    assert not set(t)&set(cfg['held']+cfg['unused'])
    return p,t
def sensor(s,t):
    def load(k):
        rgb,a=frame(s,t[k],1360)
        h,w=rgb.shape[:2]
        ow=min(w,864);oh=round(ow*h/w)
        b=dict(a,size=[ow,oh],K=[a['K'][0]*ow/w,a['K'][1]*oh/h,ow/2,oh/2])
        x=cv2.resize(rgb,(ow,oh),interpolation=cv2.INTER_AREA) if w>ow else rgb
        return k,x,b,rgb,a
    def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.uint8).permute(2,0,1).contiguous()
    batch={};h=hashlib.sha256()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for k,x,b,rgb,a in pool.map(load,sorted(t)):
            h.update(rgb)
            u=gpu(x)
            batch[k]=[(u,rs(b)),(gpu(rgb) if x is not rgb else u,rs(a))]
    return batch,h.hexdigest()

def extra(s,t,m,v31,data,dest):
    f=N/'data'/('d_'+s);g=N/'seeds_final'/s
    src=read(g/'info.json')
    assert set(src['train'])==set(t) and set(data['train'])<=set(t)
    assert src['hash']==sha((g/'rgb.npz').read_bytes())
    a=np.load(g/'rgb.npz');b=np.load(f/'extra_final.npz')
    assert set(a['view'])<=set(t) and set(b['obs_view'])<=set(t)
    # Prefer more precise stereo matches in new volumes instead of sampling old surfaces repeatedly.
    tree=cKDTree(m.base[:,:3])
    rng=np.random.default_rng(3232)
    nv=list(set(t)-set(data['train']))
    def sample(x,pitch,novel,confidence,n):
        dist,nearest=tree.query(x,workers=4)
        weight=(.2+np.minimum(dist/np.maximum(.0001,pitch),3.))*np.where(novel,3.,1.)*confidence
        keys=-np.log(rng.uniform(1e-10,1,len(x)))/np.maximum(weight,1e-5)
        return np.argsort(keys)[:n].astype('<i4')
    ix=sample(a['xyz'],a['pitch'],np.isin(a['view'],nv),np.sqrt(.1+a['score']),68000)
    offsets=b['obs_offsets'][:-1];vid=b['obs_view'][offsets]
    z=np.stack([np.array(t[k]['R']).reshape(3,3)[2] for k in vid])
    pitch=((z*b['xyz']).sum(1)+np.array([t[k]['T'][2] for k in vid]))/np.array([t[k]['K'][0]*384/t[k]['size'][0] for k in vid])
    has=np.logical_or.reduceat(np.isin(b['obs_view'],nv),offsets)
    j=sample(b['xyz'],pitch,has,1/(.5+b['error']),17000)
    q=Rotation.from_matrix(np.stack([np.array(t[k]['R']).reshape(3,3).T for k in vid[j]])).as_quat()[:,[3,0,1,2]]
    xyz=np.concatenate((a['xyz'][ix],b['xyz'][j])).astype('<f4')
    rgb=np.concatenate((a['rgb'][ix],b['rgb'][j]/255.))
    sc=np.concatenate((a['pitch'][ix],pitch[j]))
    quat=np.concatenate((a['quat'][ix],q))
    dist,par=cKDTree(v31[:,:3]).query(xyz,workers=4)
    rr=(sc*.78).clip(.00015*m.extent,.065*m.extent)
    np.savez(dest/'extra_indices.npz',stereo=ix,sparse=j)
    meta=dict(stereo=len(ix),sparse=len(j),rng=3232,anchor_q=np.quantile(dist,[.1,.5,.9,.99,1]).tolist(),
        parent_sha=sha(par.astype('<i4')),xyz_sha=sha(xyz),camera_sha=sha((f/'camera_final.json').read_bytes()),
        sparse_sha=sha((f/'extra_final.npz').read_bytes()),stereo_sha=src['hash'],added_views=len(nv),index_sha=sha((dest/'extra_indices.npz').read_bytes()))
    return xyz,rgb,rr,quat,par,meta
@torch.no_grad()
def resume(m,s,t,prev,v31,dat,dest):
    xyz,rgb,r,q,par,meta=extra(s,t,m,v31,dat,dest)
    labels=np.fromfile(prev/'parent.i32',dtype='<i4');birth=np.fromfile(prev/'birth.u8',dtype='u1')
    assert sha(labels)==dat['parent'] and sha(birth)==dat['birth'] and len(labels)==m.n==len(birth)
    assert np.array_equal(m.base[:,61:],v31[labels,61:])
    m.origin=torch.as_tensor(np.concatenate((labels,par)),device='cuda',dtype=torch.long)
    m.baseN=len(v31);m.base=v31
    n=len(xyz)
    for name,val in zip(m.variables,[tensor(xyz),tensor(((rgb-.5)/.28209479177387814)[:,None]),torch.zeros((n,15,3),device='cuda'),
             torch.full((n,1),-1.90,device='cuda'),tensor(np.log(r[:,None]).repeat(2,axis=1)),tensor(q)]):
        setattr(m,name,torch.nn.Parameter(torch.cat((getattr(m,name),val),0)))
    m.n+=n
    birth=np.concatenate((birth,np.ones(meta['stereo'],dtype='u1'),np.full(meta['sparse'],2,dtype='u1')))
    return birth,meta

def refine(s,args):
    dest=N/args.out/s
    if (dest/'metrics.json').is_file():return
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    prev=N/'fields'/s;dat=read(prev/'metrics.json')
    p,t=sources(s);views=sorted(t)
    torch.cuda.reset_peak_memory_stats()
    base=U/'long'/s/'sam2.ply';o=read(base.with_suffix('.json'))
    assert o['ply_sha']==dat['source']==sha(base.read_bytes()) and dat['cloud']==sha((prev/'sam2.ply').read_bytes())
    v31=np.memmap(base,dtype='<f4',mode='r',offset=o['header'],shape=(o['n'],110))
    m=Surface(prev/'sam2.ply',p['extent'])
    birth,extra_init=resume(m,s,t,prev,v31,dat,dest)
    frames,rgb_hash=sensor(s,t)
    lr=[.000052*p['extent'],.0029,.00016,.027,.0029,.00095]
    m.setup(lr);torch.manual_seed(3233);rng=np.random.default_rng(3233)
    steps=args.steps
    schedule=np.concatenate([rng.permutation(views) for _ in range(steps//len(views)+1)])[:steps]
    logs=[];high_n=0;hp=frames[views[0]][1][0].shape
    print('start',s,len(views),m.n,steps,hp,round(time.monotonic()-start,2),flush=True)
    for i,vw in enumerate(schedule,1):
        frac=i/steps
        # Give every camera at least one native and one high-resolution pass.
        high=int(i>len(views) and (i<=2*len(views) or i%3!=0 or frac>.80))
        high_n+=high
        gt,cfg=frames[vw][high];gt=gt.float()/255.
        for j,(group,rate)in enumerate(zip(m.opt.param_groups,lr)):
            group['lr']=rate*(.04**frac if j==0 else .16+.84*(1+math.cos(math.pi*frac))/2)
        m.opt.zero_grad(set_to_none=True)
        rgb,rad,aux,uv=draw(m,cfg)
        l1=F.l1_loss(rgb,gt)
        loss=.8*l1+.2*(1-structural(rgb,gt))
        loss.backward()
        m.opt.step()
        if i%200==0 or i==steps:
            assert math.isfinite(loss.item())
            row=dict(step=i,loss=loss.item(),l1=l1.item(),n=m.n,elapsed=time.monotonic()-start)
            logs.append(row);print(s,i,round(row['elapsed'],1),round(row['l1'],5),flush=True)
    del frames,aux,rgb,uv,m.opt
    info=m.freeze(dest,s)
    birth.tofile(dest/'birth.u8')
    info.update(source=dat['source'],prev_cloud=dat['cloud'],scene=s,steps=dat['steps']+steps,total_steps=dat['total_steps']+steps,
           train=views,order=sha(schedule),logs=logs,init=dat['init'],final_init=extra_init,birth=sha(birth),
           counts=np.bincount(birth).tolist(),peak_mib=torch.cuda.max_memory_allocated()/2**20,recipe='_final',
           fine_steps=steps,high_n=high_n,resolution=list(hp[:0:-1]),sensors=rgb_hash,elapsed=time.monotonic()-start)
    write(dest/'metrics.json',info)
    print('done',s,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    parser.add_argument('--out',default='fine')
    parser.add_argument('--steps',type=int,default=2200)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.30)
    wait=list(args.scenes)
    while wait:
        for s in wait.copy():
            if args.follow and not ((N/'fields'/s/'metrics.json').exists() and (N/'seeds_final'/s/'info.json').exists()): continue
            if args.follow and not set(read(N/'data'/('d_'+s)/'camera_final.json')['cameras'])<=set(read(N/'data/calibration.json')[s]['train']):continue
            refine(s,args);torch.cuda.empty_cache();wait.remove(s)
        if wait:time.sleep(5)

