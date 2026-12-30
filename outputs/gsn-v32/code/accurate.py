"""A separate 1,000-step physical sensor pass. Every source and camera is recorded."""
from optics32 import *
import concurrent.futures,shutil
def inputs(s,dest):
    p,t=prepare(s,True)
    h=CONFIG['d_'+s]
    assert not set(t)&set(h['held']+h['unused'])
    def f(v):
        img,c=sensor(s,t[v],1920)
        w,r=c['size']
        ow=min(w,864);oh=round(r*ow/w)
        small=cv2.resize(img,(ow,oh),interpolation=cv2.INTER_AREA)
        sc=dict(c,size=[ow,oh],K=[c['K'][0]*ow/w,c['K'][1]*oh/r,ow/2,oh/2])
        return v,small,sc,img,c
    def batch(x,c):return torch.as_tensor(x,dtype=torch.uint8,device='cuda').permute(2,0,1).contiguous(),rs(c)
    frames={};info={}
    with concurrent.futures.ThreadPoolExecutor(4)as pool:
        for v,x,sm,y,c in pool.map(f,sorted(t)):
            frames[v]=[batch(x,sm),batch(y,c)]
            info[v]=c
    assert len({x['file_sha']for x in info.values()})==len(info)
    spec=dict(scene=s,cameras=info,train=sorted(t),held=h['held'],unused=h['unused'],max_width=1920,
       calibration=sha((L/'radial.json' if istt(s) else L/'align'/s/'camera.json').read_bytes()))
    write(dest/'input.json',spec)
    return p,frames
def update(s,steps):
    d=N/'accurate'/s;d.mkdir(exist_ok=True,parents=True)
    if (d/'metrics.json').exists():return
    prev=N/'fine'/s;meta=read(prev/'metrics.json')
    t0=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    p,frames=inputs(s,d);views=sorted(frames)
    m=Surface(prev/'sam2.ply',p['extent'])
    base=U/'long'/s/'sam2.ply';r=read(base.with_suffix('.json'))
    labels=np.fromfile(prev/'parent.i32',dtype='<i4')
    assert sha(labels)==meta['parent'] and len(labels)==m.n
    m.origin=torch.as_tensor(labels.astype('i8'),device='cuda')
    m.baseN=r['n'];m.base=np.memmap(base,dtype='<f4',mode='r',offset=r['header'],shape=(r['n'],110))
    lr=[.000034*p['extent'],.002,.000102,.017,.0019,.0007]
    m.setup(lr)
    rng=np.random.default_rng(3271)
    schedule=np.concatenate([rng.permutation(views)for _ in range(steps//len(views)+1)])[:steps]
    logs=[];high_n=0
    hp=list(frames[views[0]][1][0].shape[:0:-1])
    print('start',s,len(views),m.n,steps,hp,round(time.monotonic()-t0,1),flush=True)
    for i,v in enumerate(schedule,1):
        high=int(i>len(views) and (i<=2*len(views)or i%4!=0))
        high_n+=high
        x,cfg=frames[v][high];gt=x.float()/255.
        for j,(g,rate)in enumerate(zip(m.opt.param_groups,lr)):
            g['lr']=rate*(.08**(i/steps)if j==0 else .15+.85*(1+math.cos(math.pi*i/steps))/2)
        m.opt.zero_grad(set_to_none=True)
        y,rad,aux,uv=draw(m,cfg)
        l1=F.l1_loss(y,gt)
        loss=.8*l1+.2*(1-structural(y,gt))
        loss.backward();m.opt.step()
        if i%200==0 or i==steps:
            assert math.isfinite(loss.item())
            logs.append(dict(step=i,loss=loss.item(),l1=l1.item(),elapsed=time.monotonic()-t0))
            print(s,i,round(logs[-1]['elapsed'],1),round(l1.item(),5),flush=True)
    del frames,aux,y,uv,m.opt
    state=m.freeze(d,s)
    assert state['parent']==meta['parent']
    for file in ('birth.u8','extra_indices.npz'):shutil.copyfile(prev/file,d/file)
    info=dict(meta,**state)
    info.update(plus_cloud=meta['cloud'],steps=meta['steps']+steps,total_steps=meta['total_steps']+steps,
                train=views,order=sha(schedule),sensor_steps=steps,logs=logs,recipe='accurate',input_sha=sha((d/'input.json').read_bytes()),
                sensors=sha((d/'input.json').read_bytes()),resolution=hp,high_n=high_n,peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-t0)
    write(d/'metrics.json',info)
    print('done',s,round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--follow',action='store_true')
    a.add_argument('--scenes',nargs='+',default=SCENES,choices=SCENES)
    args=a.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.28)
    wait=list(args.scenes)
    while wait:
        for s in wait.copy():
            if (N/'fine'/s/'metrics.json').exists()and verified(s):
                update(s,1000);wait.remove(s);torch.cuda.empty_cache()
        if not args.follow:break
        if wait:time.sleep(6)

