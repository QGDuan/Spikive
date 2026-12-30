"""Counterfactual optical interventions and independent PLY rerender. No optimizer."""
from train16 import *
CACHE=R/'crops';CACHE.mkdir(exist_ok=True)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
@torch.no_grad()
def legacy(m,ids,ax):
    # Identical IDs and axes as U16, but V15's exact split operation.
    n=len(m._xyz);j=torch.arange(n,n+len(ids),device='cuda')
    ix=torch.cat([torch.arange(n,device='cuda'),ids])
    a=m.get_opacity[ids,0];k=.8
    b=2*a/(2*k+torch.sqrt((2*k)**2-2*k*math.exp(-(.6/k)**2)*a))
    tangent=build_rotation(m._rotation[ids])[torch.arange(len(ids),device='cuda'),:,ax]
    offset=tangent*(.6*m.get_scaling[ids,ax])[:,None]
    for key in PARAMS:setattr(m,key,torch.nn.Parameter(getattr(m,key)[ix].contiguous(),requires_grad=False))
    m._semantic=m._semantic[ix].contiguous()
    m._xyz[ids]-=offset;m._xyz[n:]+=offset
    for both in (ids,j):
        m._scaling[both,ax]+=math.log(k);m._opacity[both,0]=torch.logit(b)
@torch.no_grad()
def check(sc,t,d):
    tag=job(sc,t);V16=R.parent/'ply';dst=Z/f'metrics/{tag}_rerender.csv'
    if dst.is_file() and (CACHE/f'{tag}.npz').is_file():return
    src=V/f'ply/{sc}/{t}.ply';final=V16/f'{sc}/{t}.ply'
    _,orig=ply(src);n=len(orig);_,result=ply(final);parent=np.load(final.with_suffix('.parent.npy'))
    assert len(result)==len(parent)==n+n//BUDGET
    assert np.array_equal(parent[:n],np.arange(n))and np.array_equal(result[:,61:],orig[parent,61:])
    assert np.array_equal(result[:,9:54],orig[parent,9:54])
    assert np.array_equal(result[:,3:6],orig[parent,3:6])
    assert sha(parent)==meta(final)['parent_sha']
    trial=json.loads((Z/f'metrics/{tag}_train.json').read_text())
    assert trial['result']==meta(final) and trial['source']==meta(src)
    assert trial['held']==d.held and trial['train']==d.train and set(d.held).isdisjoint(d.train)
    axes=np.load(Z/f'metrics/{tag}_axis.npy');assert sha(axes)==trial['splits'][0]['axis_sha']
    ids=torch.as_tensor(parent[n:],device='cuda',dtype=torch.long);ax=torch.as_tensor(axes,device='cuda',dtype=torch.long)
    v=min(d.held);frames={};rows=[];coverage=[]
    def view(m,label):
        measure(m,d,sc,t,label,0 if label in ('U14','LegacySplit','Split16','Clip16') else (1200 if label=='D15'else COST*2),rows)
        frame=rgb(d,m,v).clamp(0,1).permute(1,2,0)
        frames[label]=torch.round(frame*255).byte().cpu().numpy()
    for label,path in [('U14',src),('D15',BASE/f'ply/{sc}/{t}.ply'),('U16',final)]:
        assert meta(path)['ply_sha']==digest(path)
        m=from_ply(path,3);view(m,label)
        if label=='U16':
            c=torch.zeros_like(m._xyz);c[n:,0]=1;c[ids,1]=1;c[:,2]=1
            for j in d.held:
                child,retained,total=rgb(d,m,j,c)
                coverage.append(dict(scene=sc,teacher=t,view=j,points=len(parent),child_fraction=float(child.sum()/total.sum()),
                     sibling_fraction=float(retained.sum()/total.sum()),visible_over_1_255=float((child>1/255).float().mean()),
                     visible_over_005=float((child>.05).float().mean()),visible_over_010=float((child>.1).float().mean())))
        del m
    m=from_ply(src,3);legacy(m,ids,ax);view(m,'LegacySplit');del m
    m=from_ply(src,3)
    alpha=m.get_opacity[ids,0]
    index,_=split(m,ids,ax);assert np.array_equal(index.cpu().numpy(),parent)
    view(m,'Split16')
    # Analytic diagnostic only. Each Gaussian's alpha<1/255 tail loses 2 pi sigma_x sigma_y/255
    # under radial integration. Restore this missing mass ignoring clipped pair-overlap tails.
    al,ar,_,_,kx,ky,_=moments(alpha)
    delta=(2-(kx*ky).reciprocal())/(255*(1-.5*ar*math.exp(-SEP*SEP/4)))
    m._opacity[ids,0]=torch.logit(al+delta)
    view(m,'Clip16');del m
    archive=read(BASE/f'metrics/{tag}_rgb.csv')+read(Z/f'metrics/{tag}_rgb.csv')
    expected={(z['stage'],int(z['view'])):z for z in archive}
    worst=0.
    for r in rows:
        if r['stage'] in ('LegacySplit','Clip16'):continue
        x=expected[r['stage'],r['view']];assert r['points']==int(x['points'])and r['split']==x['split']
        for key in ('psnr','ssim','mae','edge_mae','coverage','alpha'):
            err=abs(float(x[key])-r[key]);worst=max(worst,err)
            assert err<1.e-4,(tag,r['stage'],r['view'],key,err)
    np.savez(CACHE/f'{tag}.npz',**frames)
    dump(Z/f'metrics/{tag}_contribution.csv',coverage)
    dump(dst,rows)
    print('VERIFIED',tag,worst,round(np.mean([q['child_fraction']for q in coverage]),5),flush=True)
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(3950*2**20/torch.cuda.get_device_properties(0).total_memory)
    for sc in sys.argv[1:] or SCENES:
        while not all((Z/f'metrics/{job(sc,t)}_train.json').exists()for t in FIELDS):time.sleep(5)
        d=prepare(sc)
        for t in FIELDS:
            check(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
