"""Pixels in the 15 original training cameras only. Measure visible T alpha per
physical child, then integrate it back to the receiver and the actual stimulus."""
from fit20 import setup,load_views,arguments,alloc,ptr,SCENES,FIELDS,job,cameras,sha,np,MIB,torch,live_render
from frames21 import model
from data15 import ply
from export21 import digest
from variation22 import Rays
from pathlib import Path
import ctypes as C,os,sys,time,json,hashlib,zstandard as zstd,gc
D=Path(__file__).resolve().parents[1]
U=Path('/dev/shm/gsn18')
Y=Path('/dev/shm/gsn23')
def js(f):return json.loads(f.read_bytes())
def gpu(x):return torch.as_tensor(x,device='cuda').contiguous()
def gather(m,d,v,root,n,a,b,active):
    args,raw=arguments(m,d,v)
    h,w=args[:2];r=Rays(*args[2:8],ptr(root))
    check=alloc(2,h,w)
    offsets=torch.zeros(1+h*w,dtype=torch.int32,device='cuda')
    act=active.int().contiguous()
    torch.cuda.synchronize()
    assert lib.contacts(h,w,a,b,r,ptr(act),ptr(offsets),None,None,None,None)==0
    out=offsets.cumsum(0,dtype=torch.int32);size=int(out[-1])
    assert 0<size<2**31
    uid=alloc(size,dtype=torch.int32);cell=torch.empty_like(uid);mw=alloc(size)
    torch.cuda.synchronize()
    assert lib.contacts(h,w,a,b,r,ptr(act),ptr(out),ptr(uid),ptr(cell),ptr(mw),ptr(check))==0
    torch.cuda.synchronize()
    da=float((check[0]-raw[0][3][1]).abs().max())
    del args,raw
    test=live_render(d.cam[v],m,d.pipe,d.bg,override_color=act[root.long()].float()[:,None].repeat(1,3))['render'][0]
    dm=float((check[1]-test).abs().max())
    assert da<2e-5 and dm<2e-5,(v,da,dm)
    total=float(check[0].double().sum())
    sel=float(test.double().sum())
    counts=torch.bincount(uid,minlength=n);assert len(counts)==n
    ends=torch.cat((counts.new_zeros(1),counts)).cumsum(0,dtype=torch.int32)
    order=torch.argsort(uid,stable=True);del uid
    cell=cell[order];mw=mw[order];del order
    # Stable fixed source order and a double-precision prefix sum.
    def segment(x):
        z=torch.cat((x.new_zeros(1),x)).cumsum(0,dtype=torch.double)[ends.long()]
        return z.diff().float()
    mass=segment(mw);energy=segment(mw.square())
    assert abs(float(mass.double().sum())-total)<3.e-6*total
    assert abs(float(mass[active].double().sum())-sel)<max(.0001,3.e-6*sel)
    return ends,cell,mw,mass,energy,dict(view=v,pixels=h*w,nnz=size,da=da,dm=dm,total=total,visible=int((mass>0).sum()),probe=sel)
def adjoint(off,cells,mw,ep,row,probs):
    a=alloc(len(ep));assert probs.is_contiguous() and probs.dtype==torch.float32
    torch.cuda.synchronize()
    assert lib.adjoint(len(ep),ptr(off),ptr(cells),ptr(mw),ptr(ep),ptr(row),probs.shape[1],ptr(probs),ptr(a))==0
    torch.cuda.synchronize()
    return a
def proportions(r):
    return r/r.sum(1,keepdim=True).clamp_min(1e-15)
@torch.no_grad()
def scene(s,t,d):
    tag=job(s,t);end=D/f'metrics/signals/{tag}.json';dst=Y/f'signals/{tag}.npz'
    if end.exists()and dst.exists():return
    stim=U/f'pulse/out/{tag}.npz'
    while not (Y/f'events/{tag}.npz').exists() or not stim.exists():time.sleep(1)
    tic=time.monotonic()
    obs=js(D/f'train/checks/{tag}.json')
    hist=js(D/f'metrics/events/{tag}.json')
    p=U/f'ply/{s}/{t}.ply';h,x=ply(p)
    prior=js(p.with_suffix('.json'));parent=np.load(p.with_suffix('.parent.npy'))
    assert digest(h,x)==prior['ply_sha'] and sha(x[:,61:93])==obs['feature'] and sha(parent)==obs['parent']
    assert set(obs['views'])==set(cameras(s)[4]) and len(obs['views'])==15 and set(obs['views'])<=set(d.train) and not d.held
    n=prior['initial'];root=gpu(parent.astype('i4'))
    assert n==hist['initial'] and np.array_equal(x[:n,61:93][parent],x[:,61:93])
    with np.load(Y/f'events/{tag}.npz')as raw:
        assert all(sha(raw[k])==v for k,v in hist['sha'].items())
        seeds,ep,row,active=[gpu(raw[k]) for k in ['seed','ep','row','active']]
    with np.load(D.parent/f'gsn-v16/compact/spread/{tag}.npz')as z:
        assert sha(z['codes'])==obs['address'];codes=gpu(z['codes'].astype('i4'))
        W=gpu(z['gain'].reshape(2048,2048)).float()[codes[seeds]]/255.
    assert torch.all(codes[row]>0)
    m=model(x);q=len(seeds);count=len(row)
    assert q==90
    full=torch.zeros(n,dtype=torch.bool,device='cuda')
    aggregate=torch.zeros((count,11),device='cuda',dtype=torch.float64)
    ee=torch.zeros(n,device='cuda');area=torch.zeros((n,15),device='cuda')
    audit=[];visible=U/'feature'
    with np.load(stim) as z:
        for j,v in enumerate(obs['views']):
            path=visible/(f'stim/{t}/{s}/{v}.npz' if t.startswith('sam') else f'grids/{t}/{s}/{v}.npy')
            assert sha(path.read_bytes())==obs['train'][j]['source']
            if t.startswith('sam'):
                with np.load(path)as src:a,b=src['signal'].shape[1],int(src['w'])
            else:_,a,b=np.load(path,mmap_mode='r').shape
            score=gpu(z[f's{j}']).float()
            bm=np.unpackbits(z[f'bits{j}'],axis=1,count=len(score));assert bm.shape==(a*b,len(score))
            masks=gpu(bm).float();del bm
            # Distinct teacher stimuli, independent of the scored SAM2 references.
            base=z[f'a{j}'];weight=z[f'm{j}']
            assert sha(base)==obs['train'][j]['response'] and sha(weight)==obs['train'][j]['mass']
            A=gpu(base).float()/255;w=gpu(weight).float()
            sim=((W*w)@A).square()/(((W.square()@w)[:,None])*(A.square().T@w)[None]).clamp_min(1e-9)
            full.zero_();full[row[(ep==j)&active.bool()]]=True
            off,cell,mw,mass,energy,stat=gather(m,d,v,root,n,a,b,full)
            area[:,j]=mass;ee+=energy
            # Exact image samples belonging to every seed. A weak sliver cannot
            # dominate a view with complete evidence.
            ranges=off[seeds].long();size=(off[seeds+1]-off[seeds]).long()
            qq=torch.repeat_interleave(torch.arange(q,device='cuda'),size)
            hit=ranges[qq]+torch.arange(len(qq),device='cuda')-(size.cumsum(0)-size)[qq]
            sfoot=torch.zeros(q*a*b,device='cuda',dtype=torch.float64)
            sfoot.scatter_add_(0,qq*a*b+cell[hit],mw[hit].double())
            base_vote=proportions(sfoot.reshape(q,a*b).float())@masks
            raw=base_vote*score
            support=raw*sim
            gain=(support.sum(1)/raw.sum(1).clamp_min(1.e-12)).clamp(0,1).sqrt()
            ys=(proportions(support)@masks.T).clamp_(0,1).contiguous()
            pos=adjoint(off,cell,mw,ep,row,ys)
            vol=mass[row];neg=(vol-pos).clamp_min(0)
            assert (pos>=0).all() and ((pos-vol)<2.e-4).all()
            # Each cell may contain a different number of raster pixels.
            yy=((torch.arange(d.gt[v].shape[1],device='cuda')*2+1)*a)//(2*d.gt[v].shape[1])
            xx=((torch.arange(d.gt[v].shape[2],device='cuda')*2+1)*b)//(2*d.gt[v].shape[2])
            npix=(torch.bincount(yy,minlength=a)[:,None]*torch.bincount(xx,minlength=b)).float().flatten()
            target=ys@npix
            def ag(x):return torch.zeros(q,dtype=torch.float64,device='cuda').scatter_add_(0,ep.long(),(x*active).double()).float()
            selected=ag(vol);inter=ag(pos);union=(target+selected-inter).clamp_min(1.)
            iou=(inter/union).clamp(0,1)
            # Expected soft-Jaccard derivative per observed ray, and weighted
            # conditional moments for cross-view uncertainty. Unknown != negative.
            src=mass[seeds];conf=gain*src/(1+src)
            ww=(conf/union)[ep]
            def add(k,val):aggregate[:,k].add_(val)
            add(0,ww*pos);add(1,ww*neg);add(2,ww*iou[ep]*neg)
            add(3,ww*pos.square()/vol.clamp_min(1.e-10));add(4,(ww*vol).square())
            add(5,(ww*vol>0).float());add(6,ww*vol*iou[ep])
            # Matched control: centre samples and original peak visibility.
            index=gpu(z[f'pos{j}']).long()
            pv=gpu(z[f'vis{j}']).float()/255.
            qa=masks[index[seeds]]*score
            support0=qa*sim
            gv=(support0.sum(1)/qa.sum(1).clamp_min(1e-12)).clamp(0,1).sqrt()
            fg=(proportions(support0)@masks.T).clamp_(0,1)
            local=fg[ep,index[row]]
            weight0=(gv*pv[seeds])[ep]*pv[row]
            add(7,weight0*local);add(8,weight0*(1-local))
            add(9,weight0*local.square());add(10,weight0.square())
            stat.update(stim=obs['train'][j]['source'],seed_observed=int((conf>0).sum()),mean_train_iou=float((conf*iou).sum()/conf.sum().clamp_min(1e-10)),
                        positive=float((ww*pos).sum()),negative=float((ww*neg).sum()))
            audit.append(stat);del off,cell,mw,masks,ys,fg
    agg=aggregate.float().cpu().numpy()
    assert np.isfinite(agg).all() and (agg>=0).all()
    # 15 bytes of quantized visible area + 1 concentration byte per mother.
    code=(torch.log2(1+area)*16).round().clamp(0,255).byte()
    strength=(255*ee/area.sum(1).clamp_min(1.e-9)).round().clamp(0,255).byte()
    table=torch.cat([code,strength[:,None]],1).contiguous().cpu().numpy()
    payload=zstd.ZstdCompressor(level=5).compress(table.tobytes())
    path=D/f'models/{tag}.optics.zst';path.write_bytes(payload)
    assert zstd.ZstdDecompressor().decompress(payload)==table.tobytes()
    out=dict(scene=s,teacher=t,feature=hist['feature'],ply=prior['ply_sha'],parent=obs['parent'],mothers=n,
             train=obs['views'],stats=audit,ledger=hist['sha'],area_sha=sha(area.cpu().numpy()),visibility=sha(table),
             payload=sha(payload),bytes=len(payload),agg=sha(agg),nrows=count,observed=int((agg[:,5]>0).sum()),
             missing=int((area.sum(1)==0).sum()),samples=int(sum(r['nnz']for r in audit)),max_alpha_error=max(r['da']for r in audit),max_selection_error=max(r['dm']for r in audit))
    with dst.with_suffix('.tmp').open('wb')as f:np.savez(f,scores=agg)
    end.write_text(json.dumps(out,indent=1))
    dst.with_suffix('.tmp').replace(dst)
    print(tag,n,count,out['observed'],out['samples'],out['max_alpha_error'],out['max_selection_error'],round(time.monotonic()-tic,2),round(torch.cuda.max_memory_allocated()/MIB),flush=True)
if __name__=='__main__':
    driver=setup();torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(4200*MIB/torch.cuda.get_device_properties(0).total_memory)
    lib=C.CDLL(os.path.join(os.environ['R'],'adjoint.so'));i,p=C.c_int,C.c_void_p
    lib.contacts.argtypes=[i,i,i,i,Rays,p,p,p,p,p,p]
    lib.adjoint.argtypes=[i,p,p,p,p,p,i,p,p]
    for t in ['dinov3','radio','sam1','sam2']:
        for s in SCENES:
            if len(sys.argv)>1 and job(s,t)!=sys.argv[1]:continue
            if (Y/f'signals/{job(s,t)}.npz').exists():continue
            data=load_views(s,False);scene(s,t,data)
            del data;gc.collect();torch.cuda.empty_cache()
