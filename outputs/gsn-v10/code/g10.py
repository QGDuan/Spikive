"""Independent V10 banks. Geometry and physical visibility are the only shared graph inputs."""
from g10_common import *
import click8 as cli,native8,scale5,threading
from types import SimpleNamespace
from scale_relative import ScaleRelative
def graph(adj,win):
    n=len(adj)
    shared=np.zeros(adj.shape,'u1');same=np.zeros_like(shared)
    far=np.zeros((n,len(win)),'u4')
    perm=np.argsort(np.arange(n,dtype='u4')*np.uint32(2654435761))
    for v,row in enumerate(win):
        k=row[adj]
        shared+=((k>0)&(row[:,None]>0))
        same+=((k==row[:,None])&(k>0))
        a=perm[row[perm]!=0]
        seq=a[np.argsort(row[a],kind='stable')]
        start=np.r_[0,np.flatnonzero(np.diff(row[seq]))+1]
        nxt=np.roll(seq,-1);nxt[np.r_[start[1:],len(seq)]-1]=seq[start]
        ok=nxt!=seq;far[seq[ok],v]=(nxt[ok].astype('u4')<<12)|4095
    w=2048+(same.astype('u4')*2047)//np.maximum(1,shared)
    w[:,:4]=4095
    return native8.packed(adj,w),native8.packed(np.column_stack([adj,far>>12]),np.column_stack([w,far&4095]))
def unpack(sc,t,kind):
    data=TMP/f'net/{sc}';path=data/(t+'.npz')
    if kind!='native' and (data/(t+'_'+kind+'.npz')).is_file():path=data/(t+'_'+kind+'.npz')
    wait(path)
    with np.load(data/'geo.npz')as z:c=z['c'];surface=z['surface'].T.copy();adj=z['adj']
    n=len(adj);refs=json.loads((W/f'proof/{sc}_geo.json').read_text())
    assert refs['adj']==sha(adj)and refs['c']==sha(c)and refs['surface']==sha(surface.T)
    out=io.BytesIO();out.write(struct.pack('<II',n,15))
    win=np.empty((15,n),'u2')
    off=[];quality=[];total=0
    with np.load(path)as z:
        label=z['label']
        for i in range(15):
            d=z[f'dict{i}'];q=z[f'quality{i}']
            h,s=d.shape;w=len(q)
            assert s-2==(w+6)//8 and not d[0].any() and label[i].max()<h
            win[i]=d[:,:2].copy().view('u2').ravel()[label[i]]
            assert win[i].max()<w
            out.write(struct.pack('<III',h,w,s-2))
            for arr in (q,d,label[i],c[i]):out.write(arr.tobytes())
            off.append(total);total+=w;quality.append(q)
    g,r=graph(adj,win)
    buf=out.getvalue()
    return buf,win,np.array(off,'i4'),np.concatenate(quality).astype('f8')/255.,g,r,c,surface
def load(sc,t,kind='native'):
    buf,win,off,quality,g,r,c,surface=unpack(sc,t,kind)
    n=len(c[0]);threads=4
    z=b.j.Decoder.__new__(b.j.Decoder);z.sc=sc;z.n=n;z.threads=threads;z.lock=threading.Lock()
    z.ptr=None;z.base=None;z.trace=[];z.params={};z.surface=surface
    z.out=np.empty((threads,n),'i4');z.counts=np.empty((threads,n+1,2),'u4')
    model=np.zeros((3,n),'u1');model[0]=1
    p=SimpleNamespace(n=n,buf=buf,graph=g,remote=r,model=model)
    p.d=SimpleNamespace(**vars(p))
    s=ScaleRelative.__new__(ScaleRelative)
    s.sc=sc;s.n=n;s.k=15;s.d=p.d;s.native=scale5._native()
    s.window=model[0];s.cut=model[2];s.view_indices=np.arange(15)
    s.row=g[2:3+n];s.edges=g[3+n:]
    s.winner=win;s.c=c;s.offset=off;s.quality=quality
    dummy=np.zeros(n,'f4');mass=np.zeros((len(quality),2),'f4')
    s.native.pool5(buf,dummy.ctypes.data,1,mass.ctypes.data)
    s.mass=mass[:,1].astype('f8')
    assert np.isfinite(s.mass).all()and not s.mass[s.offset].any()and s.views[-1][-1]==len(buf)
    z.p=p;z.f=s;z.prompt_teacher=t
    if kind in ('local','locrep','flow','locedge','dualtree','locbias'):
        from r10_pack import field
        f=np.ascontiguousarray(field(sc,t,n))
        rec=json.loads((H.parent/f'gsn-v9/models/general9/local/{sc}_{t}.json').read_text())
        assert sha(f)==rec['feature']
    else:
        _,a=E.restore(sc,t)
        f=np.ascontiguousarray(a[:,61:93]);del a
        assert sha(f)==E.receipt(sc,t)['feature_sha256']
    b.data.rebind(z,f)
    z.f.f.flags.writeable=False;z.frozen_sha=sha(f)
    z.meta=dict(scene=sc,teacher=t,branch=kind,n=n,feature=sha(f),dictionary=sha(buf),winners=sha(win),surface=sha(surface),visibility=sha(c),local=sha(g),relay=sha(r),nlocal=int(g[1]),nrelay=int(r[1]),window=int(model[0,0]))
    z.prompts=fast8.Anchor(z,neutral(),True)
    return z
def neutral():
    dest=W/'neutral'
    dest.mkdir(exist_ok=True)
    x=np.zeros(321,'<f4');x[16:32]=1
    f=dest/'selector.bin'
    if not f.exists():
        p=f.with_suffix(f'.{os.getpid()}.part')
        x.tofile(p);p.replace(f)
    assert np.array_equal(x,np.fromfile(f,'<f4'))
    return dest

def get_seeds(sc,t,source='fixed'):
    rows=ev.tasks(sc);v='safe_'+t if source=='safe' else 'rgb10' if source=='rgb10' else 'rgb'if source=='local'else t
    file=TMP/f'seed_{sc}_{v}.npy'
    if file.exists():seeds=np.load(file)
    else:
        if v.startswith('safe_'):
            from g10_geometry import geometry
            a,_=geometry(sc,t)
        elif v=='rgb10':
            from r10_pack import restore
            _,a=restore(sc,'safe_rgb' if v=='rgb10' else v)
        else:_,a=E.restore(sc,v)
        queries=[tuple(q[k]for k in ('src','x','y'))for q in rows]
        picks=cli.pick_maps(sc,a,queries)
        seeds=np.asarray([picks[q] for q in queries],'<i4')
        path=file.with_suffix(f'.{os.getpid()}.part')
        with path.open('wb')as f:np.save(f,seeds)
        path.replace(file)
    if source in ('rgb10','safe'):return seeds
    mode='rgb' if source=='local' else 'teacher'
    record=next(r for r in ev.read_csv(b.MET/'delivery8_audit.csv')if r['method']==t and r['scene']==sc and r['geometry']==mode)
    assert len(seeds)==len(rows)and sha(seeds)==record['seed_sha']
    return seeds

def save(sc,t,tag,ids,seeds,timings):
    dest=ROOT/f'ids/{sc}_{t}_{tag}.npz'
    with dest.with_suffix('.part').open('wb')as f:
        np.savez_compressed(f,ids=np.concatenate(ids).astype('<i4'),offsets=np.r_[0,np.cumsum([len(i)for i in ids])].astype('<i8'),seeds=seeds,
                            ms=timings[:,0],cpu_ms=timings[:,1],layers=timings[:,2].astype('<i4'),blocked=timings[:,3].astype('<i4'))
    dest.with_suffix('.part').replace(dest)

def benchmark(z,t,seeds,tag,mode=1):
    sel=[];times=[]
    z.clicks([int(seeds[0])],'joint',1,mode=mode)
    for seed in seeds:
        a=time.thread_time_ns();w=time.perf_counter_ns()
        ids=z.clicks([int(seed)],'joint',1,mode=mode)[0]
        ms=(time.perf_counter_ns()-w)/1e6;cpu=(time.thread_time_ns()-a)/1e6
        assert (seed==-1 and not len(ids))or (seed>=0 and len(ids)>0 and seed==ids[0])
        sel.append(ids)
        times.append((ms,cpu,len(z.trace[0]),int(z.trace[0][:,1].sum())))
    assert not z.f.f.flags.writeable and sha(z.f.f)==z.frozen_sha
    save(z.sc,t,tag,sel,seeds,np.asarray(times))
    return sel

def probe(kind,sc,t):
    import reliability8 as rel
    dst=TMP/f'probes/{kind}/{t}'
    dst.mkdir(parents=True,exist_ok=True)
    dest=dst/f'train6_{sc}.npz'
    if dest.is_file():return
    z=load(sc,t,kind)
    rel.bind(z)
    with tempfile.TemporaryDirectory()as td:
        b.j.probe(sc,decoder=z,dest=Path(td))
        with np.load(Path(td)/dest.name)as data:
            a=data['x']
            np.save(dst/f'amb_{sc}.npy',a[:,:,[1,6]])
            a[:,:,1]=a[:,:,0]**2
            a[:,:,6]=(a[:,:,3]>0)
            assert np.isfinite(a).all()and z.frozen_sha==sha(z.f.f)
            proof(sc,t+'_'+kind+'_edges',dict(**z.meta,examples=len(a),record=sha(a)))
            save_npz(dest,x=a,**{k:data[k]for k in ('seeds','folds','group')})
    z.prompts=None;del z;gc.collect()
    print(sc,t,kind,'ready',flush=True)
if __name__=='__main__':
    kind,sc=sys.argv[1:3]
    for t in sys.argv[3:] or T:probe(kind,sc,t)
