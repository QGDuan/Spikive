"""Train-only per-teacher segmentation dictionaries and sparse 3D graphs.

No inherited token, adjacency, SAM annotation, time policy or gate. Shared
inputs: V5 relief XYZ order, V6 photometric surface, V8 training ray maxima,
and the RGB image corresponding to each teacher's own native feature map.

    source code/env8.sh
    "$py" -u code/native8.py
    z=decoder(sc, teacher, threads=4)
    probe7.rebind(z, probe7.assign(sc, teacher+'_full'))
    # supply a fresh gate or call joint6.probe(...,decoder=z).

Reproduction from outputs/gsn-split, with V7 weights already installed:
    bash code/extract8.sh rays8
    bash code/extract8.sh extract8 sam1
    bash code/extract8.sh extract8 sam2
    bash code/extract8.sh extract8 dinov3
    bash code/extract8.sh extract8 radio
    bash code/extract8.sh extract8_check
    OMP_NUM_THREADS=1 bash code/extract8.sh native8
    OMP_NUM_THREADS=1 bash code/extract8.sh native8_check

方法及边界
-----------
* 固定同一份重建、相机、可见性、RGB 和训练图中 2 像素采样网格的贡献峰值。
  四个教师每张训练图各自建树，无旧版 SAM 实例候选或人标。约 3072 个 RGB
  超像素只是起点，长边统一 256 像素。按每个超像素的原生特征均值归一化，
  再将特征和 Lab 分别中心化及归一总方差。拼接 [特征, 0.5 × Lab] 后，
  只在四连通邻接上以 Ward 最小合并方差准则聚合。每个初始超像素一票。
* 每个有效观测保留六个切层的归属。中间四层中，选 log(形成时簇数 /
  消失前簇数) 最大的分枝作为默认实例，平局先选细粒度。所有非空候选
  质量先验相同。该代理量表示随分区尺度变化的稳定性，不是实例真值。
* 每点 12 条几何邻边。前 4 条可独立触发，另 8 条权重为
  2048 + floor(2047 × 同组视角数 / max(1,共同可见视角数))。
  每个训练视角对同组点做固定种子随机环，每个点至多加一条满权边；
  去自环、去重取强后，每点 12 至 27 条有向连边。窗口固定为 1，
  用于考察替换候选与图的联合影响。停止概率由下游重新训练的门输出。
* 这是固定几何下重建候选和图的条件实验。原始重建历史、RGB 和可见性
  仍共享，不能据此断言在独立冷启动下的性能。相机间的伪监督也不等同于
  人工标注。所有规则与参数跨场景、跨教师一致，未按测试结果调参。

使用已有对象时 install(z, teacher) 会清空旧参数与指针。必须先后重新调用
probe7.rebind 和绑定新门才能点击。推荐 decoder 构造器，它不加载任何旧图。
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib,io,struct,json,time,os,threading,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
TMP=Path(os.getenv('GSN7_TMP','/dev/shm/gsn8'))
STORE=TMP/'native'
V6=ROOT.parent/'gsn-joint'
V5=ROOT.parent/'gsn-online'
plan=json.loads((ROOT.parent/'gsn-features/plan.json').read_text())
TEACHERS=('sam1','sam2','dinov3','radio')
LEVELS=(256,128,64,32,16,8)
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x).view('u1')).hexdigest()
def xyz(sc):
    import zstandard
    n=plan[sc]['n']
    with zipfile.ZipFile(V5/f'checkpoints/relief/{sc}.zip')as f:
        assert b'property float x\nproperty float y\nproperty float z\n'in f.read('header')
        # Read only the first three geometry channels from the transposed zstd stream.
        with f.open('columns.zst')as stream,zstandard.ZstdDecompressor().stream_reader(stream)as reader:
            geom=reader.read(n*12)
    out=np.frombuffer(geom,'u1').reshape(3,4,n).transpose(2,0,1).copy().view('<f4').reshape(n,3)
    assert np.isfinite(out).all()
    return out
def unit(a):
    a-=a.mean(0)
    return a/np.sqrt(max(np.square(a).sum()/len(a),1.e-12))
def segments(sc,teacher,v):
    import cv2
    from PIL import Image
    from input5_geometry import workspace
    from skimage.segmentation import slic
    from scipy.sparse import csr_matrix
    from sklearn.cluster import ward_tree
    with np.load(TMP/f'grids/{teacher}/{sc}/{v}.npz')as z:
        f=z['native'].astype('f4');rgb_sha=z['sha'].item()
    with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:
        rgb=np.array(im.convert('RGB'))
    assert sha(rgb)==rgb_sha
    H,W=rgb.shape[:2]
    h,w=np.rint(np.array([H,W])*(256./max(H,W))).astype(int)
    frame=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    parcel=slic(frame,n_segments=3072,compactness=14,start_label=0,max_num_iter=5)
    m=parcel.max()+1
    assert LEVELS[0]<m<65535
    ind=parcel.ravel()
    pool=csr_matrix((np.ones(h*w,'f4'),(ind,np.arange(h*w))),shape=(m,h*w))
    mass=np.bincount(ind)[:,None].astype('f4')
    assert mass.min()>=1
    # Resize full features only in small channel tiles. DINO retains all 384 channels.
    pooled=np.empty((m,len(f)),'f4')
    for a in range(0,len(f),32):
        z=cv2.resize(f[a:a+32].transpose(1,2,0),(w,h),interpolation=cv2.INTER_LINEAR)
        pooled[:,a:a+32]=(pool@z.reshape(h*w,-1))/mass
    pooled/=np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1.e-8)
    lab=cv2.cvtColor(frame.astype('f4')/255.,cv2.COLOR_RGB2Lab)
    color=(pool@lab.reshape(-1,3))/mass
    # 4:1 semantic:color variance, same per-image scaling for all teachers.
    X=np.column_stack((unit(pooled),.5*unit(color)))
    i=np.r_[parcel[1:].ravel(),parcel[:,1:].ravel()]
    j=np.r_[parcel[:-1].ravel(),parcel[:,:-1].ravel()]
    adj=csr_matrix((np.ones(len(i),'f4'),(i,j)),shape=(m,m))
    adj=adj+adj.T
    tree,nc,_,_,_=ward_tree(X,connectivity=adj,return_distance=True)
    assert nc==1
    # A stable branch survives a wide log interval in the number of clusters.
    # Choose the most persistent among four intermediate cuts. All six
    # memberships are retained so nested levels can agree across boundaries.
    death=np.ones(2*m-1)
    death[tree]=np.arange(m,1,-1)[:,None]
    birth=np.r_[np.full(m,m),np.arange(m-1,0,-1)]
    lifespan=np.log(birth/death)
    cuts=[];scores=[];offset=0
    for k in LEVELS:
        owners=np.arange(2*m-1)
        for u in range(m-k-1,-1,-1):
            left,right=tree[u]
            owners[left]=owners[right]=owners[m+u]
        roots,code=np.unique(owners[:m],return_inverse=True)
        assert len(roots)==k
        cuts.append(code+1+offset)
        scores.append(lifespan[owners[:m]])
        offset+=k
    cuts=np.array(cuts,'<u2')
    top=np.argmax(np.array(scores)[1:-1],axis=0)+1
    win=cuts[top,np.arange(m)]
    qual=np.full(offset+1,255,'u1');qual[0]=0
    bits=np.zeros((m+1,offset),'u1')
    bits[np.arange(1,m+1)[None,:],cuts-1]=1
    table=np.column_stack((np.r_[np.uint16(0),win].view('u1').reshape(-1,2),np.packbits(bits,axis=1)))
    return parcel,win,table,qual,(H,W),np.bincount(top,minlength=len(LEVELS))
def table(sc,teacher):
    n=plan[sc]['n']
    with np.load(TMP/f'rays/{sc}.npz')as d:
        xy,peak,views=d['xy'],d['peak'],d['views'].tolist()
    assert views==plan[sc]['train'] and not set(views)&set(plan[sc]['test'])
    out=io.BytesIO()
    out.write(struct.pack('<II',n,len(views)))
    winners=np.empty((len(views),n),'u2')
    counts=np.zeros(len(LEVELS),'i8')
    for k,v in enumerate(views):
        parcels,keys,dictionary,quality,(H,W),hist=segments(sc,teacher,v)
        counts+=hist
        x,y=xy[k].T
        h,w=parcels.shape
        u=((x.astype('f8')+.5)*w/W).astype('i4')
        t=((y.astype('f8')+.5)*h/H).astype('i4')
        # Same monotone opacity channel as the old camera model, regenerated
        # from raw rays. A zero-confidence point has no token membership.
        c=np.rint(peak[k]*2550.).clip(0,255).astype('u1')
        c[peak[k]<=.0005]=0
        loc=(1+parcels[t,u]).astype('<u2')
        loc[c==0]=0
        winners[k]=np.r_[np.uint16(0),keys][loc]
        out.write(struct.pack('<III',len(dictionary),len(quality),dictionary.shape[1]-2))
        for a in (quality,dictionary,loc,c):out.write(a.tobytes())
    return out.getvalue(),winners,counts
def packed(ids,weight):
    # Per-row unique adjacency with the strongest retained duplicate. Sorting
    # by packed uint32 also fixes event order across machines and workers.
    n=len(ids)
    word=(ids.astype('u4')<<12)|weight.astype('u4')
    word.sort(axis=1)
    mask=word>0
    mask[:,:-1]&=(word[:,:-1]>>12)!=(word[:,1:]>>12)
    degree=mask.sum(1,dtype='u4')
    m=int(degree.sum())
    out=np.empty(n+3+m,'<u4')
    out[:3]=n,m,0
    np.cumsum(degree,out=out[3:n+3])
    out[n+3:]=word[mask]
    assert out[n+2]==m and degree.min()>=12
    return out
def graph(points,winners):
    from scipy.spatial import cKDTree
    n=len(points);idx=np.arange(n,dtype='u4')
    assert 12<n<1<<20
    cand=cKDTree(points).query(points,k=13,workers=1)[1].astype('u4')
    # Handle coincident centers without assuming the first neighbor is self.
    keep=cand!=idx[:,None]
    keep[:,-1]=keep[:,:-1].sum(1)<12
    local=cand[keep].reshape(n,12)
    del cand,keep
    shared=np.zeros(local.shape,'u1');same=np.zeros_like(shared)
    far=np.zeros((n,len(winners)),'u4')
    rng=np.random.default_rng(8008)
    for j,key in enumerate(winners):
        k=key[local]
        shared+=((k>0)&(key[:,None]>0))
        same+=((k==key[:,None])&(k>0))
        # One directed cycle inside each nonempty winner. No self connections
        # or search through teacher-external observations.
        perm=rng.permutation(np.flatnonzero(key))
        order=perm[np.argsort(key[perm],kind='stable')]
        start=np.r_[0,np.flatnonzero(np.diff(key[order]))+1]
        succ=np.roll(order,-1);succ[np.r_[start[1:],len(order)]-1]=order[start]
        ok=succ!=order
        far[order[ok],j]=(succ[ok].astype('u4')<<12)|4095
    # Four direct nearest connections ensure local single-click initiation.
    # Other geometric neighbors sum two events unless all shared cameras agree.
    weight=2048+2047*same.astype('u4')//np.maximum(shared,1)
    weight[:,:4]=4095
    local_graph=packed(local,weight)
    remote=packed(np.column_stack((local,far>>12)),np.column_stack((weight,far&4095)))
    return local_graph,remote
def make(job):
    import cv2
    cv2.setNumThreads(1)
    sc,teacher=job
    dst=STORE/teacher;dst.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    pts=xyz(sc)
    buf,winner,hist=table(sc,teacher)
    g,r=graph(pts,winner)
    meta=dict(scene=sc,teacher=teacher,n=len(pts),xyz=sha(pts),dictionary=sha(buf),local=sha(g),remote=sha(r),
              local_edges=int(g[1]),remote_edges=int(r[1]),bytes=len(buf)+g.nbytes+r.nbytes,
              visible=int(np.count_nonzero(winner)),seconds=round(time.monotonic()-t,3))
    meta.update({f'win{k}':int(v)for k,v in zip(LEVELS,hist)})
    for k,data in (('table',buf),('local',g),('relay',r)):
        f=dst/f'{sc}.{k}'
        with f.with_suffix('.'+k+'.tmp').open('wb')as fd:fd.write(data)
        f.with_suffix('.'+k+'.tmp').replace(f)
    marker=dst/f'{sc}.ready'
    marker.with_suffix('.part').write_text(json.dumps(meta,indent=2)+'\n')
    marker.with_suffix('.part').replace(marker)
    print(sc,teacher,meta['seconds'],meta['remote_edges'],flush=True)
    return meta
def incremental(job):
    sc,teacher=job
    path=STORE/teacher/f'{sc}.ready'
    if path.is_file():
        record=json.loads(path.read_text())
        for file,key in (('table','dictionary'),('local','local'),('relay','remote')):
            assert sha(np.memmap(STORE/teacher/f'{sc}.{file}',mode='r',dtype='u1'))==record[key]
        return record
    for _ in range(900):
        if (TMP/f'grids/{teacher}/{sc}/READY').exists():break
        time.sleep(1)
    else:raise TimeoutError(job)
    return make(job)

def build(workers=5):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from table6 import write
    assert TMP.resolve()==Path('/dev/shm/gsn8')
    jobs=[(sc,name)for sc in plan for name in TEACHERS]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers)as pool:
        todo=[pool.submit(incremental,job)for job in jobs]
        for fut in as_completed(todo):
            rows.append(fut.result())

            for teacher in TEACHERS:
                if sum(r['teacher']==teacher for r in rows)==len(plan):
                    (STORE/teacher/'READY').write_text('8\n')
    assert len(rows)==len(jobs)
    for sc in plan:
        group=[r for r in rows if r['scene']==sc]
        assert len(set(r['xyz']for r in group))==len(set(r['visible']for r in group))==1
        for key in ('dictionary','remote','local'):assert len(set(r[key]for r in group))==len(TEACHERS)
    write(ROOT/'metrics/native8.csv',sorted(rows,key=lambda x:(x['scene'],x['teacher'])))
    (STORE/'READY').write_text(f'{len(rows)}\n')

def install(z,teacher):
    """Reset on a Decoder and return it unbound. Rebind before any inference."""
    import scale5
    from scale_relative import ScaleRelative
    if teacher not in TEACHERS:raise ValueError(teacher)
    sc=z.sc
    dst=STORE/teacher
    record=json.loads((dst/f'{sc}.ready').read_text())
    n=z.n
    assert record['scene']==sc and record['teacher']==teacher and record['n']==n
    assert z.surface.shape==(n,15) and z.surface.dtype==np.uint8 and z.surface.flags.c_contiguous
    if getattr(z,'ptr',None):z.lib.close6(z.ptr)
    z.ptr=None
    z.base=None
    z.trace=[]
    z.params={}
    b=(dst/f'{sc}.table').read_bytes()
    g=np.memmap(dst/f'{sc}.local',mode='r',dtype='<u4')
    r=np.memmap(dst/f'{sc}.relay',mode='r',dtype='<u4')
    assert sha(b)==record['dictionary'] and sha(g)==record['local'] and sha(r)==record['remote']
    assert int(g[0])==int(r[0])==n and len(g)==n+3+int(g[1]) and len(r)==n+3+int(r[1])
    assert struct.unpack_from('<II',b)==(n,15)
    model=np.empty((3,n),'u1')
    # One event interval of memory for all locations. Only row zero is read by pulse6.
    model[0]=1;model[1:]=50
    p=SimpleNamespace(n=n,buf=b,graph=g,remote=r,model=model)
    p.d=SimpleNamespace(**vars(p))
    s=ScaleRelative.__new__(ScaleRelative)
    s.sc=sc;s.n=n;s.k=15;s.d=p.d;s.native=scale5._native()
    s.window=model[0];s.cut=model[2];s.view_indices=np.arange(15)
    s.row=g[2:3+n];s.edges=g[3+n:]
    s.winner=np.empty((15,n),'u2');s.c=np.empty((15,n),'u1')
    s.offset=np.empty(15,'i4')
    total=0;quality=[];off=8
    for v in range(15):
        h,w,l=struct.unpack_from('<III',b,off);off+=12
        assert 1<=h<65536 and w==1+sum(LEVELS) and l==(w+6)//8
        s.offset[v]=total;total+=w
        quality.append(np.frombuffer(b,'u1',w,off));off+=w
        keys=np.ndarray((h,),'<u2',b,off,(l+2,));off+=h*(l+2)
        loc=np.frombuffer(b,'<u2',n,off);off+=2*n
        s.winner[v]=keys[loc]
        s.c[v]=np.frombuffer(b,'u1',n,off);off+=n
        assert keys[0]==0 and keys.max()<w and np.array_equal(s.c[v]>0,s.winner[v]>0)
    assert off==len(b)
    s.quality=np.concatenate(quality).astype('f8')/255.
    dummy=np.zeros(n,'f4')
    mass=np.zeros((total,2),'f4')
    s.native.pool5(b,dummy.ctypes.data,1,mass.ctypes.data)
    s.mass=mass[:,1].astype('f8')
    assert np.isfinite(s.mass).all() and not s.mass[s.offset].any()
    assert s.views[-1][-1]==len(b)
    z.p=p;z.f=s;z.native_teacher=teacher
    return z

def decoder(sc,teacher,threads=4):
    """Preferred clean initialization. Never loads the old tokens, graph, features or gate."""
    import joint6 as j
    if not 1<=threads<=16:raise ValueError('thread count')
    z=j.Decoder.__new__(j.Decoder)
    z.sc=sc;z.threads=threads;z.lock=threading.Lock()
    n=z.n=plan[sc]['n']
    with np.load(V6/f'models/surface_{sc}.npz')as data:z.surface=data['surface']
    evidence=json.loads((V6/f'models/surface_{sc}.json').read_text())
    assert sha(z.surface)==evidence['surface'] and evidence['views']==plan[sc]['train']
    z.out=np.empty((threads,n),'i4')
    z.counts=np.empty((threads,n+1,2),'u4')
    return install(z,teacher)

if __name__=='__main__':build()
