from readout import *
from context import Context,choose,DATA
from test_scene import timer,save_mask
from test_dtu import mask,refs
import ctypes as ct,subprocess,tempfile,zlib,hashlib,random
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
def native():
    with tempfile.TemporaryDirectory() as td:
        lib=Path(td)/'acc.so'
        subprocess.run(['g++','-march=native','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_name('accumulate.cpp')),'-o',str(lib)],check=True)
        fn=ct.CDLL(str(lib)).vote
        fn.argtypes=[ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p];fn.restype=ct.c_int
        return fn
class FastReadout(Context):
    def __init__(self,scene,fn):
        super().__init__(scene);self.fn=fn;self.buf=zlib.decompress((DATA/f'{scene}.bin').read_bytes())
    def votes(self,s):
        positive=np.zeros(self.n,'i4');total=np.zeros(self.n,'i4')
        k=self.fn(self.buf,s,positive.ctypes.data,total.ctypes.data)
        return positive,total,k
def clickpoints(v):
    d=cv2.distanceTransform(v.astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    y,x=np.unravel_index(d.argmax(),d.shape)
    pts=[(int(x),int(y))]
    yy,xx=np.where(d>=.4*d.max())
    for i,j in ((1,-1),(-1,1),(-1,-1),(1,1)):
        val=(xx-x)*i+(yy-y)*j
        pts.append((int(xx[val.argmax()]),int(yy[val.argmax()])))
    return pts
def fnv(ids):
    # XOR with an ID-dependent factor in sorted order for cross-platform tests.
    h=2166136261
    for x in np.sort(ids):h=((h^int(x))*16777619)&0xffffffff
    return h
@torch.no_grad()
def compute(base,only):
    from neural import pick,weights
    models=json.loads((LAB/'metrics/gates.json').read_text())
    driver=setup_device();fn=native();rr=random.Random(24)
    rows=[];dtus=[]
    for name in (['scan24','scan97'] if only else list(PAIRS)):
        r=base/'scenes'/name
        C=FastReadout(name,fn);R=Renderer(r)
        pars={k:weights(models,k,name) for k in ('pulse','near')}
        net=engine(r/'extended/ray_instant_snn.npz')
        near=engine(r/'extended/near_instant_snn.npz')
        out=LAB/'plots'/name;out.mkdir(exist_ok=True,parents=True)
        if only:
            panes=json.loads((ROOT/'code/panes.json').read_text())['test']
            a,b=23,43
            for z in csv.DictReader(open(ROOT/'metrics/dtu_pulse.csv',encoding='utf-8-sig')):
                if z['method']!='ray_instant_snn' or z['scene']!=name or int(z['view'])!=23:continue
                i,s=int(z['idx']),int(z['seed'])
                gg=C.predict(s)
                for tag,mode in [('pulse',net),('near',near)]:
                    L=variant(s,mode);F,gate=pick(L,gg,pars[tag])
                    for method,ids in [(tag,L),(tag+'_gate',F)]+([('global',np.flatnonzero(gg[0]))] if tag=='pulse' else []):
                        for t in ([23,43] if name=='scan24' else [23,43,1,14]):
                            shape=R.v[t][2],R.v[t][1]
                            gt=mask(shape,panes[str(t)][i]) if name=='scan24' else refs(t,shape)[1]
                            other=np.logical_or.reduce([mask(shape,p) for j,p in enumerate(panes[str(t)]) if j!=i]) if name=='scan24' else refs(t,shape)[2]&~gt
                            u=R.mask(t,ids)
                            dtus.append(dict(scene=name,idx=i,view=t,seed=s,x=z['x'],y=z['y'],method=method,n=len(ids),hash=fnv(ids),**gate,**score(u,gt),bleed=int((u&other).sum())))
                            if name=='scan97' or i==8:save_mask(out/f'{t}_{method}.png',u)
            persist(LAB/'metrics/final_dtu.csv',dtus);continue
        a,b=PAIRS[name]
        data=list(entries(r));other=second(r)
        pix={t:np.load(r/'obs'/f'pick{t}.npz')['ids'] for t in [a,b]}
        for reverse in [False,True]:
            src,dst=(b,a) if reverse else (a,b)
            for i,(info,gt,pts) in enumerate(data):
                if reverse and i not in other:continue
                if reverse:gt,pts,sec=other[i],clickpoints(other[i]),gt
                else:sec=other.get(i)
                for j,(x,y) in enumerate(pts):
                    s=int(pix[src][y,x])
                    def run(k):
                        ss=int(pix[src][y,x])
                        local=variant(ss,near if k.startswith('near') else net) if k!='global' else np.empty(0,'i4')
                        if k in ('pulse','near'):ids=local
                        else:
                            votes=C.predict(ss)
                            if k=='global':ids=np.flatnonzero(votes[0]).astype('i4')
                            else:ids=pick(local,votes,pars['near' if k.startswith('near') else 'pulse'])[0]
                        return R.mask(src,ids),ids
                    results=defaultdict(list);output={}
                    methods=['pulse','near','pulse_gate','near_gate','global']
                    for rep in range(8 if j==0 and not reverse else 1):
                        rr.shuffle(methods)
                        for k in methods:
                            output[k],tim=timer(lambda:run(k))
                            results[k].append(tim)
                    gg=C.predict(s)
                    if j==0:
                        ref=Context.votes(C,s)
                        assert all(np.array_equal(x,y) for x,y in zip(ref,gg[1:]))
                    for k,(u,ids) in output.items():
                        loc=output['near' if k.startswith('near') else 'pulse'][1]
                        gated,stats=pick(loc,gg,pars['near' if k.startswith('near') else 'pulse'])
                        if k.endswith('gate'):assert np.array_equal(gated,ids)
                        alt=R.mask(dst,ids)
                        ms,cpu,pc=np.median(results[k][-7:],axis=0)
                        rows.append(dict(**info,direction='B' if reverse else 'A',click=j,src=src,dst=dst,x=x,y=y,seed=s,method=k,n=len(ids),hash=fnv(ids),**stats,ms=ms,cpu_ms=cpu,cpu_pct=pc,**score(u,gt),cross=iou(alt,sec) if sec is not None else ''))
                        if j==0 and not reverse:
                            save_mask(out/f'{i}_{k}.png',u);save_mask(out/f'b{i}_{k}.png',alt)
                            if sec is not None:save_mask(out/f'b{i}_ref.png',sec)
        print(name,len(rows),flush=True);persist(LAB/'metrics/final.csv',rows)
    if not only:report([x for x in rows if x['direction']=='A'])
if __name__=='__main__':compute(Path(sys.argv[1]),len(sys.argv)>2)
