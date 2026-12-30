"""Raw V43 and physical visibility addresses only. Forbid PLY and 32-D features in all model workers."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,sys
U=Path(__file__).resolve().parents[1]
def deny(event,args):
    if event!='open':return
    name,mode,flags=args
    if not isinstance(name,str) or flags&(os.O_WRONLY|os.O_RDWR):return
    path=name.lower()
    if path.endswith(('.ply','.gsplat')) or '/features32/'in path or ('/masked/'in path and '/outputs/'in path):
        raise PermissionError('Non-encoder input denied')
sys.addaudithook(deny)
from io30 import Current, Extra, A,H,ALL, SCENES,plan, D,V35, cpu,gpu,np,t,sha,read,rawmatch,unit
Y=Path((_sp_data + '/gsn-v35/free'))
class Original(Current):
    def __init__(self,s):
        self.s=s
        x=np.load(U/f'xyz/{s}.npy',allow_pickle=False);self.n=n=len(x)
        assert x.shape==(n,3)
        with np.load(D/f'graph/{s}_sam2.npz')as g:
            self.g=gpu(g['g'])
        m=read(D/f'graph/{s}_sam2.json')
        assert m['graph']==sha(cpu(self.g))and m['xyz']==sha(x)
        self.x=gpu(x)
        with np.load(D/f'optics/map/{s}_sam2.npz')as a:
            xy=a['xy'];peaks=a['peak'];views=a['views'];width=a['width'];height=a['height']
        tab=np.full((n,15),-1,dtype='i4')
        raw={};fpn={};tokens=[]
        for k,v in enumerate(views):
            meta=read(D/f'tokens/sam2/{s}_{v}.json')
            assert meta['teacher']=='sam2'and meta['valid_hw']==[64,64]
            info=read(V35/f'metrics/layers/{s}_{v}.json')
            a=np.load(Y/f'layers/{s}/V43_{v}.npy',allow_pickle=False)
            assert info['fpn']==meta['data_sha256'] and sha(a)==info['sha']['V43']
            tokens.append(a.reshape(4096,576));raw[str(v)]=sha(a);fpn[str(v)]=info['fpn']
            good=peaks[k]>0
            u,vv=np.floor((xy[k,good].astype('f8')+.5)*np.array([64.,64.])/np.array([width[k],height[k]])).astype('i4').T
            assert min(u.min(),vv.min())>=0 and max(u.max(),vv.max())<64
            tab[good,k]=4096*k+vv*64+u
        flags=((tab>=0)@(1<<np.arange(15,dtype='i4'))).astype('i4')
        self.obs=gpu(tab);self.f=gpu(flags)
        self.best={}
        for v in (A,H,ALL):
            z=peaks.copy();z[(v&(1<<np.arange(15)))==0]=0.
            idx=tab[np.arange(n),z.argmax(0)].copy();idx[(flags&v)==0]=-1
            self.best[v]=gpu(idx)
        self.token=gpu(np.concatenate(tokens))
        self.tap='V43';self.power=2.
        ds=[]
        for v in self.token.split(4096):
            r=t.cdist(v,v).square().mean(1)
            ds.append((r-.5*r.mean()).clamp_min(1.e-8))
        self.diag=t.cat(ds).contiguous()
        self.lock=dict(scene=s,n=n,xyz=sha(x),grid=sha(tab),flags=sha(flags),tokens=fpn,physical=sha(cpu(self.g)),raw=raw,
                       sensor=self.tap,diagonal=sha(cpu(self.diag)),token=sha(cpu(self.token)),power=self.power)
        self.tab=t.empty((15,4096,4096),device='cuda')
        for k in range(15):
            y=rawmatch(self,4096*k).relu().pow(self.power)
            p=unit(y-y.mean(1,keepdim=True));self.tab[k]=p@p.T
def scene(s):
    if s not in SCENES and s not in plan:raise ValueError('未知场景')
    e=Original(s)if s in SCENES else Extra(s)
    assert not e.token.requires_grad and e.token.shape==(61440,576)
    assert e.x.shape==(e.n,3)
    return e
