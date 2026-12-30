"""Mask-free SAM2 3D clicks. One immutable field and one state reset per request."""
from final35 import *
import argparse,json,contextlib
class Neurons:
    @t.inference_mode()
    def __init__(self,scene):
        if scene not in SCENES and scene not in plan:raise ValueError('Unknown scene')
        self.scene=scene
        ext=scene in plan
        predict.D=E if ext else D
        cfg=read(L/(f'metrics/extraFit/{scene}.json'if ext else f'metrics/bankfit/{scene}_V43.json'))
        self.e=e=Extra(scene)if ext else Current(scene)
        if e.lock!=cfg['source']:raise ValueError('Mismatched scene, graph, or sensor')
        m=cfg['training']['Joint']
        self.params=tuple(m['parameters'][k]for k in names)
        with contextlib.redirect_stdout(sys.stderr):
            self.i,_,_,self.wide,self.dst,self.weights,self.null,self.sd=response(e,dict(fit=m))
        t.cuda.synchronize()
    @t.inference_mode()
    def click(self,seed):
        if not(0<=seed<self.e.n):raise ValueError('Out of range seed')
        b,p,f,g,rho,w,h=self.params
        start=time.perf_counter()
        a,ms=prompt(self.e,self.i,seed)
        c=.5*(self.wide[seed]+self.null+self.sd)
        B=b+p*(a-c)+f*a
        B[self.e.f==0]=-1000
        selected,st=replay(seed,self.dst,16,self.weights,cpu(B),cpu(t.sigmoid(h*a)),g,rho)
        elapsed=1000*(time.perf_counter()-start)
        ids=np.flatnonzero(selected).astype('<u4')
        return ids,dict(scene=self.scene,seed=seed,n=self.e.n,observed=bool(self.e.f[seed]),selected=len(ids),bits_sha256=sha(np.packbits(selected)),query_ms=elapsed,**st)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('scene',choices=SCENES+list(plan))
    ap.add_argument('seed',nargs='*',type=int,help='Independent 0-based physical Gaussian row IDs')
    ap.add_argument('--out',type=Path)
    arg=ap.parse_args();t.cuda.set_per_process_memory_fraction(.28)
    net=Neurons(arg.scene)
    for seed in (arg.seed or map(int,sys.stdin)):
        ids,report=net.click(seed)
        if arg.out:
            arg.out.mkdir(exist_ok=True,parents=True)
            path=arg.out/f'{arg.scene}_{seed}.npy'
            if path.exists():assert np.array_equal(np.load(path,allow_pickle=False),ids)
            else:np.save(path,ids)
            report['file']=str(path)
        print(json.dumps(report,ensure_ascii=False),flush=True)
