"""Read T*alpha inside a private copy of FHGS. No source changes in the original project."""
from pathlib import Path
import ctypes,sys, subprocess, os, hashlib, json, shutil,tempfile
ROOT=Path(__file__).resolve().parents[3]/'work/interactive/corrected'
SRC=ROOT/'libs/non_diff_mechanism'
RUN=Path('/dev/shm/gsn18/rgb/compile')
OUT=Path(__file__).resolve().parent
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

prefix=r"""
struct Path18 { int pixel; int id; float w; };
struct Trace18 { int* ids; int* count; Path18* paths; int cap; };
static __device__ __constant__ Trace18 trace18 = {};
extern "C" int set18(int* ids, int* count, Path18* paths, int cap) {
    Trace18 t={ids,count,paths,cap};
    return (int)cudaMemcpyToSymbol(trace18,&t,sizeof(t));
}
__global__ void weighted18(const Path18* paths, int n, const float* cols, float* out, int mode) {
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i>=n) return;
    Path18 p=paths[i];
    int src=(mode==1)?p.id:p.pixel;
    int dst=(mode==1)?p.pixel:p.id;
    float w=p.w;
    if(mode==3) {
        atomicAdd(&out[dst*3],w);
        atomicAdd(&out[dst*3+1],w*w);
        return;
    }
    #pragma unroll
    for(int k=0;k<3;k++) atomicAdd(&out[dst*3+k],cols[src*3+k]*w);
}
extern "C" int apply18(Path18* paths,int n,float* cols,float* out,int mode) {
    if(n>0)weighted18<<<(n+255)/256,256>>>(paths,n,cols,out,mode);
    return (int)cudaGetLastError();
}
"""
capture=r"""
            if (trace18.ids) {
                int pick=trace18.ids[collected_id[j]];
                if (pick>=0) {
                    int index=atomicAdd(trace18.count,1);
                    if(index<trace18.cap) {
                        Path18 p={(int)pix_id,pick,w};
                        trace18.paths[index]=p;
                    }
                }
            }
"""
def compile_plugin():
    import torch
    assert torch.cuda.is_available()
    RUN.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=RUN) as td:
        d=Path(td)/'copy'
        shutil.copytree(SRC,d,ignore=shutil.ignore_patterns('build','third_party','__pycache__','*.so','*.egg-info'))
        (d/'third_party').symlink_to((SRC/'third_party').resolve(),target_is_directory=True)
        rel='cuda_rasterizer/forward.cu'
        f=d/rel
        s=f.read_text()
        needle='float w = alpha * T;'
        assert s.count(needle)==1 and s.count('#include "auxiliary.h"')==1
        original=digest(f)
        f.write_text(s.replace(needle,needle+capture).replace('#include "auxiliary.h"','#include "auxiliary.h"\n'+prefix))
        assert digest(SRC/rel)==original
        env=dict(os.environ)
        env.update(CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='.'.join(map(str,torch.cuda.get_device_capability())),MAX_JOBS='2',CXXFLAGS='-g0',CFLAGS='-g0')
        env['PATH']=env['CUDA_HOME']+'/bin:'+env['PATH']
        subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=d,env=env,check=True)
        dest=RUN/'paths18'
        dest.mkdir()
        wrapper=d/'non_diff_mechanism'
        binary,=wrapper.glob('_C*.so')
        for inp in (wrapper/'__init__.py',binary):
            shutil.copy2(inp,dest/inp.name)
        src=(ROOT/'core/renderer.py').read_text()
        assert src.count('from non_diff_mechanism import ')==1
        (RUN/'pathsr.py').write_text(src.replace('from non_diff_mechanism import ','from paths18 import '))
        b=dict(source=original,updated=digest(f),lib=binary.name,sha=digest(binary),torch=torch.__version__,cuda=torch.version.cuda,arch=env['TORCH_CUDA_ARCH_LIST'])
        (RUN/'build.json').write_text(json.dumps(b,indent=1))
        print(b)

def load():
    import torch
    checks=json.loads((RUN/'build.json').read_text())
    f=RUN/'paths18'/checks['lib']
    assert digest(f)==checks['sha']
    sys.path.insert(0,str(RUN))
    import pathsr
    lib=ctypes.CDLL(str(f))
    p=ctypes.c_void_p;k=ctypes.c_int
    lib.set18.argtypes=[p,p,p,k];lib.apply18.argtypes=[p,k,p,p,k]
    def trace(ids,d,m,v):
        assert ids.dtype==torch.int32 and ids.is_cuda and ids.is_contiguous() and ids.numel()==len(m._xyz)
        assert torch.cuda.current_stream()==torch.cuda.default_stream()
        with torch.no_grad():
            cap=4*1024**2
            for _ in range(2):
                count=torch.zeros(1,device=ids.device,dtype=torch.int32)
                paths=torch.empty((cap,3),device=ids.device,dtype=torch.int32)
                assert lib.set18(ids.data_ptr(),count.data_ptr(),paths.data_ptr(),cap)==0
                try:
                    out=pathsr.render(d.cam[v],m,d.pipe,d.bg)
                    n=count.item()
                finally:
                    assert lib.set18(None,None,None,0)==0
                if n<=cap:
                    return out['render'],paths[:n].clone()
                assert n<64*1024**2
                del paths,out
                cap=n
            raise RuntimeError('inconsistent count')
    def mat(paths,x,n,mode):
        assert mode in (1,2,3) and paths.dtype==torch.int32 and paths.is_contiguous() and paths.size(1)==3
        assert torch.cuda.current_stream()==torch.cuda.default_stream()
        assert x.dtype==torch.float32 and x.is_contiguous() and x.is_cuda and x.shape[-1]==3
        out=torch.zeros((n,3),device=x.device,dtype=x.dtype)
        assert lib.apply18(paths.data_ptr(),len(paths),x.data_ptr(),out.data_ptr(),mode)==0
        return out
    return trace,mat
if __name__=='__main__':compile_plugin()
