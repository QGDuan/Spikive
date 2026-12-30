"""Build a scratch-only copy of the checked FHGS rasterizer. No edits in the checkout."""
from pathlib import Path
import sys, subprocess, os, hashlib, json, shutil

ROOT=Path(__file__).resolve().parents[3]/'work/interactive/corrected'
SRC=ROOT/'libs/non_diff_mechanism'
RUN=Path('/dev/shm/gsn17/fhgs_loss')
OUT=Path(__file__).resolve().parent
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def compile_plugin():
    import torch
    assert torch.cuda.is_available()
    d=RUN/'build_src'
    shutil.copytree(SRC,d,ignore=shutil.ignore_patterns('build','third_party','__pycache__','*.so','*.egg-info'))
    (d/'third_party').symlink_to((SRC/'third_party').resolve(),target_is_directory=True)
    original='2.f / (1.f + expf(cos_sim_k * (gt_cos_value - cos_sim_lambda)))'
    code={}
    for k in ['forward','backward']:
        rel='cuda_rasterizer/'+k+'.cu'
        f=d/rel
        s=f.read_text()
        assert s.count(original)==1 and s.count('#include "auxiliary.h"')==1
        code[k]=[digest(f)]
        prefix=r'''
static __device__ __constant__ int loss_selection = 0;
extern "C" int set_MODE_loss(int x) {
    return (int)cudaMemcpyToSymbol(loss_selection,&x,sizeof(int));
}
static __device__ __forceinline__ float mismatch17(float x){
    if(loss_selection==0) return 2.f / (1.f + expf(cos_sim_k * (x - cos_sim_lambda)));
    if(loss_selection==1) return 2.f / (1.f + expf(25.f * (x - cos_sim_lambda)));
    if(loss_selection==2) return 2.f / (1.f + expf(25.f * (x - 0.60f)));
    if(loss_selection==3) return fmaxf(0.f,1.f-x);
    if(loss_selection==4) return 2.f / (1.f + expf(100.f * (x - .60f)));
    if(loss_selection==5) return 2.f*fmaxf(0.f,1.f-x)/(fmaxf(0.f,1.f-x)+.15f);
    return 0.f;
}
'''.replace('MODE',k)
        f.write_text(s.replace(original,'mismatch17(gt_cos_value)').replace('#include "auxiliary.h"','#include "auxiliary.h"\n'+prefix))
        code[k].append(digest(f))
        assert digest(SRC/rel)==code[k][0]
    env=dict(os.environ)
    env.update(CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='.'.join(map(str,torch.cuda.get_device_capability())),MAX_JOBS='2',CXXFLAGS='-g0',CFLAGS='-g0')
    env['PATH']=env['CUDA_HOME']+'/bin:'+env['PATH']
    subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=d,env=env,check=True)
    dest=RUN/'fhgs17'
    dest.mkdir()
    wrapper=d/'non_diff_mechanism'
    binary,=wrapper.glob('_C*.so')
    for f in (wrapper/'__init__.py',binary):
        shutil.copy2(f,dest/f.name)
    src=(ROOT/'core/renderer.py').read_text()
    assert src.count('from non_diff_mechanism import ')==1
    (RUN/'lossrender.py').write_text(src.replace('from non_diff_mechanism import ','from fhgs17 import '))
    b=dict(source=code,lib=binary.name,sha=digest(binary),torch=torch.__version__,cuda=torch.version.cuda,arch=env['TORCH_CUDA_ARCH_LIST'])
    (RUN/'build.json').write_text(json.dumps(b,indent=1))
    print(b)

def load():
    import ctypes,torch
    checks=json.loads((RUN/'build.json').read_text())
    f=RUN/'fhgs17'/checks['lib']
    assert digest(f)==checks['sha']
    sys.path.insert(0,str(RUN))
    import lossrender
    lib=ctypes.CDLL(str(f))
    def switch(k):
        assert k in range(6)
        torch.cuda.synchronize()
        assert lib.set_forward_loss(k)==0 and lib.set_backward_loss(k)==0
    return switch,lossrender.render

if __name__=='__main__':
    compile_plugin()
