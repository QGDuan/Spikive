"""Experimental CUDA modes. The production loss, renderer and channel 8 are not changed here."""
import os,sys,hashlib,ctypes,subprocess,shutil,json
from pathlib import Path
D=Path(__file__).resolve().parent
R=Path(os.environ['R'])
P=Path(os.environ['PROJECT'])
HERE=R/'lab'
src='libs/non_diff_mechanism'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def transform(path,old,new):
    s=path.read_text()
    assert s.count(old)==1,(path,old)
    path.write_text(s.replace(old,new))

def build(origin):
    if HERE.exists():
        raise FileExistsError(HERE)
    (HERE/'core').mkdir(parents=True)
    shutil.copyfile(origin/'core/renderer.py',HERE/'core/renderer.py')
    shutil.copytree(origin/src,HERE/src,ignore=shutil.ignore_patterns('build','third_party','*.egg-info','__pycache__','*.so'))
    (HERE/src/'third_party').symlink_to((origin/src/'third_party').resolve(),target_is_directory=True)
    gpu=HERE/src/'cuda_rasterizer'
    # Mode 2 changes the pair multiplier to one to measure the variance
    # identity. Mode 3 is the conventional per-point cosine loss for both terms.
    transform(gpu/'auxiliary.h','// Same frozen-feature comparison',r'''
static __device__ __constant__ int mode19 = 0;
// Same frozen-feature comparison''')
    transform(gpu/'auxiliary.h','return 2.f / (1.f + expf(cos_sim_k',r'''if (mode19 == 1) return 1.f / (1.f + expf(20.f * (cosine - .5f)));
    if (mode19 >= 2) return 1.f - cosine;
    return 2.f / (1.f + expf(cos_sim_k''')
    for name in ['forward','backward']:
        f=gpu/(name+'.cu')
        transform(f,'#include "auxiliary.h"', '''#include "auxiliary.h"
extern "C" int set_MODE_loss(int x) {
    return (int)cudaMemcpyToSymbol(mode19,&x,sizeof(int));
}'''.replace('MODE',name))
        transform(f,'const float mismatch = featureMismatch(dot_norm, sqrt_f_i, sqrt_f_gt);',
                  '''const float gtLoss = featureMismatch(dot_norm, sqrt_f_i, sqrt_f_gt);
            const float mismatch = mode19 == 2 ? float(sqrt_f_gt > 0.f) : gtLoss;''')
    # Channel 8 in this lab-only module returns valid mass M and its exact gradient.
    f=gpu/'forward.cu'
    transform(f,'f_gt_dist += mismatch * w;', 'f_gt_dist += gtLoss * w;')
    transform(f,'WEIGHT_OFFSET * H * W] = WF;', 'WEIGHT_OFFSET * H * W] = valid_weight;')
    f=gpu/'backward.cu'
    transform(f,'const float dL_dgt_weight = mismatch * dL_dfgtfist;',
              '''const float dL_dgt_weight = gtLoss * dL_dfgtfist
                + (sqrt_f_i > 0.f ? dL_depths[WEIGHT_OFFSET * H * W + pix_id] : 0.f);''')
    transform(f,'const float dL_dmass = dL_depths[WEIGHT_OFFSET * H * W + pix_id];','const float dL_dmass = 0.f;')
    f=HERE/'core/renderer.py'
    transform(f,'from non_diff_mechanism import ','from fhgs19 import ')
    transform(f,"'rend_alpha': render_alpha,", "'rend_alpha': render_alpha, 'valid_mass': allmap[8:9],")
    subprocess.run(['bash',str(D/'build.sh'),'lab'],check=True)
    package=R/'fhgs19'
    package.mkdir()
    lib,=(HERE/src/'non_diff_mechanism').glob('_C*.so')
    for file in [lib,lib.with_name('__init__.py')]:
        shutil.copyfile(file,package/file.name)
    shutil.copyfile(f,R/'lab_renderer.py')
    deps=[gpu/name for name in ['auxiliary.h','forward.cu','backward.cu','rasterizer_impl.cu','backward.h']]
    info=dict(sha=digest(lib),lib=lib.name,compiled={f.name:digest(f) for f in deps+[f]},source={f.name:digest(origin/f.relative_to(HERE))for f in deps+[f]})
    (D/'metrics/kernel.json').write_text(json.dumps(info,indent=2))

def load():
    import torch
    info=json.loads((D/'metrics/kernel.json').read_text())
    lib=R/'fhgs19'/info['lib']
    assert digest(lib)==info['sha']
    assert digest(R/'lab_renderer.py')==info['compiled']['renderer.py']
    sys.path.insert(0,str(R))
    import lab_renderer
    so=ctypes.CDLL(str(lib))
    def select(mode):
        assert mode in range(4)
        torch.cuda.synchronize()
        assert not so.set_forward_loss(mode) and not so.set_backward_loss(mode)
    return select,lab_renderer.render

if __name__=='__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else P)
