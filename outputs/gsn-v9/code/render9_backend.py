"""Isolated V9 derivative plugin for the original frozen teacher compositor.
No change to project/V8 source or to the primitive attributes. All temporary
translation units are copied into a private scratch directory. After building,
the generated extension and its Python wrappers live in V9/render/kernel.
"""
from pathlib import Path
import hashlib,os,shutil,json,sys,tempfile,subprocess,importlib.util
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]/'work/interactive/corrected'
CUDA=PROJECT/'libs/non_diff_mechanism'
OUTPUT=ROOT/'render/kernel'
TEMP=Path('/dev/shm/gsn9/render')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def replace(p,revisions):
    text=p.read_text()
    for old,new in revisions:
        if text.count(old)!=1:raise RuntimeError(f'{p} expects one occurrence of {old!r}')
        text=text.replace(old,new)
    p.write_text(text)

def build():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    TEMP.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP)as tmp:
        d=Path(tmp)/'overlay'
        shutil.copytree(CUDA,d,ignore=shutil.ignore_patterns('build','__pycache__','*.so','third_party','*.egg-info'))
        (d/'third_party').symlink_to((CUDA/'third_party').resolve(),target_is_directory=True)
        change=d/'cuda_rasterizer/backward.cu'
        wrapper=d/'non_diff_mechanism/__init__.py'
        render=d/'render9_cuda.py'
        shutil.copyfile(PROJECT/'core/renderer.py',render)
        before={str(x.relative_to(d)):sha(x)for x in (change,wrapper,render)}
        replace(change,[
            ('float last_fgt = 0;', 'float last_fgt = 0;\n    float last_vector = 0.f;'),
            ('''float dot_seg = 0.0f, dot_other = 0.0f;''','''float dot_seg = 0.0f, dot_other = 0.0f;
            float vector_grad = 0.0f;'''),
            ('dot_other += SF_other[ch] * f_i;', '''dot_other += SF_other[ch] * f_i;
                vector_grad += dL_dfeaturepixels[ch * H * W + pix_id] * f_i;'''),
            ('last_fseg += dL_seg_dweight * w;', '''last_fseg += dL_seg_dweight * w;
            // Conditional directional supervision. f_i is frozen: differentiate
            // the compositing weights only, including all occluded successors.
            dL_dalpha += T * vector_grad - last_vector / (1.f - alpha);
            last_vector += w * vector_grad;''')
        ])
        replace(wrapper,[
            ('return color, radii, depth','return color, radii, depth, feature_map'),
            ('def backward(ctx, grad_out_color, grad_radii, grad_depth):','def backward(ctx, grad_out_color, grad_radii, grad_depth, grad_feature):'),
            ('                feature_map,\n                feature_map,','                feature_map,\n                grad_feature.contiguous(),')
        ])
        replace(render,[
            ('from non_diff_mechanism import GaussianRasterizationSettings, GaussianRasterizer','from frozen9 import GaussianRasterizationSettings, GaussianRasterizer'),
            ('rendered_image, radii, allmap = rasterizer(', 'rendered_image, radii, allmap, frozen_render = rasterizer('),
            ("rets = {\"render\": rendered_image,", 'rets = {"render": rendered_image, "frozen_render": frozen_render,')
        ])
        after={str(x.relative_to(d)):sha(x)for x in (change,wrapper,render)}
        env=os.environ.copy()
        env.update(CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='.'.join(map(str,torch.cuda.get_device_capability())),MAX_JOBS='2',CXXFLAGS='-g0',CFLAGS='-g0')
        env['PATH']=env['CUDA_HOME']+'/bin:'+env['PATH']
        subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=d,env=env,check=True)
        dest=OUTPUT/'frozen9';dest.mkdir(exist_ok=True)
        lib,=wrapper.parent.glob('_C*.so')
        for src,path in [(wrapper,dest/wrapper.name),(render,OUTPUT/render.name),(lib,dest/lib.name)]:
            shutil.copy2(src,path)
        (OUTPUT/'build.json').write_text(json.dumps(dict(before=before,after=after,lib=lib.name,binary=sha(lib),torch=torch.__version__,cuda=torch.version.cuda,arch=env['TORCH_CUDA_ARCH_LIST']),indent=2))
    print('loaded standalone derivative path',OUTPUT,flush=True)

def overlay():
    meta=json.loads((OUTPUT/'build.json').read_text())
    assert sha(OUTPUT/'frozen9'/meta['lib'])==meta['binary']
    if str(OUTPUT)not in sys.path:sys.path.insert(0,str(OUTPUT))
    from render9_cuda import render
    return render
if __name__=='__main__':build()
