"""Capture source identities for inference and for training without copying dependencies."""
from fit20 import _C,NATIVE,live_render,torch,sha
from pathlib import Path
import json,sys,os,argparse
import numpy as np
J=Path(__file__).resolve().parent
O=J.parents[1]
def properties():
    import ctypes as c
    lib=c.CDLL('libnvidia-ml.so.1');device=c.c_void_p()
    assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,c.byref(device))==0
    a=c.c_int();b=c.c_int();name=c.create_string_buffer(128)
    assert lib.nvmlDeviceGetName(device,name,128)==0
    assert lib.nvmlDeviceGetCudaComputeCapability(device,c.byref(a),c.byref(b))==0
    assert lib.nvmlShutdown()==0
    return name.value.decode(),[a.value,b.value]
def record():
    core=[NATIVE/f for f in ('config/default.yaml','core/model.py','core/renderer.py','core/optimization/losses.py',
        'utils/training.py','utils/math.py','libs/non_diff_mechanism/non_diff_mechanism/__init__.py',
        'libs/non_diff_mechanism/cuda_rasterizer/forward.cu','libs/non_diff_mechanism/cuda_rasterizer/backward.cu',
        'libs/non_diff_mechanism/cuda_rasterizer/rasterizer_impl.cu','libs/non_diff_mechanism/cuda_rasterizer/config.h')]
    assert Path(live_render.__code__.co_filename).resolve()==NATIVE/'core/renderer.py'
    core.append(Path(_C.__file__).resolve())
    inputs=['v15/feature/frozen15.py','v15/code/train15.py','v15/code/data15.py','v10/code/r10_train.py',
        'v16/code/archive16.py','v16/render/train16.py','v17/rgb/directional.py','v18/rgb/pack18.py',
        'v19/fhgs/fit19.py','v20/fhgs/fit20.py','v21/fhgs/native21.py','v21/fhgs/branches21.py',
        'v21/fhgs/native_frames.py','v21/fhgs/frames21.py','v21/fhgs/export21.py','v21/fhgs/native_archive.py',
        'v22/fhgs/archive22.py','v22/fhgs/measure22.py','v22/fhgs/variation22.py','v22/fhgs/variation22.cu','v20/fhgs/base_frames.csv','v10/metrics/r10_photos.csv']
    gpu,cc=properties()
    return dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=gpu,cuda_arch=cc,
        project={str(f.relative_to(NATIVE)):sha(f.read_bytes()) for f in core},
        historical={k:sha((O/('gsn-'+k)).read_bytes()) for k in inputs})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    path=J/'dependencies.json'
    data=record()
    if a.save: path.write_text(json.dumps(data,indent=1))
    else:assert data==json.loads(path.read_text())
    print(data['gpu'],data['cuda'],data['torch'],len(data['project'])+len(data['historical']),'dependencies')
