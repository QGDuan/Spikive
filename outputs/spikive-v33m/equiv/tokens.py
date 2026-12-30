"""Stop after the two-way transformer. Capture three authentic MLP inputs, never calculate 2D masks."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from pathlib import Path
import os,sys,hashlib,json
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MPLCONFIGDIR']=str(Path(os.environ.get('TMPDIR',Path(__file__).resolve().parent))/'mpl')
sys.dont_write_bytecode=True
import numpy as np, torch as t
from PIL import Image
base=Path(__file__).resolve().parent;O=base.parent.parent
root=Path(os.environ.get('V33M_EQUIV_OUT',base))
code=Path(_sp_project)
sys.path[:0]=[str(code),str(code/'libs')]
from core.gsn_features.sam_family import SAM2
def hd(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for a in iter(lambda:f.read(2**20),b''):h.update(a)
    return h.hexdigest()
def stop(module,args,out):
    out=out[0][:,offset:offset+4,:]
    assert out.shape==(4,4,256)
    rows.append(out.detach().cpu().clone())
    raise Finished
class Finished(Exception):pass
def guard(event,args):
    if event=='open' and isinstance(args[0],str) and any(k in args[0] for k in ('/judge/','/timejudge/','/references/','/masks/','/masked-main/','/labels/','/predictions/','/spikive-v33m/models/')):
        raise PermissionError(args[0])
sys.addaudithook(guard)
t.set_num_threads(4)
with t.inference_mode():
    net=SAM2('cpu'); dec=net.model.sam_mask_decoder; pred=net.predictor
    check=hd(net.checkpoint)
    assert check==json.loads((O/'spikive-v33/sam/sam2/result.json').read_text())['checkpoint']
    assert not any(p.requires_grad for p in net.model.parameters())
    offset=1+int(dec.pred_obj_scores)
    plan=json.loads((O/'gsn-v35/metrics/plan.json').read_text())['d_kitchen']
    view=plan['train'][0]
    assert view not in plan['test'] and view==0
    cal=json.loads((O/'gsn-v34/current/d_kitchen/input.json').read_text())
    assert view in cal['train'] and view not in cal['held']+cal['unused']
    path=Path(f'{_sp_data}/gsn-v35/fit/rgb/d_kitchen/images_undistorted/{view}.png')
    with Image.open(path) as im:rgb=np.array(im.convert('RGB'),copy=True)
    h,w=rgb.shape[:2]
    assert hashlib.sha256(rgb).hexdigest()==cal['cameras'][str(view)]['rgb_sha']
    print('Training photo',view,w,h,'CPU',flush=True)
    rows=[]; hook=dec.transformer.register_forward_hook(stop)
    locs=t.tensor([[(x+.5)*w/4-.5,(y+.5)*h/4-.5] for y in range(4) for x in range(4)],dtype=t.float32)
    pred.set_image(rgb)
    for batch in locs.reshape(4,4,1,2):
        coord=pred._transforms.transform_coords(batch,normalize=True,orig_hw=(h,w))
        try:pred._predict(point_coords=coord,point_labels=t.ones((4,1),dtype=t.int32),multimask_output=True)
        except Finished:continue
        raise AssertionError('failed to stop at transformer')
    hook.remove()
    tokens=t.cat(rows)[:,1:4,:].contiguous();assert tokens.shape==(16,3,256)
    native=t.stack([dec.output_hypernetworks_mlps[j+1](tokens[:,j]) for j in range(3)],dim=1)
    hold=(root/'tokens.npz')
    np.savez(hold,u=tokens.numpy(),native=native.numpy(),xy=locs.numpy())
    out=dict(scene='d_kitchen',training_view=view,photo=str(path),rgb_sha=hashlib.sha256(rgb).hexdigest(),checkpoint=check,
             capture='after transformer, before upscaling and masks',inputs=hashlib.sha256(tokens.numpy()).hexdigest(),network=str(net.checkpoint),
             abs_max=tokens.abs().max().item(),shape=list(tokens.shape))
    print(out);(root/'tokens.json').write_text(json.dumps(out,indent=1)+'\n')

