"""Original W14 link and multiscale graph diffusion, one frozen SAM2 field per job."""
from self12_fit import run as link
from self12_multi import run as multi
from self12_fit import base,pub,tmp,os,json,torch,sha,time,sys,np
import gc
torch.set_num_threads(1)
print(torch.__version__,torch.cuda.is_available(),os.getenv("CUDA_VISIBLE_DEVICES"),flush=True)
print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info(),flush=True)
assert torch.cuda.is_available()
torch.cuda.set_per_process_memory_fraction(3500*2**20/torch.cuda.get_device_properties(0).total_memory)
def complete(sc):
    tag=sc+'_sam2'
    work=tmp/f'{tag}_A_64.npz'
    ref=base/'contrast'/tag
    if not ref.with_suffix('.idx').is_file() or not ref.with_suffix('.json').is_file():return False
    c=np.fromfile(ref.with_suffix('.idx'),'u2')
    try:label=json.loads(ref.with_suffix('.json').read_text())
    except ValueError:return False
    meta=json.loads((pub/sc/'sam2.json').read_text())
    if not (len(c)==meta['n'] and sha(c)==label['idx']):return False
    assert c.max()<2048 and meta['feature_sha']==label['feature']
    for task in ['link24','hsmall','hmid','hlarge','hwide']:
        path=tmp/task/tag
        if not path.with_suffix('.json').exists():return True
        saved=json.loads(path.with_suffix('.json').read_text())
        if saved['idx']!=label['idx'] or saved['pool']!=sha(work.read_bytes()):return True
        if not path.with_suffix('.aff').exists() or sha(path.with_suffix('.aff').read_bytes())!=saved['W']:return True
    return None
scenes=os.environ['SEL_SC'].split()
start=time.monotonic()
with torch.no_grad():
 while scenes:
    for sc in scenes.copy():
        ok=complete(sc)
        if ok is False:continue
        if ok:
            tag=sc+'_sam2'
            print('begin',sc,round(time.monotonic()-start,3),flush=True)
            torch.cuda.reset_peak_memory_stats()
            link(sc,'sam2',24,8)
            torch.cuda.empty_cache()
            multi(sc,'sam2',(.5,4.,2.),'h')
            torch.cuda.synchronize();torch.cuda.empty_cache()
            gc.collect()
            assert complete(sc) is None
            print('complete',sc,round(time.monotonic()-start,3),flush=True)
        scenes.remove(sc)
    if scenes:
        if time.monotonic()-start>1200:raise RuntimeError('Timed out waiting for validated W14 contrast input '+str(scenes))
        time.sleep(1)
print('finished',time.monotonic()-start,flush=True)
