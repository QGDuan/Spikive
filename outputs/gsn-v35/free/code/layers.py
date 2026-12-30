"""Raw inside-encoder features. No use of segmentation model heads, masks, prompts or projected descriptors."""
from learn import *
sys.path.insert(0,str(D/'extract'))
import extract
def run():
    assert hd(extract.MODELS['sam2'][1])==extract.MODELS['sam2'][2]
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False;t.set_float32_matmul_precision('highest')
    t.cuda.set_per_process_memory_fraction(.32)
    f=extract.load('sam2','cuda')
    import inspect
    enc=inspect.getclosurevars(f).nonlocals['net'].image_encoder
    assert not enc.training and not any(v.requires_grad for v in enc.parameters())
    z={}
    def hook(i):
        def take(mod,inp,out):
            assert list(out.shape)==[1,64,64,1728]
            for k,a in zip('QKV',out[0].chunk(3,-1)):z[k+str(i)]=a
            z['N'+str(i)]=inp[0][0]
        return take
    for i in (23,33,43):enc.trunk.blocks[i].attn.qkv.register_forward_hook(hook(i))
    with t.inference_mode():
        for s in SCENES:
            path=Y/'layers'/s;path.mkdir(parents=True,exist_ok=True)
            with np.load(D/f'optics/map/{s}_sam2.npz')as m:vs=m['views']
            for v in vs:
                info=L/f'metrics/layers/{s}_{v}.json'
                if info.exists() and all((path/f'{k}_{v}.npy').exists()for k in read(info)['sha']):continue
                m=read(D/f'tokens/sam2/{s}_{v}.json')
                fpn=cpu(f(extract.rgb_of(m),m))
                assert sha(fpn)==m['data_sha256'] and len(z)==12
                data={}
                for key,a in z.items():
                    a=cpu(a)
                    assert a.dtype==np.float32 and np.isfinite(a).all()
                    np.save(path/f'{key}_{v}.npy',a)
                    data[key]=sha(a)
                save(info,dict(scene=s,view=int(v),encoder=m['weight_sha256'],image=m['source_rgb_sha256'],fpn=sha(fpn),sha=data))
            print(s,len(vs),t.cuda.max_memory_allocated()/2**30,flush=True)
if __name__=='__main__':run()
