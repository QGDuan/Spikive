"""Token-phase controls. Pretrained upscaling, shifted phases, phase average, channel permutation, aligned joint features."""
from u11lift import *
from a11_pixels import PROJECT
from segment_anything.modeling import EncoderUpscale
base=Path(os.environ['U11'])
@torch.inference_mode()
def run():
 torch.set_num_threads(2)
 device='cuda'
 torch.cuda.set_per_process_memory_fraction(.12)
 ck=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth'
 state=torch.load(ck,weights_only=True,mmap=True,map_location='cpu')
 net=EncoderUpscale().eval().requires_grad_(False)
 net.load_state_dict({k.removeprefix('mask_decoder.'):v for k,v in state.items()if k.startswith('mask_decoder.output_upscaling.')},strict=True)
 del state
 net.to(device)
 maps=[torch.as_tensor(np.random.default_rng(11+i).permutation(256),device=device) for i in range(3)]
 records=[]
 for sc in ['scan97','horse','garden','room','truck','lounge','bonsai','scan24']:
    with np.load(tmp/f'rays/{sc}.npz')as z:peak,xy,views=z['peak'],z['xy'],z['views'].tolist()
    assert views==b.plan[sc]['train'] and not set(views)&set(b.plan[sc]['test'])
    with np.load(b.j.HERE/f'models/surface_{sc}.npz')as z:surface=z['surface'].T
    fit=np.load(H.parent/f'gsn-v9/models/general9/local/{sc}_sam1.npz')
    mu=torch.as_tensor(fit['mean']);W=torch.as_tensor(fit['W'])
    while not (base/'full'/sc/'READY').exists():time.sleep(1.)
    data={k:[]for k in ['UP','UA','R1','R2','R3','JA']};sizes=[];sim=[]
    for v in views:
        with np.load(grids/sc/f'{v}.npz')as z:
            sizes.append(z['rgb'][:2].tolist());h0=torch.tensor(z['native'],dtype=torch.float32)
        h,w=h0.shape[1:]
        e=torch.from_numpy(np.load(base/f'full/{sc}/{v}.npy'))
        assert tuple(e.shape)==(256,64,64)
        t=e[None].to(device)
        hi=net(t)[0]
        x=hi[:,:h,:w].cpu()
        agree=F.cosine_similarity(x,h0,dim=0).mean().item();assert agree>.99999,agree
        sim.append(agree)
        def store(mode,value):data[mode].append(value[:,:h,:w].half().float().cpu().contiguous())
        # Shift the 16 subpositions in every token by the same two pixels along both axes.
        block=hi.reshape(32,64,4,64,4)
        store('UP',block.roll((2,2),(2,4)).reshape_as(hi))
        store('UA',block.mean((2,4),keepdim=True).expand_as(block).reshape_as(hi))
        for i,p in enumerate(maps):store(f'R{i+1}',net(t[:,p])[0])
        # All V10 PCA weights fixed. Upsample full E to the native canvas before removing the padded band.
        coarse=proj(e.half().float(),mu[32:],W[:,32:])
        data['JA'].append(u(proj(h0,mu[:32],W[:,:32])+resize(coarse,(256,256))[:,:h,:w]))
    for mode,xs in data.items():
        a=pull(xs,sizes,peak,surface,xy);a.tofile(tmp/'features'/f'{sc}_{mode}.bin')
        records.append(dict(scene=sc,variant=mode,sha=sha(a),n=len(a),orig_vs_fp16_min_cos=min(sim)))
    write(root/'metrics/u11_phase_sources.csv',records)
    print(sc,len(records),min(sim),flush=True)
if __name__=='__main__':run()
