"""Semantic *features* only. No class ID or image-space class is computed in this build."""
from native10_fetch import D,weights,digest
import sys,os,argparse,struct,json,zlib,hashlib,string
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
root=Path(__file__).resolve().parents[1]
assets=root/'ray/latent'
assets.mkdir(exist_ok=True,parents=True)
model=root/'models'
model.mkdir(exist_ok=True,parents=True)
norm=lambda x:F.normalize(x,dim=-1)
def seal(name,raw):
    packed=zlib.compress(raw,7);sha=hashlib.sha256(packed).hexdigest()
    f=name+'-'+sha[:16]+'.bin'
    (assets/f).write_bytes(packed)
    rec=dict(raw=len(raw),packed=len(packed),sha=sha,parts=['latent/'+f],kind='deflate')
    (model/(name+'.json')).write_text(json.dumps(rec))
    for p in assets.glob(name+'-*.bin'):
        if p.name!=f:p.unlink()
    return rec
def projection():
    from model7 import load
    load('radio','cpu') # validates checkpoint and the installed official package
    from radio.adaptor_generic import GenericAdaptor
    file=D/'radio'/weights['radio'][1]
    assert digest(file)==weights['radio'][3]
    with torch.serialization.safe_globals([argparse.Namespace]):
        ck=torch.load(file,mmap=True,weights_only=True,map_location='cpu')
    st=ck['state_dict']
    args=ck['args']
    assert args.teachers[1]['name']=='siglip2' and args.teachers[1]['model']=='siglip2-so400m'
    base=load_file(Path(os.environ['GSN7_IMAGE_ROOT'])/'C-RADIOv3-B/model.safetensors')
    shared={}
    for k,x in base.items():
        if k=='radio_model.summary_idxs':continue
        p=k.removeprefix('radio_model.').replace('model.','base_model.',1).replace('.grandma','.gamma')
        assert torch.equal(x,st[p]),(p,x.dtype,st[p].dtype)
        shared[k]=p
    assert len(shared)==174
    ada={k.replace('_heads.siglip2.','summary.').replace('_feature_projections.siglip2.','feature.'):v.float() for k,v in st.items() if k.startswith(('_heads.siglip2.','_feature_projections.siglip2.'))}
    head=GenericAdaptor(args,args.teachers[1],ada).head_mlp.eval().requires_grad_(False)
    (root/'metrics/native10_alignment.json').write_text(json.dumps(dict(backbone='C-RADIOv3-B',shared=shared,sha=weights['radio'][3],head=str(head)),indent=2))
    return head.cuda()
def encode_text():
    from transformers import Siglip2TextConfig,Siglip2TextModel,AutoTokenizer
    base=D/'siglip2';ck=base/weights['siglip2'][1]
    assert digest(ck)==weights['siglip2'][3]
    assert digest(base/'config.json')=='c633ddede50ec15d5818e04325bc4a5ac47c2762194a02486baee7d2a3a3dbc5'
    words=json.loads((root/'code/native10_vocab.json').read_text())
    phrases=['a photo of {}','{}','a close up of {}','a photo of the {}','a cropped photo of {}','a photo of a small {}','a photo of a large {}','a photo of one {}']
    nouns=[words[str(k)]['en'].removeprefix('a ') for k in range(1,len(words))]
    prompt=[p.format(('a ' if i in (0,1,2,4)else '')+w).translate(str.maketrans('','',string.punctuation)).lower() for w in nouns for i,p in enumerate(phrases)]
    cfg=Siglip2TextConfig(**json.loads((base/'config.json').read_text())['text_config'])
    with torch.device('meta'): net=Siglip2TextModel(cfg)
    with safe_open(ck,framework='pt',device='cpu')as f:
        state={k:f.get_tensor(k)for k in f.keys()if k.startswith('text_model.')}
        if not next(iter(net.state_dict())).startswith('text_model.'):state={k[11:]:v for k,v in state.items()}
        net.load_state_dict(state,strict=True,assign=True)
        for key,v in list(net.named_buffers()):
            if v.is_meta:
                assert key.endswith(".position_ids") and v.ndim==2,key
                net.get_submodule(key.rpartition(".")[0]).position_ids=torch.arange(v.shape[1])[None]
        net=net.eval().requires_grad_(False).to('cuda',dtype=torch.float32)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    em=[]
    for j in range(0,len(prompt),48):
        p=tok(prompt[j:j+48],padding='max_length',max_length=64,truncation=True,return_tensors='pt').to('cuda')
        em.append(norm(net(**p,return_dict=True).pooler_output))
    e=norm(torch.cat(em).reshape(len(nouns),len(phrases),1152).mean(1)).cpu().numpy()
    assert np.isfinite(e).all()
    np.savez(model/'radio_text.npz',emb=e,prompts=np.array(prompt))
    print(seal('vocabulary',e.astype('<f4').tobytes()))
def latent(sc,head):
    # No 2D classifier. Fuse the native 768-D features on the Gaussian before
    # using the non-linear RADIO summary adaptor. Pixel origin is at a corner.
    from grid7 import plan
    with np.load(D/f'rays/{sc}.npz')as r:
        peak=r['peak'];views=r['views'];xy=r['xy']
    assert list(views)==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    n=peak.shape[1];valid=peak.max(0)>0
    a=torch.zeros((n,768),device='cuda',dtype=torch.float16)
    coeff=peak/np.maximum(peak.sum(0),1e-15)
    scales=[]
    for j,v in enumerate(views):
        with np.load(D/f'grids/{sc}/{v}.npz')as g:
            grid=torch.from_numpy(g['native']).cuda().float()[None]
            h,w,_=g['rgb']
        scales.append(grid[0].flatten(1).norm(dim=0).median())
        p=torch.from_numpy((xy[j]/[w,h]*2-1).astype('f4')).cuda()
        weight=torch.from_numpy(coeff[j]).cuda()
        for first in range(0,n,32768):
            sl=slice(first,first+32768)
            x=F.grid_sample(grid,p[sl].view(1,1,-1,2),padding_mode='border',align_corners=False)[0,:,0].T
            a[sl].add_((x*weight[sl,None]).half())
    # Match the RMS scale of the native tokens instead of shrinking the MLP input.
    idx=torch.from_numpy(np.flatnonzero(valid)).cuda()
    rms=torch.stack(scales).median()
    z=torch.cat([norm(head(norm(a[i].float())*rms)).half()for i in idx.split(8192)])
    del a
    return n,idx,z
def quantize(sc,n,idx,z):
    torch.manual_seed(11)
    k=1536
    centers=z[torch.randperm(len(idx),device='cuda')[:k]].float()
    for step in range(11):
        centers=norm(centers)
        inner=centers.T.half()
        code=torch.cat([(v@inner).argmax(-1)for v in z.split(8192)])
        if step==10:break
        sums=torch.zeros_like(centers)
        for i in range(0,len(z),32768):sums.index_add_(0,code[i:i+32768],z[i:i+32768].float())
        centers=torch.where(sums.norm(dim=-1,keepdim=True)>0,sums,centers)
    # Symmetric channel quantization, keep the codebook independent of the vocabulary.
    scales=centers.abs().amax(0).clamp_min(1e-12)/127
    q=(centers/scales).round().clamp(-127,127).to(torch.int8)
    decoded=norm(q.float()*scales)
    cos=torch.cat([(z[i:i+16384].float()*decoded[code[i:i+16384]]).sum(1) for i in range(0,len(z),16384)])
    ids=np.zeros(n,'<u2');ids[idx.cpu().numpy()]=code.cpu().numpy()+1
    raw=struct.pack('<III',n,k,z.shape[1])+scales.cpu().numpy().astype('<f4').tobytes()+q.cpu().numpy().tobytes()+ids.tobytes()
    name='radio3d_'+sc
    r=seal(name,raw)
    stats=dict(scene=sc,n=n,seen=len(idx),mean_cos=float(cos.mean()),p10=float(cos.quantile(.10)),**r)
    print(stats,flush=True)
    (root/f'metrics/{name}.json').write_text(json.dumps(stats))
if __name__=='__main__':
    if sys.argv[1:]!=['text']:
        raise SystemExit('Run native10_embed.py text, then native10_final.py for the eight verified PLYs')
    torch.cuda.set_per_process_memory_fraction(.19)
    with torch.inference_mode():
        encode_text()
