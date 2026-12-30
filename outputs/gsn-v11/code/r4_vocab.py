"""Official SigLIP2-g pooler vectors for the fixed list of 159 labels.

Text-only. Uses exactly the NVIDIA v4 adaptor's lowercasing, punctuation removal
and 64-token padding. The official matched tower uses a SiglipTextModel in this
revision, even though this is the SigLIP2 family.
"""
from r4_fetchtext import *
import sys,os,string,numpy as np,torch,hashlib
from safetensors import safe_open
from transformers import SiglipTextConfig,SiglipTextModel,AutoTokenizer
from torch.nn.functional import normalize
from pathlib import Path
from r4_sem import R,out,dump
norm=lambda x:normalize(x,dim=-1)
@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.set_num_threads(3)
    metadata()
    ck=base/name
    assert fetch.digest(ck)==sha
    words=R.parent/'gsn-v10/code/native10_vocab.json'
    labels=json.loads(words.read_text())
    assert sorted(map(int,labels))==list(range(160))
    phrases=['a photo of {}','{}','a close up of {}','a photo of the {}','a cropped photo of {}','a photo of a small {}','a photo of a large {}','a photo of one {}']
    nouns=[labels[str(k)]['en'].removeprefix('a ') for k in range(1,len(labels))]
    forms=[p.format(('a ' if i in (0,1,2,4) else '')+w) for w in nouns for i,p in enumerate(phrases)]
    prompt=[' '.join(s.replace('_',' ').translate(str.maketrans('','',string.punctuation)).lower().split()) for s in forms]
    cfg=SiglipTextConfig(**json.loads((base/'config.json').read_text())['text_config'])
    assert cfg.projection_size==1536
    with torch.device('meta'):net=SiglipTextModel(cfg)
    with safe_open(ck,framework='pt',device='cpu')as f:
        state={k:f.get_tensor(k)for k in f.keys() if k.startswith('text_model.')}
        assert len(state)==438
        net.load_state_dict(state,strict=True,assign=True)
        for key,v in list(net.named_buffers()):
            if v.is_meta:
                assert key.endswith('.position_ids')and v.ndim==2
                net.get_submodule(key.rpartition('.')[0]).position_ids=torch.arange(v.shape[1])[None]
        net=net.eval().requires_grad_(False).to('cuda',dtype=torch.float32)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    em=[]
    for j in range(0,len(prompt),48):
        p=tok(prompt[j:j+48],padding='max_length',max_length=64,truncation=True,return_tensors='pt').to('cuda')
        em.append(norm(net(**p,return_dict=True).pooler_output))
    e=norm(torch.cat(em).reshape(len(nouns),len(phrases),1536).mean(1)).cpu().numpy()
    assert e.shape==(159,1536) and np.isfinite(e).all() and np.allclose(np.linalg.norm(e,axis=-1),1.)
    b=e.astype('<f4').tobytes()
    assert len(b)==976896
    cfg=dict(repo=repo[0],revision=repo[1],shard=sha,prompts=phrases,vocabulary=fetch.digest(words),tokens=64,rows=159,channels=1536,
             dtype='float32-le',sha=hashlib.sha256(b).hexdigest(),bytes=len(b),peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    dump(out/'vocabulary.json',(json.dumps(cfg,indent=2)+'\n').encode())
    dump(out/'vocabulary.bin',b)
    print(cfg)
if __name__=='__main__':run()
