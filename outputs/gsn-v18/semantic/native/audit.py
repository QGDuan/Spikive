"""Static checkpoint and historical language-head audit. Standard library only."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, pickletools, zipfile, zlib
HERE=Path(__file__).resolve().parent
OUT=next(p for p in HERE.parents if (p/'gsn-v17/ray').is_dir())
BASE=Path.home()/'.cache/GaussianNeurons'
V11=OUT/'gsn-v11'
HEADS=V11/'models/r4sem'
sha=lambda x:hashlib.sha256(x).hexdigest()
def census(keys):
    return dict(sorted(Counter(k.split('.')[0] for k in keys).items()))
def sam(path,stem,count):
    # Inspect string opcodes in torch's ZIP metadata. Never unpickle or execute checkpoint code.
    with zipfile.ZipFile(path) as z:
        raw=z.read(next(k for k in z.namelist() if k.endswith('/data.pkl')))
    keys=[v for _,v,_ in pickletools.genops(raw) if isinstance(v,str) and v.endswith(('.weight','.bias'))]
    decoder=sorted({k.split('.')[1] for k in keys if k.startswith(stem+'.')})
    assert len(keys)==count and {'output_hypernetworks_mlps','iou_prediction_head'}<=set(decoder)
    assert ('pred_obj_score_head'in decoder)==(stem=='sam_mask_decoder')
    assert not any(x in k for k in keys for x in ('classifier','language','text_encoder','class_head'))
    return dict(file=path.name,metadataSha=sha(raw),weightBiasKeys=len(keys),roots=census(keys),decoder=decoder)
def dino(name):
    root=BASE/'image_family'/('vit_'+name+'_patch16_dinov3.lvd1689m')
    config=json.loads((root/'config.json').read_bytes())
    with (root/'model.safetensors').open('rb')as f:raw=f.read(int.from_bytes(f.read(8),'little'))
    keys=set(json.loads(raw))-{'__metadata__'}
    assert set(census(keys))=={'blocks','norm','patch_embed','cls_token','reg_token'} and config['num_classes']==0
    return dict(file=root.name,metadataSha=sha(raw),tensorKeys=len(keys),roots=census(keys),numClasses=0)
def load(root):
    boot=json.loads((root/'boot12.js').read_text().split('=',1)[1].strip().rstrip(';'))
    def blob(m,base):
        b=b''.join((base/f).read_bytes()for f in m['parts'])
        assert sha(b)==m['sha']
        x=zlib.decompress(b)
        assert len(x)==m['raw']
        return x
    def field(tag):
        m=boot['packs'][tag];x=blob(m,root/'data10')
        return {k:x[o:o+n*int(dtype[-1])]for k,(o,dtype,n,_)in m['map'].items()}
    return boot['packs'],field,blob(boot['latent']['vocabulary'],root)
def audit():
    a,x,v=load(OUT/'gsn-v14/ray');b,y,w=load(OUT/'gsn-v17/ray')
    assert v==w==(HEADS/'vocabulary.bin').read_bytes() and len(v)==159*1536*4
    index=json.loads((HEADS/'index.json').read_bytes());records={}
    assert len(index)==len({r['sha']for r in index.values()})==32
    for key,r in sorted(index.items()):
        s,t=key.split('-');old=x(key);current=y(key)
        assert r['featureSha']==a[key]['featureSha']==b[key]['featureSha'] and r['n']==a[key]['n']==b[key]['n']
        assert r['align']=='radio_v4_h_3d_siglip2_g' and old['readout']==(HEADS/(key+'.bin')).read_bytes()
        assert len(old['readout'])==264836 and sha(old['readout'])==r['sha']==a[key]['mlpSha']
        assert all(a[k]==b[k]for k in (key+'-syn',key+'-pose',s+'-gs',s+'-geo'))
        assert set(old)=={'books','codes','readout'} and all(old[k]==current[k]for k in ('books','codes'))
        assert set(current)==({'books','codes','readout'} if t=='radio'else {'books','codes'})
        if t=='radio':assert old['readout']==current['readout']
        records[key]=dict(feature=r['featureSha'],head=r['sha'],retainedV17=t=='radio',target=r['align'])
    source=[V11/'code'/k for k in ('r4_head.py','r4_sem.py','s11_mlp.py')]
    source+=[OUT/'gsn-v14/ray'/k for k in ('decode12.js','play12.js','latent11.js')]
    decoder,play,latent=[p.read_text()for p in source[-3:]]
    assert decoder.index('net=makePure11(')<decoder.index('net.head=')<decoder.index('out=net.predict(seed)')<decoder.index('pooled=pooled11(net.d.dictionary,out.ids)')
    assert 'setResult(data);describe(data)'in play and 'Latent11.match(bank,data.pooled)'in play and 'function match(bank,pooled)'in latent
    return dict(sam1=sam((Path(_sp_project) / 'libs/segment_anything/sam_vit_h_4b8939.pth'),'mask_decoder',528),
                sam2=sam(BASE/'sam/sam2.1_hiera_large.pt','sam_mask_decoder',893),dinoL=dino('large'),dinoS=dino('small'),
                vocab=sha(v),source={str(p.relative_to(OUT)):sha(p.read_bytes())for p in source},bindings=records)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true')
    result=audit();path=HERE/'audit.json'
    if parser.parse_args().record:
        with path.open('x')as f:json.dump(result,f,indent=2)
    assert json.loads(path.read_bytes())==result
    print('Verified local SAM1/SAM2/DINOv3 metadata, 32 historical bindings, 8 retained RADIO heads, 159 text vectors.')
