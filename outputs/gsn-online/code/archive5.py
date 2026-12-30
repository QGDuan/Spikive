"""Lossless checkpoint packs. Rehydrate the renderer and the two pulse graphs.
The expensive intermediate training contact arrays are regenerated only for KNN.
An unpacked checkpoint is suitable for CPU/GPU projection, or for the CPU CLI.
"""
import hashlib,os,sys,json,zipfile,io,shutil,time
from pathlib import Path
import numpy as np
import zstandard as zstd
from stage5 import OUT,TMP,path_for,pref,root,net,post,SCENES,ready
STORE=OUT/'checkpoints'
def sha(data):return hashlib.sha256(data).hexdigest()
def dest(arm,sc):return STORE/arm/f'{sc}.zip'
def pack(arm,sc,replace=False):
    target=dest(arm,sc);folder=root(arm,sc)
    if target.exists() and not replace:return
    assert ready('graph',arm,sc)
    target.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(target.parent).free<750<<20:raise OSError('reserve disk')
    src=path_for(arm,sc);base=net(arm,sc)
    ply=folder/'gs_model'/f'gs_{src.name}.ply'
    meta=json.loads((folder/'success.json').read_text())
    paths=[folder/k for k in ('success.json','config.json','training.json')]
    paths.extend([src/k for k in ('meta.json','DONE','hypotheses.npz','tokens.bin','config.json')])
    paths.extend((src/'obs').glob('pick*.npz'))
    paths.extend([base/f'models/{sc}_{k}.bin' for k in ('rbf','relay','stats','trust')])
    paths.append(base/'metrics/gates.json')
    tmp=target.with_suffix('.part')
    checks={}
    with zipfile.ZipFile(tmp,'w') as out:
        for f in paths:
            content=f.read_bytes()
            name=str(f.relative_to(folder));checks[name]=sha(content)
            out.writestr(name,content,compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
        raw=ply.read_bytes()
        assert sha(raw)==meta['model_sha256']
        n=meta['n'];split=raw.index(b'end_header\n')+11
        assert len(raw)-split==440*n
        # Transpose float columns before compression so repeated frozen
        # features / unused SH channels are not stored for every child.
        matrix=np.frombuffer(raw,'<f4',offset=split).reshape(n,110)
        assert b'float semantic_0' in raw[:split]
        transposed=matrix[:,:61].T.copy().view('u1').reshape(61,n,4).transpose(0,2,1).copy()
        out.writestr('feature.zst',zstd.ZstdCompressor(level=4).compress(matrix[:,61:].copy()))
        out.writestr('header',raw[:split])
        out.writestr('columns.zst',zstd.ZstdCompressor(level=3).compress(transposed))
        out.writestr('sha256.json',json.dumps(checks,indent=2))
    with zipfile.ZipFile(tmp) as f:
        verify(f)
        assert sha(rebuild(f))==meta['model_sha256']
    tmp.replace(target)
    print('packed and verified',arm,sc,target.stat().st_size,flush=True)

def verify(z):
    checks=json.loads(z.read('sha256.json'))
    for p,h in checks.items():
        if Path(p).is_absolute() or '..' in Path(p).parts:raise ValueError('relative files only')
        if sha(z.read(p))!=h:raise ValueError('invalid data')
    return checks
def rebuild(z):
    m=json.loads(z.read('success.json'))
    a=zstd.ZstdDecompressor().decompress(z.read('columns.zst'))
    n=m['n']
    if 'feature.zst' in z.namelist():
        joined=np.empty((n,110,4),dtype='u1')
        joined[:,:61]=np.frombuffer(a,'u1').reshape(61,4,n).transpose(2,0,1)
        joined[:,61:]=np.frombuffer(zstd.ZstdDecompressor().decompress(z.read('feature.zst')),'u1').reshape(n,49,4)
        raw=z.read('header')+joined.tobytes()
    else:raw=z.read('header')+np.frombuffer(a,'u1').reshape(110,4,n).transpose(2,0,1).tobytes()
    if sha(raw)!=m['model_sha256']:raise ValueError('wrong PLY')
    return raw
def unpack(arm,sc):
    folder=root(arm,sc)
    if folder.exists():raise FileExistsError(folder)
    from plyfile import PlyData
    with zipfile.ZipFile(dest(arm,sc)) as z:
        for p in verify(z):
            f=folder/p;f.parent.mkdir(exist_ok=True,parents=True)
            f.write_bytes(z.read(p))
        src=path_for(arm,sc)
        ply=folder/'gs_model'/f'gs_{src.name}.ply'
        ply.parent.mkdir(exist_ok=True)
        ply.write_bytes(rebuild(z))
    for p in [folder/'config.json',src/'config.json']:
        cfg=json.loads(p.read_text());cfg['model']=str(ply)
        p.write_text(json.dumps(cfg,indent=2))
    (src/'net/tokens').mkdir(parents=True,exist_ok=True)
    (src/f'net/tokens/{sc}.bin').symlink_to(src/'tokens.bin')
    d=PlyData.read(ply)['vertex'].data
    f=np.stack([d[f'semantic_{i}'] for i in range(32)],1)
    xyz=np.stack([d[k] for k in 'xyz'],1)
    np.savez(src/'obs/scene.npz',xyz=xyz,f=f)
    assert sha(f)==json.loads((src/'DONE').read_text())['feature_sha256']
    print(ply)
def queue():
    jobs=[(a,s) for a in ['v5','paired'] for s in SCENES]+[(a,s) for a in ['key','input'] for s in ['horse','garden']]
    while True:
        todo=[(a,s) for a,s in jobs if not dest(a,s).exists()]
        if not todo:break
        for a,s in todo:
            if ready('graph',a,s):pack(a,s)
        time.sleep(5)
if __name__=='__main__':
    if sys.argv[1]=='queue':queue()
    elif sys.argv[1]=='pack':pack(*sys.argv[2:])
    elif sys.argv[1]=='unpack':unpack(*sys.argv[2:])
    else:raise ValueError('pack | unpack | queue')
