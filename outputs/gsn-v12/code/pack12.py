"""Form the V12 asset set by allowlist. Do not ship shared response tables.
The legacy RGB and per-model payloads are copied bit for bit for a strict comparison."""
import os,sys,hashlib,csv,shutil,numpy as np,json,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from w10base import Pack
from p11prep import unpack as get
Z=Path(__file__).resolve().parents[1]
source=Z.parent/'gsn-v11/ray'; path=Path(os.environ.get('RAY12',Z/'ray'));dst=path/'data10'
R=Path(os.environ['R12'])
def sha(a):return hashlib.sha256(a if isinstance(a,bytes)else np.ascontiguousarray(a)).hexdigest()
def read(folder,meta):
    raw=b''.join((folder/f).read_bytes()for f in meta['parts'])
    assert sha(raw)==meta['sha'] and len(raw)==meta['packed']
    return zlib.decompress(raw)
def save(tag,b,n):
    tmp=R/'packs';tmp.mkdir(exist_ok=True)
    b.save(n,tmp,tag,7)
    m=json.loads((tmp/(tag+'.json')).read_text())
    for f in m['parts']:
        if not (dst/f).is_file():shutil.copyfile(tmp/f,dst/f)
    return m
def base(sc):
    # The base geometry producer contains *only* RGB adjacency and camera hit IDs.
    name=sc+'-geo'
    m=json.loads((Z.parent/'gsn-v11/models/base11.json').read_text())[name]
    assert set(m['map'])=={'adj'}|{k for k in m['map'] if k.startswith('pick')}
    b=Pack()
    for k,f in zip(m['map'],get(name,list(m['map']))):
        b.add(k,f)
    assert len(b.buf)==m['raw']
    return name,save(name,b,m['n'])
def net(args):
    sc,t,kind,style,levels=args
    key=sc+'-'+t;tag=sc+'_'+t
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text()); n=meta['n']
    d=R/f'learn/{kind}'
    w=np.fromfile(d/f'{tag}.aff','u1').reshape(2048,2048)
    ix=np.fromfile(d/f'{tag}.idx','<u2')
    trace=json.loads((d/f'{tag}.json').read_text())
    gate=json.loads((Z/f'models/time12/{tag}.json').read_text())
    assert gate['feature_sha']==trace['feature']==meta['feature_sha']
    assert sha(w)==trace['W'] and sha(ix)==trace['idx']
    assert len(ix)==n and ix.max()<2048 and (gate['teacher'],gate['scene'])==(t,sc)
    order,=get(sc+'-gs',['order'])
    # Reorder channels by first spatial occurrence. Undo the permutation when unpacking.
    uniq,first=np.unique(ix[order],return_index=True)
    perm=np.r_[uniq[np.argsort(first)],np.setdiff1d(np.arange(2048),uniq)].astype('u2')
    inv=np.argsort(perm).astype('u2')
    index=inv[ix[order]]
    assert np.array_equal(perm[index],ix[order])
    b=Pack();b.add('cells',index);b.add('perm',perm)
    # The release includes only learned values, never camera regions or individual events.
    q=np.rint(w[perm][:,perm]*(levels/255.)).astype('u1')
    b.add('gain',q)
    b.add('temporal',np.array(gate['w'],'<f8'))
    name=key+'-syn'
    m=save(name,b,n);m.update(teacher=t,featureSha=meta['feature_sha'],sourceW=sha(w),sourceIx=sha(ix),levels=levels,method=kind,style=style)
    return name,m
def main(kind,style,levels):
    dst.mkdir(exist_ok=True,parents=True)
    for folder in ['photos','preview','latent','vendor']:
        if not (path/folder).is_dir():shutil.copytree(source/folder,path/folder)
    for f in ['cameras9.json','examples6.json','local9.js','model11.js','latent11.js','synapse10.js','w10splat.js']:
        if not (path/f).is_file():shutil.copy2(source/f,path/f)
    boot=json.loads((source/'boot11.js').read_text().split('=',1)[1].rstrip(';\n'))
    packs=boot['packs']
    scenes=[k[:-3]for k in packs if k.endswith('-gs')]
    assert len(scenes)==8
    for key,m in list(packs.items()):
        if key.endswith('-geo'):continue
        if 'featureSha'in m:
            assert set(m['map'])=={'books','codes','readout'}
            m['mode']='learned'
        else:assert key.endswith(('-gs','-pose'))
        for file in m['parts']:
            if not (dst/file).is_file():shutil.copyfile(source/'data10'/file,dst/file)
        read(dst,m)
    with ProcessPoolExecutor(max_workers=6)as pool:
        packs.update(pool.map(base,scenes))
        packs.update(pool.map(net,[(sc,t,kind,style,levels) for sc in scenes for t in ('sam1','sam2','dinov3','radio')]))
    assert len(packs)==112
    assert len({m['sourceW']for k,m in packs.items()if k.endswith('-syn')})==32
    keep={f for m in packs.values()for f in m['parts']}
    for f in dst.glob('*.bin'):
        if f.name not in keep:f.unlink()
    (dst/'manifest.json').write_text(json.dumps(packs,separators=(',',':')))
    (path/'boot12.js').write_text('window.BOOT='+json.dumps(boot,ensure_ascii=False,separators=(',',':'))+';')
    items=[dict(cloud=k,n=m['n'],kind=m['method'],feature=m['featureSha'],code=m['sourceIx'],weight=m['sourceW'],asset=m['sha'],levels=levels,bytes=m['packed']) for k,m in packs.items() if k.endswith('-syn')]
    with (Z/'metrics/packed12.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]));out.writeheader();out.writerows(items)
    total=sum(f.stat().st_size for f in path.rglob('*')if f.is_file())
    print('static',total,'new',sum(x['bytes']for x in items),'remaining',2**28-total)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
