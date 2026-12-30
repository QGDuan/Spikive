"""Form the V14 asset set by allowlist. Do not ship shared response tables.
The legacy RGB and per-model payloads are copied bit for bit for a strict comparison."""
import os,sys,hashlib,csv,shutil,numpy as np,json,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from w10base import Pack
from p11prep import unpack as get
Z=Path(__file__).resolve().parents[1]
source=Z.parent/'gsn-v13/ray'; path=Path(os.environ.get('RAY12',Z/'ray'));dst=path/'data10'
R=Path(os.environ['R12'])
OUT=Path(os.getenv('META13',str(Z)))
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
def net(args):
    sc,t,kind,style,levels=args
    key=sc+'-'+t;tag=sc+'_'+t
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text()); n=meta['n']
    d=Path(os.getenv('BANK13',str(R/'learn')))/kind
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
    end=json.loads((Z/f'models/end14/{tag}.json').read_text())
    assert end['feature']==trace['feature'] and end['adj']==gate['adj_sha'] and (end['scene'],end['teacher'])==(sc,t)
    group=os.getenv('END14','sphere')
    b.add('end14',np.array(end[group],'<f8'))
    trace.update(end=group,end_sha=sha(np.array(end[group],'<f8')))
    name=key+'-syn'
    assert trace['scene']==sc and trace['teacher']==t
    (OUT/f'models/scale14/{tag}.json').write_text(json.dumps(trace,indent=1))
    m=save(name,b,n);m.update(teacher=t,featureSha=meta['feature_sha'],sourceW=sha(w),sourceIx=sha(ix),levels=levels,method=kind,style=style)
    return name,m
def main(kind,style,levels):
    dst.mkdir(exist_ok=True,parents=True)
    (OUT/'metrics').mkdir(exist_ok=True,parents=True)
    (OUT/'models/scale14').mkdir(exist_ok=True,parents=True)
    boot=json.loads((source/'boot12.js').read_text().split('=',1)[1].rstrip(';\n'))
    packs=boot['packs']
    scenes=[k[:-3]for k in packs if k.endswith('-gs')]
    assert len(scenes)==8
    for k,m in packs.items():
        # Keep the content-addressed predecessor blobs for tabs opened before the update.
        for f in m['parts']:
            if not (dst/f).is_file():shutil.copyfile(source/'data10'/f,dst/f)
        read(dst,m)
    with ProcessPoolExecutor(max_workers=6)as pool:
        packs.update(pool.map(net,[(sc,t,kind,style,levels) for sc in scenes for t in ('sam1','sam2','dinov3','radio')]))
    assert len(packs)==112
    assert len({m['sourceW']for k,m in packs.items()if k.endswith('-syn')})==32
    for k,m in packs.items():
        read(dst,m)
        if k.endswith('-syn'):
            assert packs[k[:-4]]['featureSha']==m['featureSha']
    # Atomic writes must never overwrite a hardlinked release file.
    def write(p,s):
        tmp=p.with_suffix('.next')
        tmp.write_text(s)
        tmp.replace(p)
    write(dst/'manifest.json',json.dumps(packs,separators=(',',':')))
    write(path/'boot12.js','window.BOOT='+json.dumps(boot,ensure_ascii=False,separators=(',',':'))+';')
    items=[dict(cloud=k,n=m['n'],kind=m['method'],feature=m['featureSha'],code=m['sourceIx'],weight=m['sourceW'],asset=m['sha'],levels=levels,bytes=m['packed']) for k,m in packs.items() if k.endswith('-syn')]
    with (OUT/'metrics/packed14.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]));out.writeheader();out.writerows(items)
    total=sum(f.stat().st_size for f in path.rglob('*')if f.is_file())
    print('static',total,'new',sum(x['bytes']for x in items))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
