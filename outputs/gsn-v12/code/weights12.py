"""Keep train outputs needed for re-export and ablation, without shipping raw responses."""
from pathlib import Path
import json,sys,os,zipfile,hashlib,shutil
root=Path(__file__).resolve().parents[1]
archive=root/'models/linked12.zip'
manifest=json.loads((root/'ray/data10/manifest.json').read_text())
scratch=Path(os.environ['R12'])/'learn'
teachers=('sam1','sam2','dinov3','radio')
def paths():
    for sc in 'scan97 scan24 room garden horse truck lounge bonsai'.split():
        for t in teachers:
            name=f'{sc}_{t}'
            yield name,manifest[f'{sc}-{t}-syn']
def digest(b):return hashlib.sha256(b).hexdigest()
def verify(name,info,reader):
    for k in ('linked','linked8'):
        item=f'{k}/{name}'
        j=json.loads(reader(item+'.json'))
        assert j['feature']==info['featureSha'] and j['teacher']==info['teacher']
        assert digest(reader(item+'.idx'))==info['sourceIx']==j['idx']
        assert digest(reader(item+'.aff'))==j['W']
        if k=='linked8':
            assert info['sourceW']==j['W'] and dense==j['original']
        else:dense=j['W']
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='save':
        tmp=archive.with_suffix('.part')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3)as f:
            for name,m in paths():
                verify(name,m,lambda key:(scratch/key).read_bytes())
                for kind in ('linked','linked8','contrast','assoc'):
                    for ext in ['.idx','.aff','.json']:
                        k=kind+'/'+name+ext
                        f.write(scratch/k,k)
        tmp.replace(archive)
    with zipfile.ZipFile(archive)as f:
        for name,m in paths():verify(name,m,f.read)
        if mode=='restore':
            for k in f.namelist():
                assert k.split('/')[0] in ('linked','linked8','contrast','assoc') and len(k.split('/'))==2
                dest=scratch/k
                if dest.exists():assert dest.read_bytes()==f.read(k)
                else:
                    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(f.read(k))
    print('verified 32 raw and 32 shipped banks',archive.stat().st_size,digest(archive.read_bytes()))
