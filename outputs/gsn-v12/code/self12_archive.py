"""Checked field archive. Save, verify, or restore exact 3D self-synapses without benchmark or teacher code."""
import sys,json,os,hashlib,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRATCH=Path(os.environ.get('SELF12_ROOT','/dev/shm/gsn12/self12'))
ARCHIVE=ROOT/'metrics/self12_weights.zip'
SCENES='horse garden room truck lounge bonsai scan97 scan24'.split()
TEACHERS='sam1 sam2 dinov3 radio'.split()
KINDS=('heat24','link24','hsmall','hlarge','hwide')
def entries():
    for scene in SCENES:
        for teacher in TEACHERS:
            tag=f'{scene}_{teacher}'
            meta=json.loads((ROOT/'ply'/scene/f'{teacher}.json').read_text())
            yield tag,meta
def audit(read):
    total=0
    for tag,meta in entries():
        for kind in KINDS:
            base=kind+'/'+tag
            info=json.loads(read(base+'.json'))
            assert info['scene']==meta['scene'] and info['teacher']==meta['teacher']
            assert info['n']==meta['n'] and info['kind']==kind
            assert info['feature']==meta['feature_sha'] and info['geometry']==meta['geometry_sha']
            for ext,n,key in (('.idx',2*meta['n'],'idx'),('.aff',2048*2048,'W')):
                b=read(base+ext)
                assert len(b)==n and hashlib.sha256(b).hexdigest()==info[key]
            total+=1
    print(f'{total} verified fields; {len(KINDS)} operators x {len(SCENES)} scenes x {len(TEACHERS)} models')
def run(action):
    if action=='save':
        audit(lambda name:(SCRATCH/name).read_bytes())
        part=ARCHIVE.with_suffix('.tmp')
        with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
            for tag,_ in entries():
                for kind in KINDS:
                    for ext in ['.idx','.aff','.json']:
                        name=f'{kind}/{tag}{ext}'
                        z.writestr(name,(SCRATCH/name).read_bytes())
        with zipfile.ZipFile(part)as z:audit(z.read)
        part.replace(ARCHIVE)
    with zipfile.ZipFile(ARCHIVE)as z:
        audit(z.read)
        if action in ('restore','compare'):
            for tag,_ in entries():
                for kind in KINDS:
                    for ext in ['.idx','.aff','.json']:
                        name=f'{kind}/{tag}{ext}'
                        p=SCRATCH/name;b=z.read(name)
                        if action=='compare' or p.exists():
                            assert p.read_bytes()==b,f'field differs: {p}'
                        else:
                            p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
            audit(lambda name:(SCRATCH/name).read_bytes())
    print(ARCHIVE,ARCHIVE.stat().st_size,hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())
if __name__=='__main__':
    action=sys.argv[1]if len(sys.argv)>1 else 'verify'
    if action not in ('save','restore','compare','verify'):raise SystemExit('save | verify | restore | compare')
    run(action)
