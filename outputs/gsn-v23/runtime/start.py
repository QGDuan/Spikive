"""Start one physical family field, raw rays in, ordered 3D IDs out."""
from fit23 import *
from fit23 import configure as define23
from archive16 import restore
RUNTIME=J/'runtime'
def configure(s,t,d,methods):
    src=LIVE/s/(t+'.ply')
    if not src.is_file():restore(s,t,LIVE)
    if not (R/f'stage/{s}.adj').exists()or not (R/f'stage/{s}_{t}.json').exists():
        subprocess.run(['node',X/'code/origins16.cjs',s],check=True,stdout=sys.stderr)
    rec=define23(s,t,methods,d)
    if 'U23S' in methods or 'U23P' in methods:
        path=J/f'recheck/models/{job(s,t)}.json'
        data=meta(path)
        assert rec['model23']==data['model23']and rec['feature']==data['feature']and data['teacher']==t
        rec.update(scaleS=data['scale'],modelS=sha(path.read_bytes()))
    (d/'points.ply').symlink_to(src)
    rec['header']=meta(src)['header']
    (d/'meta.json').write_text(json.dumps(rec))
