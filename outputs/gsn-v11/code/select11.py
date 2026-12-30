"""Apply the globally selected preprocessing once across all eight scenes."""
import upgrade11 as u
from upgrade11 import *
def choose(s,t):
 j=base/s/(t+'.json')
 p=j.with_suffix('.ply');v=OLD/'ply'/s/p.name
 m=json.loads(j.read_text());baseline=json.loads(v.with_suffix('.json').read_text())
 assert sha(p.read_bytes())==m['ply_sha'] and sha(v.read_bytes())==baseline['ply_sha']
 if t=='sam2':
    if not p.is_symlink():
        assert sha(source(s,t)[0].read_bytes())==m['feature_sha']
        tmp=p.with_suffix('.link');tmp.symlink_to(os.path.relpath(v,p.parent));tmp.replace(p)
    assert p.resolve()==v.resolve()
    baseline.update(backbone="SAM2.1 Hiera Large",projection="encoder+native, PCA 288->32")
    j.write_text(json.dumps(baseline,indent=2))
 else:
    field=G/f'dino11/features/{s}_LG.bin'
    ref=next(csv.DictReader((Z/f'metrics/d311_sources_{s}_LG.csv').open(encoding='utf-8-sig')))
    assert ref['mode']=='LG' and sha(field.read_bytes())==ref['sha']
    if m['feature_sha']!=ref['sha']:
        assert sha(source(s,t)[0].read_bytes())==m['feature_sha']
        src=u.source
        u.source=lambda sc,t:(field,m['backbone'],ref['sha'])
        try:
            a=p.with_suffix('.link');a.symlink_to(os.path.relpath(v,p.parent));a.replace(p)
            u.build(s,t)
        finally:u.source=src
def run():
 for t in ('sam2','dinov3'):
    for s in SCENES:choose(s,t)
 table()
if __name__=='__main__':run()
