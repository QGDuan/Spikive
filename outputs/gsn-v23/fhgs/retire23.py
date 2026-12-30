"""Retire only validated private snapshots. Immutable inference archives and upstream caches stay intact."""
from pathlib import Path
import json,hashlib,os,csv,ast
import torch
from seal23 import seal,MODES,digest,J
R=Path(os.environ['R'])
assert R==R.resolve()==Path('/dev/shm/gsn23/fhgs')
def check_terminal():
    proofs={};assets=[]
    for mode in MODES:
        token=seal(mode)
        n=32 if mode=='FrozenShort'else 2
        for group in ['models','head','replay','color','measure']:
            assert len(list((J/group/mode).glob('*.json')))==n
        for score in sorted((J/'measure'/mode).glob('*.json')):
            result=json.loads(score.read_text())
            assert result['lock']==token and result['measure']==digest(score.with_suffix('.csv'))
            recovery=json.loads((J/'replay'/mode/score.name).read_text())
            assert result['native']==recovery['Native23'] and result['frozen']==recovery['frozen']
    for s in ('horse','scan97'):
        p=R/'tmp'/(s+'_sam1.pth')
        a=torch.load(p,map_location='cpu',weights_only=True)
        m=J/'metrics'/(s+'_sam1.json')
        info=json.loads(m.read_text())
        assert info.pop('trajectory')==digest(m.with_suffix('.csv'))
        assert info==a['meta'] and a['last']==30000 and a['active']==info['scheduled']
        assert int(a['opt']['state'][0]['step'])==29999
        assert all(torch.isfinite(x).all()for x in (a['z'],*a['opt']['state'][0].values()))
        for mode,f in info['exports'].items():
            assert f==json.loads((J/'models'/mode/m.name).read_text())['export']
        rows=list(csv.DictReader(m.with_suffix('.csv').open(encoding='utf-8-sig')))
        assert len(rows)==len(a['rows'])==302
        for u,v in zip(a['rows'],rows):
            assert all(float(u[k])==float(v[k])for k in v)
        repeated={}
        log=(J/'logs'/(s+'.log')).read_text().splitlines()
        saved={}
        for line in log:
            if not line.startswith(s+"_sam1 {"):continue
            event=ast.literal_eval(line.split(' ',1)[1])
            key=event['step']
            if key in saved:
                dif={k:abs(val-saved[key][k])for k,val in event.items()if k not in ('peak_mib','seconds')}
                repeated[key]=dif
            saved[key]=event
        proofs[s]=dict(checkpoint=digest(p),bytes=p.stat().st_size,iterations=a['last'],optimizer_updates=29999,
            objective_rows=len(rows),resumed=info['resumed'],repeated_abs_differences=repeated,
            finite_state=True,exact_identity=True,completed_splits=a['active'])
        assets.append(p)
    for path in ('variation.so','transfer.so','tmp/scan97.lock','tmp/horse.lock','tmp/worker.lock','mpl/fontlist-v390.json'):
        if (R/path).is_file():assets.append(R/path)
    release=[]
    for p in assets:
        assert p.resolve()==p and p.is_relative_to(R) and p.stat().st_nlink==1 and p.is_file()
        release.append(dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=digest(p)))
    assert not [p for p in R.rglob('*')if p.is_file()and p not in assets]
    report=dict(snapshot=proofs,files=release,bytes=sum(r['bytes']for r in release))
    (J/'logs/retirement.json').write_text(json.dumps(report,indent=1))
    for p in assets:p.unlink()
    for d in sorted(R.rglob('*'),key=lambda p:len(p.parts),reverse=True):
        if d.is_dir()and not d.is_symlink()and not any(d.iterdir()):d.rmdir()
    assert not any(R.iterdir())
    print('private temporary files released',report['bytes'])
if __name__=='__main__':check_terminal()

