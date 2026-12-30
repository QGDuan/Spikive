"""Commit methods, hashes, candidate, denominators and contrasts before SAM2."""
from sweep import *
import datetime
output=HERE/'metrics/lock.json'
base=OLD['U19']+'+pulse+wb'
def arm(name):return base+name+'+axW'+name
methods=dict(U18=OLD['U18'], U19=OLD['U19'], U20=arm('Centered'),
             Wonly20=arm('Centered')+'+muteB', Bonly20=base+'Centered+muteW',
             KeepRoute20=base+'Centered', TiedTime20=arm('NoTime'),
             TiedSource20=arm('NoSource'), Nominal20=arm('Natural'),
             SameOnly20=arm('Centered')+'+sameOnly', Mix20=arm('Mix'))
def check():
    j=json.loads(output.read_bytes())
    assert j['methods']==methods
    for p,h in j['sha'].items():assert sha((HERE/p).read_bytes())==h,p
    return j
def lock():
    objects=HERE/'objects/lock.json'
    assert sha(objects.read_bytes())=='5e359b560a33ab704a8d4caa5777aa7077770fe6e728530060eaea60dfe4ba02'
    for p,h in meta(objects)['sha256'].items():assert sha((OUT/p).read_bytes())==h,p
    for sc in SCENES:
        for t in FIELDS:
            tag=job(sc,t)
            b=meta(HERE/f'models/{tag}')
            assert (b['scene'],b['teacher'])==(sc,t)
            assert all(v['grad']<2.e-5 for v in b['stats'].values())
            assert all(k in b['params']for k in ('wbNoSource','wbCentered','wbNatural','wbNoTime','wbCheck','wbMix'))
            assert meta(HERE/f'train/checks/{tag}')==meta(N/f'train/checks/{tag}')
    assert not any((HERE/'metrics/proof').glob('*.json'))
    assert not (HERE/'eval/protocol.json').exists()
    files=[*HERE.glob('code/*.*'), *HERE.glob('train/*.*'), *HERE.glob('train/checks/*.json'),
           *HERE.glob('train/metrics/*.csv'), *HERE.glob('models/*.json'), *HERE.glob('metrics/fits/*.json'),
           *HERE.glob('logs/dev-*.txt'), objects, *HERE.glob('objects/*20.csv'), HERE/'objects/cameras.json',
           HERE/'objects/tracks.csv', N/'evidence.sha256',N/'metrics/lock.json',N/'code/run.py',
           N/'code/schedule.cjs',V/'ray/decode12.js',A/'bias/adapter.cjs',Z/'code/route18.cjs',
           Z/'code/run18.py',Z/'code/data18.py',X/'code/run16.py',*N.glob('models/*.npz'),
           *X.glob('compact/spread/*.npz'),*A.glob('bias/models/*.npz'), *A.glob('models/*.npz'),
           *Z.glob('models/*_U16.zst')]
    hashes={os.path.relpath(p,HERE):sha(p.read_bytes()) for p in sorted(files)}
    record=dict(when=datetime.datetime.now().astimezone().isoformat(),primary='U20',geometry={k:'U16'for k in methods},
                 methods=methods,sha=hashes,
                 objective='Object-balanced alternate-camera in-frame paired foreground IoU vs U19 and U18, SAM 2.1 Large self-quality top-1 with a single projected click. One selection, same 3D IDs, full visibility. Large-object recall, IoU, spill, click-level minimum over views, source and strict subsets separately.',
                 trial='New targets in known reconstructions. Components and freestanding objects are different groups. Source camera boxes determine scale. No test re-ranking.',
                 candidate='ZC from prior-object dev, trading some overall accuracy for large-object recall. No per-scene or per-teacher settings. Mix20 is the competing scale basis, never substituted.',
                 design='Sweep at U19 plus permissive contact. Conditional soft labels centered per train origin. Prior measured at zero. 3 source types x 2 times. Learn direct W and use same voltage increment to modify address log odds. Shared ridge 1. Teacher information stays per field.',
                 ablation='Wonly20/Bonly20 disable the other learned increment. KeepRoute20 retains W16 address routing. TiedTime20/TiedSource20 refit with tied basis. Nominal20 refits on factual events. SameOnly20 disables history. All other controls unmodified.')
    with output.open('x')as f:json.dump(record,f,indent=1)
if __name__=='__main__':
    if '--check'not in sys.argv:lock()
    r=check(); print(r['when'],len(r['sha']),len(r['methods']))

