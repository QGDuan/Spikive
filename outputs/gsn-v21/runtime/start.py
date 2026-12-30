"""Start one physical family field, raw rays in, ordered 3D IDs out."""
from infer21 import *
from archive16 import restore
RUNTIME=J/'runtime'
def configure(s,t,d,methods):
    src=LIVE/s/(t+'.ply')
    if not src.is_file():restore(s,t,LIVE)
    if not (R/f'stage/{s}.adj').exists()or not (R/f'stage/{s}_{t}.json').exists():
        subprocess.run(['node',X/'code/origins16.cjs',s],check=True,stdout=sys.stderr)
    rec=setup21(s,t,methods,d)
    (d/'points.ply').symlink_to(src)
    rec['header']=meta(src)['header']
    (d/'meta.json').write_text(json.dumps(rec))
def run_single(s,t,arms,out=None,queries=None):
    tag=job(s,t)
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp)
        configure(s,t,d,arms)
        if not out:
            subprocess.run(['node','--v8-pool-size=1',RUNTIME/'once.cjs',d,next(iter(arms))],check=True)
            return
        # Query the scene de novo. Warm-up uses old cameras when present in current registry.
        available={r['view']for r in meta(J/'objects/cameras.json')[s]}
        def rays(path):
            return [dict(view=int(r['src']),x=int(r['x']),y=int(r['y']))for r in read(path)
                    if r['scene']==s and int(r['src']) in available]
        old=rays(HERE/'objects/query20.csv')+rays(HERE/'large/objects/query20.csv')
        if not old:
            c=meta(J/'objects/cameras.json')[s][0]
            old=[dict(view=c['view'],x=c['size'][0]//2,y=c['size'][1]//2)]
        stuff=dict(warm=(old*8)[:8],test=rays(queries))
        (d/'rays.json').write_text(json.dumps(stuff))
        for label in arms:
            path=out/f'{tag}_{label}.json'
            if path.exists():continue
            subprocess.run(['node','--v8-pool-size=1',RUNTIME/'once.cjs',d,label,'batch'],check=True)
            a=meta(d/'results')
            expected=meta(J/f'metrics/proof/{tag}_{label}')['trace']['rec']
            assert len(expected)==len(a['rows'])==len(stuff['test'])
            for row,used in zip(a['rows'],expected):
                assert row['seed']==used['seed'] and row['ids_sha']==used['sha'] and row['count']==used['N']
            with path.open('x')as f:json.dump(a,f)
            print(s,t,label,len(expected),flush=True)
if __name__=='__main__':
    from lock21 import validate
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=SCENES);p.add_argument('--teacher',choices=FIELDS)
    p.add_argument('--method',choices=['U19','U20','U21'],default='U21');p.add_argument('--batch',action='store_true')
    opt=p.parse_args();m=validate()['methods']
    if not opt.batch:
        assert opt.scene and opt.teacher
        run_single(opt.scene,opt.teacher,{opt.method:m[opt.method]})
    else:
        for i,s in enumerate(SCENES):
            for j,t in enumerate(FIELDS):
                order=['U19','U20','U21'];k=(i+j)%len(order)
                run_single(s,t,{label:m[label]for label in order[k:]+order[:k]},RUNTIME/'traces',J/'objects/query21.csv')

