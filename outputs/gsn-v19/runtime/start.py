"""Mount selected native fields on demand, without labels, saved seeds or cached classifications."""
from run import *
from archive16 import restore
import time
W=N/'runtime'
def setup(s,t,d,methods):
    src=LIVE/s/(t+'.ply')
    if not src.is_file():restore(s,t,LIVE)
    if not (R/f'stage/{s}.adj').exists() or not (R/f'stage/{s}_{t}.json').exists():
        subprocess.run(['node',X/'code/origins16.cjs',s],check=True,stdout=sys.stderr)
    rec=build(s,t,methods,d,[])
    (d/'points.ply').symlink_to(src)
    rec['header']=meta(src)['header']
    (d/'meta.json').write_text(json.dumps(rec))
def test(s,t,arms,out):
    # Query files contain only view,x,y; no precomputed ID or human category enters Node.
    def rays(fn):
        return [dict(view=int(a['src']),x=int(a['x']),y=int(a['y']))for a in read(N/'eval'/fn)if a['scene']==s]
    qs=dict(dev=rays('dev19.csv'),test=rays('query19.csv'))
    with tempfile.TemporaryDirectory(dir=D/'tmp')as tmp:
        d=Path(tmp);setup(s,t,d,arms)
        (d/'rays.json').write_text(json.dumps(qs))
        for name in arms:
            path=out/f'{job(s,t)}_{name}.json'
            if path.exists():continue
            subprocess.run(['node','--v8-pool-size=1',W/'query.cjs',d,name,'batch'],check=True)
            payload=meta(d/name)
            assert len(payload['rows'])==len(qs['test'])
            path.with_suffix('.part').write_text(json.dumps(payload));path.with_suffix('.part').replace(path)
            print(s,t,name,len(qs['test']),max(row['elapsed']for row in payload['rows']),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',action='store_true');parser.add_argument('--scene',choices=SCENES)
    parser.add_argument('--teacher',choices=FIELDS)
    parser.add_argument('--method',choices=['U18','U19'],default='U19')
    parser.add_argument('--output',type=Path,default=W/'traces')
    opt=parser.parse_args()
    arms=meta(N/'metrics/lock')['methods']
    if opt.batch:
        opt.output.mkdir(exist_ok=True,parents=True)
        for i,s in enumerate([opt.scene]if opt.scene else SCENES):
            for j,t in enumerate([opt.teacher]if opt.teacher else FIELDS):
                names=['U18','U19'][::1 if (i+j)%2==0 else -1]
                test(s,t,{k:arms[k]for k in names},opt.output)
    else:
        with tempfile.TemporaryDirectory(dir=D/'tmp')as tmp:
            d=Path(tmp)
            setup(opt.scene or 'scan97',opt.teacher or 'sam2',d,{opt.method:arms[opt.method]})
            subprocess.run(['node',W/'query.cjs',d,opt.method],check=True)

