from start import *
from lock21 import validate
import sys,datetime
RUNTIME=J/'runtime'
def prime(s,t):
    # 12 fixed quantiles of train response size, never use test object sizes.
    state=meta(J/f'metrics/fits/{job(s,t)}.state.json')
    ids=np.argsort([r['core']for r in state['records']],kind='stable')
    return [state['stimulus'][i]for i in ids[np.linspace(0,len(ids)-1,12).astype(int)]]
def process(s,t,methods,batch):
    tag=job(s,t)
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp);configure(s,t,d,methods)
        cfg=meta(d/'meta');cfg['prime']=prime(s,t)
        (d/'meta.json').write_text(json.dumps(cfg))
        kernel='native'if '--native'in sys.argv else 'fast'
        label=next(iter(methods));prog=['node','--v8-pool-size=1',RUNTIME/(kernel+'.cjs'),d,label]
        if not batch:
            subprocess.run(prog,check=True)
            return
        prior=meta(RUNTIME/f'traces/{tag}_U21')
        test=[{k:r[k] for k in ['view','x','y']}for r in prior['rows']]
        # Separate warm rays strictly match the slow implementation's procedure.
        available={r['view']for r in meta(J/'objects/cameras.json')[s]}
        def rays(path):
            return [dict(view=int(r['src']),x=int(r['x']),y=int(r['y']))for r in read(path)
                  if r['scene']==s and int(r['src']) in available]
        old=rays(HERE/'objects/query20.csv')+rays(HERE/'large/objects/query20.csv')
        if not old:
            c=meta(J/'objects/cameras.json')[s][0]
            old=[dict(view=c['view'],x=c['size'][0]//2,y=c['size'][1]//2)]
        (d/'rays.json').write_text(json.dumps(dict(warm=(old*8)[:8],test=test)))
        subprocess.run(prog+['batch'],check=True)
        a=meta(d/'results')
        expected=meta(J/f'metrics/proof/{tag}_{label}')['trace']['rec']
        for r,orig in zip(a['rows'],expected,strict=True):
            assert r['ids_sha']==orig['sha'] and r['count']==orig['N'] and r['seed']==orig['seed']
            assert all(orig[k]==v for k,v in r['events'].items())
        path=RUNTIME/('vector' if kernel=='native'else 'speed')/f'{tag}_{label}.json';path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(a))
        print(tag,label,len(expected),round(max(r['elapsed']for r in a['rows']),1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=SCENES);p.add_argument('--teacher',choices=FIELDS)
    p.add_argument('--method',choices=['U21','NoMoment21'],default='U21');p.add_argument('--batch',action='store_true')
    p.add_argument('--native',action='store_true')
    opt=p.parse_args()
    m=validate()['methods']
    for s in (SCENES if opt.batch and not opt.scene else [opt.scene]):
        for t in (FIELDS if opt.batch and not opt.teacher else [opt.teacher]):
            assert s and t
            process(s,t,{opt.method:m[opt.method]},opt.batch)
