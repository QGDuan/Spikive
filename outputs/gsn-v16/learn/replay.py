"""Dev-only old-click replay. Separate from fit.py by design."""
import json, subprocess, tempfile, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fit import L,R,SC,MODELS,sha
DEV=Path('/dev/shm/gsn16/eval/dev')
def one(job):
    sc,t,kinds=job
    prefix=sc+'_'+t
    infile=DEV/'in'/(prefix+'_U14.json')
    with tempfile.TemporaryDirectory(dir=R)as tmp:
        d=Path(tmp)
        for kind in kinds:
            path=(L/'models' if kind=='complete' else R/kind)/prefix
            a=json.loads(path.with_suffix('.json').read_text())
            assert a['scene']==sc and a['teacher']==t
            with np.load(path.with_suffix('.npz'))as data:
                c,w=data['codes'],data['gain']
                assert sha(c)==a['idx'] and sha(w)==a['W']
                c.tofile(d/(kind+'.idx'));w.tofile(d/(kind+'.gain'))
        subprocess.run(['node',L/'replay.cjs',sc,t,d,infile,*kinds],check=True)
        for kind in kinds:
            rows=json.loads((d/(kind+'.json')).read_text())
            info={'seeds':np.asarray([q['seed']for q in rows],'<i4'),
                  'ids':np.fromfile(d/(kind+'.bin'),'<i4'),
                  'offsets':np.r_[0,[q['n']for q in rows]].cumsum(dtype='<i4')}
            for col in ['waves','same','cross','stop','wait','terminal','ms']:
                info[col]=np.asarray([q.get(col,0)for q in rows])
            dest=DEV/'out'/(prefix+'_L'+kind+'.npz')
            np.savez(dest,**info)
    print(prefix,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variants',nargs='+')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--scenes',nargs='+',choices=SC,default=SC)
    p.add_argument('--teachers',nargs='+',choices=MODELS,default=MODELS)
    a=p.parse_args()
    jobs=[(s,t,a.variants)for s in a.scenes for t in a.teachers]
    with ThreadPoolExecutor(max_workers=a.jobs)as pool:list(pool.map(one,jobs))
