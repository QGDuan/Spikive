"""External CLI and detailed GSN outputs must match the scored held rays."""
import hashlib,numpy as np,csv,sys,time
from stage5 import OUT,SCENES
from perf5 import save,source
from click5 import run,create,graph_files
from eval5 import fnv
M=OUT/'metrics'

def check(arm,sc):
    shared=arm=='shared'
    path=M/f"shared5_{sc}.csv" if shared else M/f"aligned_{'clean_'if arm=='clean'else ''}{sc}.csv"
    rows=[r for r in source(path)if r['method']==('shared' if shared else 'aligned_scale')]
    target='v5' if shared else arm
    engine=create(sc,4,'shared' if shared else 'aligned_scale',arm=target)
    maps={}
    with graph_files(target,sc,archive=True,picks_only=True)as root:
        for f in (root/'obs').glob('pick*.npz'):
            with np.load(f) as a:maps[int(f.stem[4:])]=a['ids'].copy()
    seeds=[int(maps[int(r['src'])][int(r['y']),int(r['x'])]) for r in rows]
    assert all(int(r['seed'])==s for s,r in zip(seeds,rows))
    records=[];changes=0
    for s,ids,z in zip(seeds,run(engine,seeds),rows):
        assert (len(ids),fnv(ids))==(int(z['n']),int(z['hash']))
        row={k:z[k] for k in ('scene','idx','name','size','direction','click','seed','src','x','y','n','hash')}
        records.append(dict(arm=arm,**row,sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    print(arm,sc,len(rows),len(maps),flush=True)
    return records
if __name__=='__main__':
    selection=sys.argv[1:]or ['v5','clean']
    for arm in selection:
        values=[]
        for sc in (SCENES if arm!='clean' else ['horse','garden']):
            values.extend(check(arm,sc))
        assert len(values)==(402 if arm!='clean' else 90)
        save(M/f'archive_replay_{arm}.csv',values)
