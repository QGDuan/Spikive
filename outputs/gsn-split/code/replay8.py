"""Full learned-stop replay from final PLYs without the training grid cache.
The scoring path requires the original CUDA environment and registered cameras.
All reconstituted state is private to a temporary per-scene folder.
"""
from pathlib import Path
import gc,sys,tempfile,csv,json
import numpy as np
import torch
import export8 as store
import uncouple8 as U
import reliability8 as rel
import refine8
import observations
from delivery8_eval import G,MET,eval6,require,A

def restore(sc,root):
    U.DATA=refine8.TMP=G.TMP=root
    G.SOURCE=root/'multi'
    proof=U.saved(sc)
    for name in U.TEACHERS:
        _,a=store.restore(sc,name)
        folder=root/'fields'/name;folder.mkdir(exist_ok=True,parents=True)
        field=np.ascontiguousarray(a[:,61:93])
        rows=[r for r in store.read_csv(MET/f'fields_{name}.csv')if r['scene']==sc]
        require(len(rows)==1 and store.sha(field)==rows[0]['sha'],'semantic drift')
        np.savez(folder/f'{sc}.npz',f=field)
        store.write_csv(folder/f'{sc}.csv',rows)
        dest=G.SOURCE/name/f'{sc}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez(dest,xyz=a[:,:3].copy(),scale=a[:,55:57].copy(),quat=a[:,57:61].copy(),dc=a[:,6:9].copy().reshape(-1,1,3))
        require(A.digest(dest)==proof['source']['inputs'][name],f'geometry drift {name}/{sc}')
        del a,field

def main(scenes):
    require(set(scenes)<=set(U.SCENES),'unknown scene')
    U.LEARNED=True
    S=eval6._runtime()
    torch.cuda.set_per_process_memory_fraction(1500*2**20/torch.cuda.get_device_properties(0).total_memory)
    rel.core()
    expected={(r['method'],A.key(r)):r for r in eval6.read_csv(MET/'reliability8_views.csv')}
    with tempfile.TemporaryDirectory()as tmp,torch.no_grad():
        ray=observations.build(Path(tmp))
        for sc in scenes:
            with tempfile.TemporaryDirectory(dir=tmp)as td:
                root=Path(td)
                restore(sc,root)
                rows,audit=U.one(sc,S,root,ray)
                keys=set()
                for r in rows:
                    k=(r['method'],A.key(r))
                    require(k not in keys and all(str(v)==expected[k][f] for f,v in r.items()),'archived inference mismatch')
                    keys.add(k)
                require(len(keys)==4*len(A.reference(sc)),'incomplete replay')
                print('verified',sc,sum(r['queries']for r in audit),len(keys),flush=True)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main(sys.argv[1:]or U.SCENES)
