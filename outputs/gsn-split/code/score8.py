"""Project new decoders on V6 relief rays. Use bash code/score8.sh METHOD [METHOD ...].

Inputs are /dev/shm/gsn8/pred/METHOD/SCENE.npz with METHOD__ids and
METHOD__offsets in eval6.tasks(SCENE) order. --available scores only files
already generated. --scene SCENE limits work, --force reruns cached pairs.
The immutable source files are consumed read-only. No training or prediction.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import os
import tempfile

import audit8 as A
from audit8 import Path,SCENES,HOME,PRED,TMP,np,eval6,require


def stage_results(sc,pred,grouped,pending,folder,root):
    """Serialize each method independently, committing a hash receipt last."""
    ready={}
    for tag in pred:
        stage=folder/tag
        (stage/'masks').mkdir(parents=True)
        rows=[r for r in grouped if r['method']==tag]
        # CSV strings are the canonical representation in the V6 benchmark.
        A.save_csv(stage/f'{sc}.csv',rows)
        records=A.check_rows(sc,tag,eval6.read_csv(stage/f'{sc}.csv'))
        require(len(pred[tag])==sum(1 for r in records.values()if r['source']=='True'),'source count')
        ready[tag]=(stage,records)
    for name,key in A.masks(sc).items():
        with np.load(folder/'merged/masks'/name,allow_pickle=False)as z:
            labels={k:z[k]for k in ('gt','negative')if k in z}
            for tag,(stage,records)in ready.items():
                arrays={**labels,tag:z[tag]}
                A.check_mask(sc,name,tag,records[key],arrays)
                np.savez_compressed(stage/'masks'/name,**arrays)
    for tag,(stage,records)in ready.items():
        path,raw_sha=pending[tag]
        require(A.digest(path)==raw_sha,f'{tag}/{sc}: predictions changed during rendering, retry')
        manifest=dict(version=A.VERSION,tag=tag,scene=sc,protocol=A.protocol(sc),prediction=raw_sha,
                      csv=A.digest(stage/f'{sc}.csv'),masks={name:A.digest(stage/'masks'/name)for name in A.masks(sc)},
                      queries=len(pred[tag]),projections=len(records),
                      query_sha256=[hashlib.sha256(np.asarray(ids,dtype='<i4')).hexdigest()for ids in pred[tag]])
        final=root/'eval'/tag
        (final/'masks').mkdir(exist_ok=True,parents=True)
        A.receipt(final,sc).unlink(missing_ok=True)
        for name in manifest['masks']:(stage/'masks'/name).replace(final/'masks'/name)
        (stage/f'{sc}.csv').replace(final/f'{sc}.csv')
        A.save_json(A.receipt(final,sc),manifest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags',nargs='+')
    parser.add_argument('--scene',action='append',choices=[*SCENES,'all'])
    parser.add_argument('--available',action='store_true')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--no-stats',action='store_true')
    parser.add_argument('--pred-dir',type=Path,default=PRED)
    parser.add_argument('--root',type=Path,default=HOME)
    parser.add_argument('--test-memory-mib',type=int,help='set a PyTorch allocator cap for a local smoke test')
    options=parser.parse_args()
    if not __debug__:raise RuntimeError('eval6 requires an interpreter without -O')
    tags=list(dict.fromkeys(options.tags))
    for tag in tags:A.check_tag(tag)
    root=A.check_root(options.root)
    scenes=SCENES if not options.scene or 'all'in options.scene else tuple(dict.fromkeys(options.scene))
    os.environ['GSN5_TMP']=str(TMP)
    eval6.TMP=TMP
    with A.lock(root):
        if options.test_memory_mib:
            import torch
            total=torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(options.test_memory_mib*1024**2/total,device=0)
        outstanding=[];nr=0;hits=0
        for sc in scenes:
            pred={};pending={}
            for tag in tags:
                f=options.pred_dir/tag/f'{sc}.npz'
                cached=A.valid(root/'eval'/tag,sc,f if f.is_file()else None)
                if cached and not options.force:
                    hits+=1;continue
                if not f.is_file():
                    outstanding.append((tag,sc));continue
                pending[tag]=(f,A.digest(f))
                selections=eval6.unpack_predictions(f,len(eval6.tasks(sc)))
                require(set(selections)=={tag},f'{f}: expected only {tag}__ids and {tag}__offsets')
                pred[tag]=selections[tag]
            if not pred:continue
            print('project',sc,*pred,flush=True)
            # Keep temporary output on the same filesystem for atomic renames.
            work=root/'eval'
            work.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=work,prefix='.score8-')as td:
                folder=Path(td)
                rows=eval6.score_scene(sc,pred,out=folder/'merged')
                stage_results(sc,pred,rows,pending,folder,root)
                del rows
            nr+=len(pred);gc.collect()
        print('rendered',nr,'cached',hits,'missing',outstanding,flush=True)
        if options.test_memory_mib:
            print('PyTorch peak reserved MiB',round(torch.cuda.max_memory_reserved()/1024**2,1),flush=True)
        if not options.no_stats:
            import stat8
            stat8.run(root,[],options.pred_dir)
        if outstanding and not options.available:raise SystemExit('Missing predictions. Rerun with --available for partial evaluation.')


if __name__=='__main__':main()
