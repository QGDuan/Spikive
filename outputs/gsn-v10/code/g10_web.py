"""Replay the real compressed browser selection on the applicable renderer."""
from g10_eval import *
import shutil
def move(source,tags):
    origin=Path(os.environ.get('GSN_RAY_TMP','/dev/shm/gsn10/ray'))/'ids'
    for tag in tags:
        for sc in SC:
            for t in T:
                f=origin/f'{sc}_{t}_{tag}.npz'
                dest=ROOT/f'ids/{sc}_{t}_W{tag}.npz'
                if f.exists():shutil.copyfile(f,dest)
                assert dest.exists(),f
                ids,timing=read_ids(sc,t,'W'+tag)
                seeds=get_seeds(sc,t,source)
                if not np.array_equal(timing['seeds'],seeds):
                    raise ValueError((sc,t,tag,'seed mismatch',np.flatnonzero(timing['seeds']!=seeds)[:10]))
                assert len(ids)==len(seeds)
                for s,p in zip(seeds,ids):assert (s<0 and not len(p))or p[0]==s
if __name__=='__main__':
    kind=sys.argv[1];tags=sys.argv[2:]
    assert kind in ('rgb10','fixed','safe')
    move(kind,tags);run(['W'+t for t in tags],kind)
