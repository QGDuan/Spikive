"""Score JS-compressed returns under identical pick and projection as uncompressed V8."""
from general9_eval import *
import shutil
def rows(tags,prefix):
    out=[]
    for tag in tags:
        base=ev.read_csv(MET/f'general9_{tag}_views.csv')
        web=ev.read_csv(MET/f'general9_{prefix}{tag}_views.csv')
        assert len(base)==len(web)==3044
        for a,c in zip(base,web):
            assert (a['teacher'],audit.key(a),a['picked'])==(c['teacher'],audit.key(c),c['picked'])
            out.append(dict(teacher=c['teacher'],method=tag,scene=c['scene'],direction=c['direction'],idx=c['idx'],
                             click=c['click'],view=c['view'],source=c['source'],size=c['size'],name=c['name'],picked=c['picked'],
                             n=int(a['n']),web_n=int(c['n']),iou=float(a['iou']),web_iou=float(c['iou']),
                             delta=float(c['iou'])-float(a['iou']),equal=int(a['sha256']==c['sha256'])))
    audit.save_csv(MET/f'general9_{prefix}_pair_{"".join(tags)}.csv',out)

def move(tags):
    origin=Path(os.environ.get('GSN_RAY_TMP','/dev/shm/gsn9/ray'))/'ids'
    for tag in tags:
        for sc in SC:
            for t in T:
                f=origin/f'{sc}_{t}_{tag}.npz'
                dest=ROOT/f'ids/{sc}_{t}_W{tag}.npz'
                if f.exists():shutil.copyfile(f,dest)
                assert dest.exists()
                ids,timing=read_ids(sc,t,'W'+tag)
                seeds=get_seeds(sc,t)
                assert np.array_equal(timing['seeds'],seeds) and len(ids)==len(seeds)
                for s,p in zip(seeds,ids):assert (s<0 and not len(p))or p[0]==s
if __name__=='__main__':
    tags=sys.argv[1:]
    move(tags);run(['W'+t for t in tags],'fixed');rows(tags,'W')
