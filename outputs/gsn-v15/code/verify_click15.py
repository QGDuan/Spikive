"""Cold path test. One per model and scene, checked against the complete replay."""
from click15 import *
import time, gzip
def check(sc,t):
    tag=job(sc,t)
    with gzip.open(Z/f'history/views/{tag}_U15.csv.gz','rt',encoding='utf-8-sig')as f:
        prompt=next(x for x in csv.DictReader(f)if x['source']=='True' and x['direction']=='A' and x['method']=='U15' and x['split']=='historical' and x['click']=='0')
    view,u,v=[int(prompt[k])for k in ('src','x','y')]
    f=Z/'examples'/f'{tag}_{view}_{u}_{v}.ply'
    out=f.parent if sc=='scan97' and not f.exists()else None
    ids,query=select(sc,t,view,u,v,out)
    assert query['checksum']==prompt['id_sha']and len(ids)==int(prompt['n'])and query['seed']==int(prompt['seed'])
    if sc=='scan97':
        assert np.array_equal(np.load(f.with_suffix('.ids.npy')),ids)
        assert json.loads(f.with_suffix('.json').read_text())['checksum']==sha(ids)
        _,a=ply(Z/f'ply/{sc}/{t}.ply')
        with f.open('rb')as r:
            while r.readline().strip()!=b'end_header':pass
            assert np.array_equal(np.fromfile(r,'<f4').reshape(-1,110),a[ids])
    print('verified',tag,len(ids))
    return dict(scene=sc,teacher=t,camera=view,x=u,y=v,seed=query['seed'],n=len(ids),id_sha=sha(ids),iou=float(prompt['iou']))
if __name__=='__main__':
    todo=[(sc,t)for sc in SCENES for t in FIELDS]
    rows=[]
    while todo:
        for sc,t in todo.copy():
            if not (Z/f'history/views/{job(sc,t)}_U15.csv.gz').exists():continue
            rows.append(check(sc,t));todo.remove((sc,t))
        if todo:time.sleep(6)
    dump(Z/'metrics/native_checks.csv',rows)
