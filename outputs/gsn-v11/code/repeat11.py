"""Separate training-stimulus repeat. Disjoint 8192-sample prefix and next block. No evaluation coordinates."""
from t11pilot import *
import t11pilot
from concurrent.futures import ProcessPoolExecutor
T=Path('/dev/shm/gsn11/repeat')
def setup(sc):
    k=sc+'_sam1'
    with np.load(dst/(k+'.npz'))as first,np.load(dst.parent/'extra'/(k+'.npz')) as rest:
        previous=np.concatenate((first['seeds'],rest['seeds']))
    assert len(previous)==len(np.unique(previous))==8192
    os.environ['T11_BASE']=str(T/'previous')
    os.environ['T11_SKIP']='8192'
    np.savez(T/'previous'/(k+'.npz'),seeds=previous)
    t11pilot.dst=T/'learn'
    sample(sc,'sam1',8192)
    with np.load(T/'learn'/(k+'.npz'))as z:
        assert not len(np.intersect1d(z['seeds'],previous))
        np.savez(T/'extra'/(k+'.npz'),seeds=np.empty(0,'i4'),row=np.array([0],'i8'),ids=np.empty(0,'i4'))
if __name__=='__main__':
    for d in ['previous','extra','learn']:(T/d).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(setup,['scan24','bonsai','garden','horse','room','lounge','truck','scan97']))
    facts=[json.loads(q.read_text()) for q in sorted((T/'learn').glob('*.json'))]
    assert len(facts)==8 and all(r['skip']==8192 and r['count']==8192 for r in facts)
    (here.parent/'metrics/repeat11.json').write_text(json.dumps(facts,indent=2))
