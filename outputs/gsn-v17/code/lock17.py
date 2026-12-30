"""A single irrevocable method declaration, before decoding any new evaluation ray."""
from data17 import *
import datetime
from concurrent.futures import ThreadPoolExecutor
choices=dict(Q17='base',P17='groupold',M17='groupmean',U16='groupspread',L17='groupspread+unbound',
             B17='groupspread+bias',W17='groupspread+bias+positive',G17='groupspread+confirm',
             T17='groupspread+bias+link',H17='groupspread+bias+flow',U17='groupspread+bias+confirm')
def store(pair):
    s,t=pair;key=job(s,t);a={}
    b=meta(Z/'bias/models'/key)
    assert b['scene']==s and b['teacher']==t
    assert sha(np.load(Z/f'bias/models/{key}.npz')['bias17'])==b['delta']
    for sub,keys in [('agree',('positive','confirm')),('ranges',('link',)),('screen',('flow',))]:
        rec=meta(Z/f'train/{sub}/{key}')
        assert (rec['scene'],rec['teacher'])==(s,t)
        with np.load(R/f'{sub}/{key}.npz')as f:
            for k in keys:
                a[k]=f[k];assert sha(a[k])==rec[k]
    dst=Z/f'models/{key}.npz'
    with dst.with_suffix('.part').open('wb')as f:np.savez_compressed(f,**a)
    dst.with_suffix('.part').replace(dst)
    return dict(scene=s,teacher=t,model=sha(dst.read_bytes()),bias=b['delta'],**{k:sha(v)for k,v in a.items()})
if __name__=='__main__':
    dest=Z/'metrics/lock.json';assert not dest.exists()
    assert len(read(Z/'metrics/independence480.csv'))==480
    assert len(read(Z/'metrics/independence32.csv'))==32
    assert not list((Z/'metrics/proof').glob('*.json'))
    with ThreadPoolExecutor(5)as pool:
        rows=list(pool.map(store,[(s,t)for s in SCENES for t in FIELDS]))
    for key in list(rows[0])[2:]:assert len(set(r[key]for r in rows))==32,key
    dump(Z/'metrics/models32.csv',rows)
    files=[]
    for k in ['code/*.py','code/*.cjs','code/*.sh','train/*.sh','train/*.py','train/metrics/*.csv','train/*/*.json','bias/adapter.cjs','bias/models/*','bias/*.py','bias/manifest.csv','models/*.npz','metrics/*.csv','logs/dev-*.txt','eval/plan17.json','eval/query17.csv','eval/dev17.csv','eval/fresh17_rays.csv','eval/exclude17.csv']:
        files.extend(Z.glob(k))
    files.extend([X/'metrics/lock.json',V/'ray/decode12.js',*(X/'code'/k for k in ['run16.py','data16.py','archive16.py','origins16.cjs'])])
    files.extend((X/'compact').glob('*/*.npz'))
    lock=dict(when=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),primary='U17',
        methods=choices,geometry={k:'U16'for k in choices},
        basis='U17 = D2. Historical development only. Prefer stable small IoU, higher large IoU/recall and contour, gains on main and cross-view sets. T17 = T5 recall control. Single algorithm for all 32 fields. No per-scene or per-teacher constants. Release does not replace the V14 interactive decoder.',
        sha={os.path.relpath(p,Z):sha(p.read_bytes())for p in sorted(set(files))})
    dest.write_text(json.dumps(lock,indent=1));print('LOCK',lock['when'],sha(dest.read_bytes()),len(lock['sha']),lock['methods'])
