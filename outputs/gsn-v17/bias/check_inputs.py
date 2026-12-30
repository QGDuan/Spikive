"""Independent checks on V17 training inputs before RAM cleanup. No evaluation points."""
from pathlib import Path
import json, csv, hashlib, os, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
V17=HERE.parent; OUT=V17.parent; V15=OUT/'gsn-v15/feature/metrics'
T=Path(os.environ['RAM17'])
def sha(x):
    if isinstance(x,np.ndarray): x=np.ascontiguousarray(x)
    return hashlib.sha256(x).hexdigest()
def read(f):
    with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def bykey(f):return {(r['scene'],int(r['view'])):r for r in read(f) if r.get('subset','train')=='train'}
def packet(sc,t):
    tag=sc+'_'+t
    audit=json.loads((V17/f'train/checks/{tag}.json').read_text())
    assert (audit['scene'],audit['teacher'])==(sc,t)
    assert audit['views']==[x['view'] for x in audit['train']]
    assert len(set(audit['views']))==15
    sam=t.startswith('sam')
    old=bykey(V15/f'{t}_train_test.csv')
    proof=bykey(V17/f'train/metrics/{t}_{"stim"if sam else "train"}.csv')
    bank=T/f'pulse/out/{tag}.npz'
    inputs=[]
    with np.load(bank) as data:
        for i,row in enumerate(audit['train']):
            v=row['view']
            rp=proof[sc,v]
            assert (row['scene'],row['teacher'])==(sc,t)==(rp['scene'],rp['teacher'])
            assert old[sc,v]['rgb']==rp['image'if sam else 'rgb']
            p=T/'feature'/(f'stim/{t}/{sc}/{v}.npz'if sam else f'grids/{t}/{sc}/{v}.npy')
            assert sha(p.read_bytes())==row['source']
            if sam:
                with np.load(p)as z:
                    assert sha(z['signal'])==rp['responses'] and sha(z['quality'])==rp['quality']
                    assert str(z['rgb'])==rp['image'] and str(z['encoder'])==rp['encoder']
                    assert len(z['xy'])==int(rp['n'])
                raw=rp['responses']
            else:
                raw=sha(np.load(p))
                assert raw==rp['native']==old[sc,v]['native']
                assert rp['weight']==old[sc,v]['weight'] and rp['projection']==old[sc,v]['projection']
            assert sha(data[f'a{i}'])==row['response'] and sha(data[f'm{i}'])==row['mass']
            q=data[f's{i}']
            assert len(q)==row['votes'] and np.isfinite(q).all()
            inputs.append(dict(scene=sc,teacher=t,view=v,rgb=old[sc,v]['rgb'],native_or_mask=raw,
                file=row['source'],response=row['response'],exposure=row['mass'],quality=sha(q)))
    return inputs
if __name__=='__main__':
    tasks=[(r['scene'],r['teacher']) for r in read(HERE/'manifest.csv')]
    with ThreadPoolExecutor(3)as pool:
        rows=[row for group in pool.map(lambda st:packet(*st),tasks)for row in group]
    assert len(rows)==480 and len({r['rgb']for r in rows})==120 and len({r['native_or_mask']for r in rows})==480
    with (HERE/'train_inputs.csv').open('w')as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
    print('Validated',len(rows),'V17 training inputs and address-response records')
