"""Verify disjoint folds, compiled receiver hashes, and V9 scene-local projections."""
from general9 import *
import audit8 as audit
def main():
    audit_rows=[]
    for kind in ('fixed','local'):
        for t in T:
            for hold in list(GROUPS)+['pooled']:
                src=W/kind/t/hold
                stop=json.loads((src/'stop.json').read_text())
                rel=json.loads((src/'reliability.json').read_text())
                assert set(stop['test'])==set(GROUPS.get(hold,()))
                assert set(stop['train'])==set(SC)-set(stop['test'])
                assert not {ENV[sc]for sc in stop['train']}&{ENV[sc]for sc in stop['test']}
                assert stop['sha256']==rel['stop']
                for name,info in [('stop',stop),('reliability',rel)]:
                    assert info['train']==stop['train'] and t==info['teacher'] and hold==info['held'] and kind==info['kind']
                    weights=np.fromfile(src/f'{name}.bin','<f4')
                    assert len(weights)==417 and np.isfinite(weights).all() and sha(weights)==info['sha256']
                    audit_rows.append(dict(kind=kind,teacher=t,head=name,held=hold,train=' '.join(info['train']),test=' '.join(stop['test']),
                                           ntrain=info['ntrain'],nval=info['nval'],epoch=info['epoch'],drift=info['drift'],
                                           bce=info.get('bce',info.get('val_bce')),sha256=info['sha256']))
    audit.save_csv(MET/'general9_folds.csv',audit_rows)
    refs=[]
    for sc in SC:
        for t in T:
            src=W/f'local/{sc}_{t}'
            info=json.loads(src.with_suffix('.json').read_text())
            train=[i['view']for i in info['frames']]
            assert len(set(train))==15 and train==b.plan[sc]['train'] and not set(train)&set(b.plan[sc]['test'])
            with np.load(src.with_suffix('.npz'))as z:
                assert sha(z['mean'])==info['mean'] and sha(z['W'])==info['projection'] and z['W'].shape[0]==32
                trace=z['spectrum'].clip(0,None)
                ratio=trace[:32].sum()/trace.sum()
            file=TMP/f'features/{sc}_{t}.npy'
            if file.exists():assert sha(np.load(file))==info['feature']
            refs.append(dict(scene=sc,teacher=t,train=' '.join(map(str,train)),width=len(trace),retained=float(ratio),n=info['n'],
                             valid=info['valid'],feature=info['feature'],projection=info['projection'],mean=info['mean']))
    audit.save_csv(MET/'general9_local.csv',refs)
    print(len(audit_rows),'gate hashes verified',len(refs),'scene-local projections verified')
if __name__=='__main__':main()
