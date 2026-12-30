"""Verify full members for every click before projection. Keep counterfactual data local."""
import os,pandas as pd,numpy as np,hashlib,json
from pathlib import Path
J=Path(__file__).resolve().parent;M=Path(os.environ['M']);C=J.parent
def sha(v):return hashlib.sha256(v).hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    rows=[]
    for z in sorted((M/'replay').glob('*/record.json')):
        records=read(z)
        s=z.parent.name;n=records[0]['n']
        assert len(set(r['n']for r in records))==1
        for batch in ['main','confirm','clock']:
            matched=[r for r in records if r['batch']==batch]
            with np.load(C/f'predictions/{batch}/{s}.npz') as sealed:ref=sealed['V0.1-M']
            arrays={k:np.fromfile(z.parent/f'{batch}.{k}.bin','u1').reshape(len(matched),-1)for k in ['first','full','rho0']}
            assert np.array_equal(ref,arrays['full'])
            assert not (arrays['first']&~(arrays['full']&arrays['rho0'])).any()
            diff=np.unpackbits(arrays['full']&~arrays['rho0'],axis=1).sum(1)
            extra=np.unpackbits(arrays['rho0']&~arrays['full'],axis=1).sum(1)
            for i,r in enumerate(matched):
                assert r['scene']==s and r['i']==i
                assert sha(arrays['first'][i])==r['prefix_sha'] and sha(arrays['rho0'][i])==r['zero_sha'] and sha(arrays['full'][i])==r['full_sha']
                assert r['full']-r['rho0']==int(diff[i])-int(extra[i])
                rows.append(dict(**r,full_only=int(diff[i]),rho0_only=int(extra[i])))
            d=M/'packed'/batch;d.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(d/f'{s}.npz',**arrays)
    q=pd.DataFrame(rows)
    assert len(q)==465 and q.scene.nunique()==28
    q.to_csv(J/'replay.csv',encoding='utf-8-sig',index=False)
    print(q[['first','full','rho0','cross','full_only','rho0_only']].sum())
    print('Shots changed',int((q.full_sha!=q.zero_sha).sum()))
if __name__=='__main__':main()
