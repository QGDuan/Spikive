"""Independent readback audit and 3D projection check using V7's exact operator."""
import time,json
from pathlib import Path
import numpy as np
import torch
from extract8 import ROOT,V7,TMP,sha,plan
from table6 import read,write
from probe7 import assign
from grid7 import image

ARMS=('radio_full','radio_pc32','sam1_full','sam2_full','dinov3_pc32','dinov3_full')
def await_file(p):
    for _ in range(900):
        if p.exists():return
        time.sleep(1)
    raise RuntimeError('missing '+str(p))

def check():
    torch.set_num_threads(3)
    await_file(TMP/'rays/READY')
    rays={r['scene']:r for r in read(ROOT/'metrics/rays8.csv')}
    checks={(x['scene'],x['method']):x['initial_feature_sha256'] for x in read(V7/'metrics/fhgs_checks.csv')}
    basis=V7/'models/dinov3_native.npz'
    assert basis.is_file()
    with np.load(basis,allow_pickle=False)as data:
        W=data['W']
        images=data['images'].tolist()
    assert W.shape==(32,384) and np.allclose(W@W.T,np.eye(32),atol=1.e-6)
    assert [(sc,int(v))for sc,v in images]==[(s,v)for s,d in plan.items()for v in d['train']]
    with np.load(V7/'models/radio_native.npz')as z:
        radio_W=z['W']
        assert radio_W.shape==(32,768) and np.allclose(radio_W@radio_W.T,np.eye(32),atol=1.e-6)
        assert [(sc,int(v))for sc,v in z['images'].tolist()]==[(s,v)for s,d in plan.items()for v in d['train']]
    for sc,d in plan.items():
        with np.load(TMP/f'rays/{sc}.npz')as s,np.load(TMP/f'donors/{sc}.npz')as ss:
            xy,peak,views=s['xy'],s['peak'],s['views']
            assert xy.dtype==np.uint16 and peak.dtype==np.float32 and views.tolist()==d['train']
            assert sha(xy)==rays[sc]['xy_sha'] and sha(peak)==rays[sc]['peak_sha']
            idx,uv=ss['donor'],ss['xy']
            assert set(np.unique(idx))<=set(views)|{-1}
            for j,v in enumerate(views):
                mask=idx==v
                assert np.array_equal(xy[j,mask],uv[mask]) and np.all(peak[j,mask]>0)
    rows=[]
    for arm in ARMS:
        for sc in plan:
            name=arm.split('_')[0]
            await_file(TMP/f'grids/{name}/{sc}/READY')
            with np.load(TMP/f'donors/{sc}.npz')as npz:valid=npz['donor']>=0
            ref=V7/f'models/{arm}_fit/surface_{sc}.json'
            actual=assign(sc,arm)
            expected=json.loads(ref.read_text())['semantics'] if ref.exists() else checks[sc,arm]
            digest=sha(actual)
            assert actual.shape==(plan[sc]['n'],{'radio_full':768,'dinov3_full':384}.get(arm,32))
            assert not actual[~valid].any() and np.allclose(np.linalg.norm(actual,axis=1)[valid],1.,atol=1.e-5)
            rows.append(dict(scene=sc,method=arm,n=len(actual),visible=valid.sum(),channels=actual.shape[1],
                             projection_sha=sha(W) if arm=='dinov3_pc32' else sha(radio_W) if arm=='radio_pc32' else '',sha=digest,v7=expected,
                             v7_fhgs=checks.get((sc,arm),''),match=int(digest==expected)))
            print(sc,arm,actual.shape,digest,'match',digest==expected,flush=True)

            del actual
            assert digest==expected and checks.get((sc,arm),digest)==digest
        (TMP/f'{arm}.ready').write_text('8\n')
    assert len(rows)==48
    write(ROOT/'metrics/extract8_vectors.csv',rows)
    for name in ('sam1','sam2','dinov3','radio'):
        await_file(TMP/f'grids/{name}/READY')
        files={p.relative_to(TMP/f'grids/{name}').as_posix()for p in (TMP/f'grids/{name}').glob('*/*.npz')}
        assert files=={f'{sc}/{v}.npz'for sc,d in plan.items()for v in d['train']}
        evidence=read(ROOT/f'metrics/extract8_{name}.csv')
        assert all(int(x['match'])for x in evidence) and len(evidence)==(120 if name in ('dinov3','radio')else 240)
    proof=dict(scenes=len(plan),views=120,grids=720,methods=list(ARMS),arrays=len(rows),v7_sha256_all_equal=True,
               basis_sha256=sha(W),radio_basis_sha256=sha(radio_W),train_only=True,visible=int(sum(int(r['visible'])for r in rays.values())))
    (TMP/'extract8.ready').write_text(json.dumps(proof,indent=2)+'\n')
    print(proof,flush=True)
if __name__=='__main__':check()
