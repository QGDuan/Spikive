"""Reproduce V7 donors and retain all stride-2 training-view peak samples."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,tempfile,zipfile
from pathlib import Path
import numpy as np
from transport7 import V6,Teacher6,workspace,inputs,ob,rebuild
from grid7 import plan,ROOT as V7,TMP
from table6 import read,write

ROOT=Path(__file__).resolve().parents[1]
assert TMP.resolve()==Path('/dev/shm/gsn9/general')
def save(p,**values):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.with_suffix('.tmp').open('wb') as f:np.savez(f,**values)
    p.with_suffix('.tmp').replace(p)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()

def compute(sc,td,ray,old):
    t=Teacher6(sc)
    record=json.loads((V6/f'models/surface_{sc}.json').read_text())
    assert t.views==record['views']==plan[sc]['train'] and len(t.views)==15
    assert set(t.views).isdisjoint(plan[sc]['test'])
    p=td/'source.ply'
    with zipfile.ZipFile(t.path)as z:p.write_bytes(rebuild(z))
    c=dict(t.cfg,workspace=workspace(sc),project=Path(t.cfg['project']),model=str(p))
    scene,features,views=inputs(c)
    assert sha(features)==record['semantics']
    cameras={int(Path(v[0]).stem):v for v in views}
    with np.load(V6/f'models/surface_{sc}.npz')as z:surface=z['surface']
    assert sha(surface)==record['surface']
    n=len(features)
    def sample_view(v):
        ids,_,hits=ob.render(ray,scene,cameras[v],2,True)
        peak=np.zeros(n,'<f4')
        np.maximum.at(peak,hits['id'],hits['w'])
        sel=hits['w']==peak[hits['id']]
        pix=np.zeros(n,'<i4')
        pix[hits['id'][sel]]=hits['pix'][sel]
        y,x=np.divmod(pix,ids.shape[1])
        xy=np.stack((2*x+1,2*y+1),axis=1).astype('<u2')
        assert np.all(xy<cameras[v][1:3]) and np.isfinite(peak).all() and peak.min()>=0
        return xy,peak
    with ThreadPoolExecutor(max_workers=3)as workers:
        xy,peak=map(np.stack,zip(*workers.map(sample_view,t.views)))
    assert xy.shape==(15,n,2) and peak.shape==(15,n)
    # Zero contribution retains V7's sentinel (1,1); peak > 0 is the validity mask.
    conf=np.rint(np.where(peak>.0005,peak,0)/.1*255).clip(0,255)
    delta=np.abs(conf-t.conf).max()
    assert delta<=1
    order=np.argmax(surface.T.astype('f4')+.5*peak,axis=0)
    i=np.arange(n)
    seen=peak[order,i]>0
    donor=np.asarray(t.views)[order]
    donor[~seen]=-1
    point=xy[order,i]
    proof=hashlib.sha256(donor.tobytes()+point.tobytes()).hexdigest()
    assert proof==old['sha'] and int(old['visible'])==int(seen.sum()) and n==int(old['n'])
    save(TMP/f'rays/{sc}.npz',xy=xy,peak=peak,views=np.array(t.views))
    save(TMP/f'donors/{sc}.npz',donor=donor,xy=point)
    meta=dict(scene=sc,n=n,visible=int(seen.sum()),coverage=seen.mean(),max_conf_error=delta,
              views=','.join(map(str,t.views)),sha=proof,v7=old['sha'],xy_sha=sha(xy),peak_sha=sha(peak),
              valid=int((peak>0).sum()),old_feature=record['semantics'],original_ply=t.done['model_sha256'])
    print(sc,n,'donor match',proof,flush=True)
    return meta

def run():
    old={r['scene']:r for r in read(V7/'metrics/donors.csv')}
    rows=[]
    with tempfile.TemporaryDirectory(dir=TMP)as tmp:
        path=Path(tmp);ray=ob.build(path)
        for sc in plan:
            rows.append(compute(sc,path,ray,old[sc]))
            write(ROOT/'metrics/general9_rays.csv',rows)
            (TMP/f'rays/{sc}.ready').write_text(rows[-1]['sha']+'\n')
    for sub in ['rays','donors']:(TMP/sub/'READY').write_text('8\n')

if __name__=='__main__':run()
