"""Pre-register ten new uniform foreground clicks per object. No predictions."""
from pathlib import Path
import csv,hashlib,json,io
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
STORE=ROOT.parents[1];HIST=STORE/'gsn-v12'
OUT=ROOT/'metrics'
MASKS=STORE/'gsn-joint/eval/masks'
SCENES=('bonsai','garden','horse','lounge','room','scan24','scan97','truck')
TEACHERS=('sam1','sam2','dinov3','radio')
SALT='FHGS GSN / V14 new foreground pixels / ten per target / precommit v1'
N=10
def sha(x):return hashlib.sha256(x).hexdigest()
def csvread(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def lock(path,payload):
    if path.exists():assert path.read_bytes()==payload, f'frozen plan changed: {path}'
    else:
        with path.open('xb')as f:f.write(payload)
def table(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return out.getvalue().encode('utf-8-sig')
def create():
    previous={(r['scene'],int(r['view']),int(r['x']),int(r['y']))for r in csvread(OUT/'history_pixels.csv')}
    for file in ('replay12_pixels.csv','fresh12_rays.csv'):
        prev={(r['scene'],int(r['src']),int(r['x']),int(r['y']))for r in csvread(HIST/'metrics'/file)}
        assert prev<=previous
    prev13={(r['scene'],int(r['src']),int(r['x']),int(r['y']))for r in csvread(STORE/'gsn-v13/fresh/metrics/fresh13_rays.csv')}
    assert len(prev13)==300 and prev13<=previous
    fixtures=json.loads((HIST/'ray/examples6.json').read_text())
    rng=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(SALT.encode()).digest()[:16],'little')))
    series=[];docs=[];chosen=set()
    for sc in SCENES:
        for r in sorted(fixtures[sc],key=lambda a:a['idx']):
            src=r['src'];idx=r['idx']
            with np.load(MASKS/f'{sc}_{idx}_{src}.npz',allow_pickle=False)as m:
                gt=m['gt'].copy()
            assert gt.dtype==np.bool_ and gt.ndim==2
            key=(sc,src,r['x'],r['y']);assert key in previous
            mask=gt.copy()
            for sn,view,x,y in previous|chosen:
                if sc==sn and view in (src,-1) and 0<=x<mask.shape[1] and 0<=y<mask.shape[0]:mask[y,x]=False
            candidates=np.flatnonzero(mask)
            picked=rng.choice(candidates,N,replace=False)
            docs.append(dict(scene=sc,idx=idx,src=src,name=r['name'],width=mask.shape[1],height=mask.shape[0],
                             gt_sha=sha(gt.tobytes()),gt_pixels=int(gt.sum()),eligible=int(len(candidates))))
            for number,i in enumerate(picked):
                y,x=map(int,np.unravel_index(i,mask.shape))
                assert mask[y,x] and (sc,src,x,y) not in previous|chosen and (sc,-1,x,y) not in previous
                chosen.add((sc,src,x,y))
                series.append(dict(scene=sc,idx=idx,src=src,draw=number,x=x,y=y))
    assert len(docs)==60 and len(chosen)==len(series)==N*60
    protocol=dict(salt=SALT,rng='numpy PCG64, SHA256(salt) first 16 bytes little-endian',n_per_target=N,
                  sampling='row-major annotated foreground pixels of source views, excluding historical rays and duplicates, uniform without replacement',
                  primary='A source, 43 regular targets. Paired V14 minus V13; all four teachers equally weighted. One independent click per sample.',
                  extra='Regular small and large; four models per size plus V12 and two ablations; 34 other-view targets; DTU scenes listed separately; 60 total. Missing hits count as empty. No replacements.',
                  boundary='secondary: lowest vs highest within-object pixel distance to boundary ranks, same number per target (four closest and four deepest out of ten, ties by draw order); rank by Euclidean distance to nearest non-object pixel in source plane',
                  sensitivity='drop matches to historical Gaussian seeds after scoring; no re-sampling. Also leave each of the 43 regular objects out separately. No changes after seeing the results.',
                  important='SAM1 and SAM2 separately, large17 mean IoU, precision and recall, all models per size. No new scenes.',
                  edge_metric='Boundary IoU at 2% image diagonal (inner band). Compute on complete selection projected with same geometry as area IoU.',
                  preregistered_examples=dict(horse=3,bonsai=0,truck=5,garden=4,lounge=6,room=6,scan24=0,scan97=0),example_draw=0,
                  score='raw RGB alpha compositing >=0.5, Jaccard per click. All views use one fixed ID selection; no query refinement.',
                  interval='all 3125 ordered cluster bootstrap draws of 5 environments grouping room with lounge, percentile interval of mean paired difference',
                  prior_pixels=len(previous),history_sha=sha((OUT/'history_pixels.csv').read_bytes()),
                  history_sources_sha=sha((OUT/'history_sources.csv').read_bytes()),teachers=TEACHERS,
                  ray_sha=sha(table(series)),targets=docs)
    data=(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n').encode()
    lock(OUT/'fresh14_rays.csv',table(series));lock(OUT/'fresh14_plan.json',data)
    print('targets',len(docs),'unique rays',len(chosen),'historical',len(previous),'min_eligible',min(r['eligible']for r in docs))
    print('SHA256',protocol['ray_sha'],sha(data))
if __name__=='__main__':create()
