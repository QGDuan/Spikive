"""Pre-register 3 new uniform foreground rays per target before decoding either revision."""
from pathlib import Path
import csv,hashlib,json,io
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'gsn-online'
OUT=ROOT/'metrics'
HIST=ROOT.parent/'gsn-v11'
MASKS=ROOT.parent/'gsn-joint/eval/masks'
SCENES=('bonsai','garden','horse','lounge','room','scan24','scan97','truck')
TEACHERS=('sam1','sam2','dinov3','radio')
SALT='FHGS GSN / fresh foreground rays / three per target / precommit v1'
def sha(x):return hashlib.sha256(x).hexdigest()
def csvread(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def lock(path,payload):
    if path.exists():assert path.read_bytes()==payload, f'frozen sampling plan changed: {path}'
    else:
        with path.open('xb')as f:f.write(payload)
def table(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return out.getvalue().encode('utf-8-sig')
def create():
    previous=set();refs={}
    for path in sorted((BASE/'metrics').glob('archive_replay_*.csv')):
        refs[path.name]=sha(path.read_bytes())
        for r in csvread(path):
            previous.add((r['scene'],int(r['src']),int(r['x']),int(r['y'])))
    fixtures=json.loads((HIST/'ray/examples6.json').read_text())
    for sc in SCENES:
        for r in fixtures[sc]:previous.add((sc,r['src'],r['x'],r['y']))
    assert len(previous)==398 and len(csvread(BASE/'metrics/archive_replay_relief.csv'))==402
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
            for sn,view,x,y in previous:
                if sc==sn and view==src:mask[y,x]=False
            candidates=np.flatnonzero(mask)
            picked=rng.choice(candidates,3,replace=False)
            docs.append(dict(scene=sc,idx=idx,src=src,name=r['name'],width=mask.shape[1],height=mask.shape[0],
                             gt_sha=sha(gt.tobytes()),gt_pixels=int(gt.sum()),eligible=int(len(candidates))))
            for number,i in enumerate(picked):
                y,x=map(int,np.unravel_index(i,mask.shape))
                assert mask[y,x] and (sc,src,x,y) not in previous|chosen
                chosen.add((sc,src,x,y))
                series.append(dict(scene=sc,idx=idx,src=src,draw=number,x=x,y=y))
    assert len(docs)==60 and len(chosen)==len(series)==180
    protocol=dict(salt=SALT,rng='numpy PCG64, SHA256(salt) first 16 bytes little-endian',n_per_target=3,
                  sampling='row-major ground-truth foreground pixels, excluding prior ray locations, uniform without replacement',
                  primary='A source, 43 regular targets. Two DTU scenes and 17 DTU objects separately. One click per trial.',
                  extra='A-to-other-view projections and all-60 summaries. Equal weights per target, no re-pick on blanks.',
                  score='raw RGB alpha compositing >=0.5, Jaccard per ray, blank/invalid pick => empty, include misses',
                  prior_pixels=len(previous),old_archives=refs,teachers=TEACHERS,
                  ray_sha=sha(table(series)),targets=docs)
    data=(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n').encode()
    lock(OUT/'fresh12_rays.csv',table(series));lock(OUT/'fresh12_plan.json',data)
    print('targets',len(docs),'unique rays',len(chosen),'historical',len(previous),'min_eligible',min(r['eligible']for r in docs))
    print('SHA256',protocol['ray_sha'],sha(data))
if __name__=='__main__':create()
