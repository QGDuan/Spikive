"""Check projection IDs and pass numeric mask series to the static chart renderer."""
import base64,json,numpy as np,hashlib
from fresh14_sample import ROOT,OUT,MASKS,csvread,sha
plan=json.loads((OUT/'fresh14_plan.json').read_text())
base=ROOT.parent/'ray/photos'
b64=lambda data:base64.b64encode(data).decode('ascii')
jpegs={};sources=[];data={};hist={}
for rev in ('13','14'):
    with np.load(OUT/f'example_masks_V{rev}.npz')as z:
        data[rev]={k:z[k]for k in z.files}
    hist[rev]={(r['scene'],int(r['idx']),r['teacher']):r for r in csvread(OUT/f'fresh14_V{rev}_views.csv') if r['source']=='1' and int(r['draw'])==plan['example_draw']}
for sc,idx in plan['preregistered_examples'].items():
    ref=next(r for r in plan['targets'] if r['scene']==sc and r['idx']==idx)
    v=ref['src']
    with np.load(MASKS/f'{sc}_{idx}_{v}.npz')as z:gt=z['gt']
    assert sha(gt.tobytes())==ref['gt_sha']
    assert gt.shape==(ref['height'],ref['width'])
    r=hist['13'][sc,idx,'sam1'];x=int(r['x']);y=int(r['y'])
    assert gt[y,x]
    tag=f'{sc}_{v}.js'
    jpegs[tag]=sha((base/tag).read_bytes())
    example=dict(**ref,photo=tag,gt=b64(np.packbits(gt)),x=x,y=y,panels={})
    for teacher in plan['teachers']:
        for rev in ('13','14'):
            bits=data[rev][sc+'_'+teacher]
            s=hist[rev][sc,idx,teacher]
            assert s['mask_sha']==sha(bits.tobytes())and (s['x'],s['y'],int(s['view']))==(str(x),str(y),v)
            example['panels'][teacher+rev]=dict(boundary=float(s['boundary_iou']),area=float(s['iou']),bits=b64(bits))
    sources.append(example)
print(json.dumps(sources,ensure_ascii=False))
(OUT/'chart14_photos.json').write_text(json.dumps(jpegs,indent=2)+'\n')
