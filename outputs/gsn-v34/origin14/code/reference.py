"""Replay the independent V29 evaluation split with the retrained W14 responses and matching SAM2 references."""
from pathlib import Path
import json,sys,numpy as np,collections,pandas as pd
this=Path(__file__).resolve().parents[1]
O=this.parents[1];N=O/'gsn-v33'
sys.path.insert(0,str(N/'judge'))
from optics8 import ref_path,project,rawrows,digest,load,torch
Q=Path(sys.argv[1]) if len(sys.argv)>1 else this/'challenge'
ply=Path(sys.argv[2]) if len(sys.argv)>2 else this.parent/'current'
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.25)
points=load(Q/'points.json')
cameras=load(O/'gsn-v23/objects/cameras.json')
views=rawrows(ref_path('views.csv'))
rows=[]
for s in sorted(cameras):
    if not any(x['scene']==s and x['group']=='legacy' for x in points):continue
    c={r['view']:r for r in cameras[s]}
    n=load(ply/s/'sam2.json')['n']
    data=np.fromfile(Q/(s+'.ids'),'<u4');start=0;packed={}
    for x in points:
        if x['scene']!=s or x['group']!='legacy':continue
        a=data[start:start+x['n']];start+=len(a);assert digest(a)==x['sha'] and int(a[0])==x['seed']
        mask=np.zeros(n,'u1');mask[a]=1;packed[x['q']]=np.packbits(mask)
    assert start==len(data)
    group=collections.defaultdict(list)
    for row in views:
        if row['scene']==s and row['method']=='W14':group[int(row['view'])].append(row)
    assert group
    pred=project(s,ply/s,c,group,{'retrained':{'W14':packed}})
    for v,items in group.items():
        w,h=c[v]['size']
        with np.load(ref_path(f'references/{s}_{v}.npz'))as bank:
            for r in items:
                q=int(r['q'])
                key=r['tx']+'_'+r['ty']
                ref=next(m for m in bank[key] if digest(m)==r['ref_sha'])
                predv=pred[f'W14_retrained_{q}_{v}']
                a,b=[np.unpackbits(x,count=w*h).astype(bool)for x in (ref,predv)]
                iou=int((a&b).sum())/max(1,int((a|b).sum()))
                rows.append(dict(scene=s,q=q,name=r['name'],src=int(r['src']),view=v,x=int(r['x']),y=int(r['y']),tx=int(r['tx']),ty=int(r['ty']),source=int(r['source']),mask_equal=digest(predv)==r['mask_sha'],ref_sha=r['ref_sha'],iou=iou))
    print(s,len(packed),len(group),flush=True)
    torch.cuda.empty_cache()
a=pd.DataFrame(rows);a.to_csv(Q/'sam2.csv',index=False)
prior={r['panel']:r for r in rawrows(N/'judge/legacy/projection/summary.csv') if r['method']=='W14' and r['mode']=='original'}
out={}
for k,x in [('source',1),('transfers',0)]:
    d=a[a.source==x]
    value=d.groupby(['scene','q']).iou.mean().groupby('scene').mean().mean()
    out[k]=dict(count=len(d),exact=int(d.mask_equal.sum()),iou=float(value),original=float(prior[k]['iou']))
    print(k,out[k],flush=True)
(Q/'sam2.json').write_text(json.dumps(out,indent=2)+'\n')
assert a.mask_equal.all()and len(a)==243 and all(abs(t['iou']-t['original'])<1e-12 for t in out.values())
