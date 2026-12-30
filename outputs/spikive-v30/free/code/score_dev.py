"""Sealed, evaluator-only dependency on SAM2 references. No masks go to learning or replay."""
from pathlib import Path
import sys,hashlib,collections,time,numpy as np,pandas as pd
L=Path(__file__).resolve().parents[1];O=L.parents[1];N=O/'gsn-v33'
sys.path.insert(0,str(N/'judge'))
from optics8 import ref_path,project,rawrows,digest,load,torch
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.23)
def evaluate(prefix,path,scene=None):
    base=L/'metrics'/prefix;base.mkdir(exist_ok=True,parents=True)
    seeds=load(O/'gsn-v35/free/seeds.json')
    cameras=load(O/'gsn-v23/objects/cameras.json')
    views=rawrows(ref_path('views.csv'))
    for s in (list(seeds)if not scene else scene):
        done=base/(s+'.csv')
        if done.exists():continue
        start=time.perf_counter()
        c={r['view']:r for r in cameras[s]}
        ply=O/'gsn-v14/ply'/s
        n=load(ply/'sam2.json')['n']
        rows=[]
        with np.load(path/(s+'.npz'))as z:
            masks={a:{'W14':z[a]}for a in z.files}
        assert all(m['W14'].shape==(len(seeds[s]),(n+7)//8) for m in masks.values())
        group=collections.defaultdict(list)
        for row in views:
            if row['scene']==s and row['method']=='W14':group[int(row['view'])].append(row)
        pred=project(s,ply,c,group,masks)
        for v,items in group.items():
            w,h=c[v]['size']
            with np.load(ref_path(f'references/{s}_{v}.npz'))as bank:
                for r in items:
                    q=int(r['q']);assert int(r['seed'])==seeds[s][q]
                    ref=next(m for m in bank[r['tx']+'_'+r['ty']] if digest(m)==r['ref_sha'])
                    a=np.unpackbits(ref,count=w*h).astype(bool)
                    for arm in masks:
                        v2=pred[f'W14_{arm}_{q}_{v}']
                        b=np.unpackbits(v2,count=w*h).astype(bool)
                        tp=int((a&b).sum());fp=int(b.sum())-tp;fn=int(a.sum())-tp
                        rows.append(dict(scene=s,q=q,method=arm,name=r['name'],size=r['size'],source=int(r['source']),view=v,src=int(r['src']),seed=int(r['seed']),tx=int(r['tx']),ty=int(r['ty']),ref_sha=r['ref_sha'],mask_sha=digest(v2),ids=digest(masks[arm]['W14'][q]),tp=tp,fp=fp,fn=fn,iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn)))
        frame=pd.DataFrame(rows);frame.to_csv(done,index=False)
        print(s,len(rows),round(time.perf_counter()-start,2),frame[frame.source==0].groupby('method').iou.mean().round(3).to_dict(),flush=True)
        torch.cuda.empty_cache()
    if not scene:
        df=pd.DataFrame([r for s in seeds for r in rawrows(base/(s+'.csv'))]);df[['iou','recall','precision']]=df[['iou','recall','precision']].astype(float);df['source']=df.source.astype(int)
        assert len(df)==243*df.method.nunique()
        df.to_csv(base/'views.csv',index=False)
        print(df[df.source==0].groupby(['method','scene','q'])[['iou','precision','recall']].mean().groupby(['method','scene']).mean().groupby('method').mean().round(4))
if __name__=='__main__':evaluate(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
