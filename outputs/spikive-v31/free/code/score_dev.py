"""Reference-only renderer on historical V30 clicks. No new points or V31 references."""
from pathlib import Path
import os,sys,json
import pandas as pd
U31=Path(__file__).resolve().parents[1];archive=U31.parents[1]/'spikive-v30/judge'
sys.path.insert(0,str(archive));os.chdir(archive)
from optics import *
@torch.inference_mode()
def dev(tag):
    home=U31/f'dev/{tag}'
    output=U31/f'metrics/dev-{tag}';output.mkdir(parents=True,exist_ok=True)
    coords=defaultdict(list)
    for r in rows(archive/'references.csv'):coords[r['scene'],int(r['view'])].append(r)
    total=[]
    for p in sorted(home.glob('*.npz')):
        s=p.stem;g,v=geometry(s)
        with np.load(p)as z:bat={k:z[k]for k in z.files}
        for (scene,k),batch in coords.items():
            if scene!=s:continue
            c=C[s,k];w,h=c['size']
            keys={(arm,int(a['i'])):val[int(a['i'])]for a in batch for arm,val in bat.items()}
            pred=projection(g,v,c,keys);cov=pred['coverage']
            with np.load(archive/f'references/{s}_{k}.npz')as refs:
                for a in batch:
                    x,y,i,b=map(int,[a['x'],a['y'],a['i'],a['k']]);rb=refs[f'{x}_{y}'][b]
                    assert sha(rb)==a['ref']
                    for arm in bat:
                        z=measure(pred[arm,i],rb,cov,w*h)
                        total.append(dict(scene=s,method=arm,q=i,view=k,source=int(a['source']),size=a['size'],**z))
        print(tag,s,len(total),flush=True)
        del g,v
        gc.collect();torch.cuda.empty_cache()
    data=pd.DataFrame(total)
    data.to_csv(output/'views.csv',index=False)
    report=[]
    for group in ['all','large','small','medium']:
        c=data[data.source==0]
        if group!='all':c=c[c['size']==group]
        tab=c.groupby(['method','scene','q'])[['iou','precision','recall']].mean().groupby(['method','scene']).mean().groupby('method').mean().reset_index()
        tab['scope']=group;report.append(tab)
    table=pd.concat(report)
    table.to_csv(output/'summary.csv',index=False)
    print(table.round(4).to_string(index=False),flush=True)
if __name__=='__main__':dev(sys.argv[1])
