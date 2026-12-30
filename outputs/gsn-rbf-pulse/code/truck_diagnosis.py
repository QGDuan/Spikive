"""Attribute missed dominant Gaussians in B, without using any labels in inference."""
import csv
import json
from pathlib import Path
import numpy as np
import bench
import context
import relay_engine

ROOT=Path(__file__).resolve().parents[1]
M=ROOT/'metrics'
BASE=ROOT.parents[1]/'work/interactive/rbf'
def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    rows=[]; views={};fn=bench.native()
    for f in sorted(M.glob('long_*_truck_*.csv')):
        records=read(f);v=records[0]['variant'];s=records[0]['step']
        folder=BASE/'long'/v/'truck/samples'/s
        relay_engine.OUT=relay_engine.LAB=folder/'net'
        bench.DATA=context.DATA=folder/'net/tokens'
        vote=bench.FastReadout('truck',fn)
        dec=relay_engine.Relay('truck')
        assert vote.n==dec.n
        a,b=[np.load(folder/f'obs/pick{cam}.npz')['ids'] for cam in (61,66)]
        table={(r['idx'],r['click'],r['method']):r for r in records if r['view']=='66'}
        views.clear()
        for (idx,c,method),r in table.items():
            if method!='relay':continue
            seed=int(r['seed'])
            assert seed>=0 and a[int(r['y']),int(r['x'])]==seed
            dec.opts=12
            ids,_,_=dec.click(seed);checked=bool(dec.meta[0])
            local=dec.core.ids[:dec.local_n].copy()
            gate,yes,weight,count=vote.predict(seed)
            assert len(ids)==int(r['n']) and gate.sum()==int(table[idx,c,'global']['n'])
            dec.opts=13
            forced,_,_=dec.click(seed)
            assert gate[forced].all()
            if checked:assert np.array_equal(ids,forced)
            if idx not in views:
                def valid(z,view):
                    with np.load(BASE/f'evaluation/truck_{idx}_{view}.npz') as file:
                        x=z[file['gt']]
                    return x[x>=0]
                target=valid(b,66);source=valid(a,61)
                seen=np.zeros(vote.n,bool);seen[source]=True
                views[idx]=(target,seen[target])
            target,shared=views[idx]
            def hit(x):
                mask=np.zeros(vote.n,bool);mask[x]=True
                return mask[target]
            h=hit(ids);permitted=gate[target]
            offer=hit(forced);raw=hit(local)
            no_evidence=weight[target]==0
            assert not (offer&~permitted).any()
            rows.append(dict(variant=v,step=s,idx=idx,name=r['name'],click=c,x=r['x'],y=r['y'],seed=seed,
                stage2=int(checked),active_views=count,gt_B_pixels=int(r['px'])-int(r['fp'])+int(r['fn']),valid_B=len(target),
                also_A=shared.mean(),core=raw.mean(),allowed=permitted.mean(),forced=offer.mean(),final=h.mean(),
                denied_no_view=no_evidence.mean(),denied_with_view=((~permitted)&(~no_evidence)).mean(),
                allowed_but_unreached=(permitted&~offer).mean(),
                cuda_iou=r['iou'],cuda_recall=r['recall'],cuda_table_iou=table[idx,c,'global']['iou'],
                cuda_rbf_iou=table[idx,c,'rbf']['iou']))
        print(v,s,len(rows),flush=True)
    assert len(rows)==7*40
    with (M/'truck_diagnosis.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in ['前挡风玻璃','前车牌']:
        print(k)
        for v,s in sorted(set((r['variant'],r['step']) for r in rows)):
            data=[r for r in rows if r['name']==k and r['variant']==v and r['step']==s]
            print(v,s,' '.join(f"{np.mean([float(r[t]) for r in data]):.4f}" for t in
                ['stage2','also_A','core','allowed','forced','final','denied_no_view','denied_with_view','cuda_iou']))
if __name__=='__main__':main()
