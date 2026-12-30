"""Pair the same image coordinates across reconstructions. No model selection in this script."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import csv,json,sys
import numpy as np
from compare_rbf import groups,physical,COUNTS,PAIR_KEYS
from temporal import ROOT,SCENES
M=ROOT/'metrics'
ARMS=('old','control','guided')
METHODS=('near','pulse','rbf','same','short','three','carry','window','stop','adaptive','guarded','consensus','scale')
def read(p):
    with (M/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(fn,items):
    with (M/f'{fn}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def pk(r):return tuple(r[k] for k in PAIR_KEYS)
def mean(seq):return float(np.mean(list(seq)))
def describe(rows):
    def avg(k):return mean(float(z[k]) for z in rows)
    bleeds=[int(r['bleed'])for r in rows if r['bleed']!='']
    return dict(n=len(rows),iou=avg('iou'),precision=avg('precision'),recall=avg('recall'),normalized=avg('norm_iou'),
       zeros=sum(float(r['iou'])==0 for r in rows),no_hit=sum(int(r['seed'])<0 for r in rows),selected=avg('n'),
       waves=avg('waves'),reads=avg('reads'),fp=sum(int(r['fp'])for r in rows),fn=sum(int(r['fn'])for r in rows),
       bleed=sum(bleeds) if bleeds else '',coverage=avg('coverage'),scenes=len({physical(z)for z in rows}),
       targets=len({(z['scene'],z['idx'])for z in rows}))
def policy(s,arm):
    root=s+('_'+arm if arm!='old'else '')+'_temporal'
    d=json.loads((ROOT/'models'/(root+'.json')).read_text())
    assert sum(d['window'].values())==sum(d['stop'].values())==d['n']
    assert (ROOT/'models'/(root+'.bin')).stat().st_size==2*d['n']
    return dict(win0=d['window'].get('0',0),win1=d['window'].get('1',0),win3=d['window'].get('3',0),
                bias=d['n']-d['stop'].get('0',0),supported=d['supported_neurons'],eligible=d['train_usable'],fit_s=d['fit_s'])
def main(partial=False):
    data=defaultdict(dict);trials=defaultdict(list);info=[];stats=[];perf=[];pairs=[];case=[];robust=[]
    scenes=[s for s in SCENES if not partial or all((M/f'bench_{a}_{s}.csv').exists()for a in ARMS)]
    for s,a in product(scenes,ARMS):
        rows=read(f'results_{a}_{s}.csv');cpu=read(f'cpu_{a}_{s}.csv')
        z=rows[0]
        psnr={r['view']:float(r['psnr'])for r in rows}
        info.append(dict(arm=a,scene=s,step=int(z['step']),gs=int(z['n_gs']),views=len(psnr),
                         avg_view_psnr=mean(psnr.values()),psnr_src=psnr[z['src']],**policy(s,a)))
        for r in rows:
            k=a+'.'+r['method'];q=pk(r)
            assert q not in data[k]
            tp=int(r['px'])-int(r['fp'])
            assert tp+int(r['fn'])==int(r['gt_px']) and abs(tp/(int(r['gt_px'])+int(r['fp']))-float(r['iou']))<1.e-12
            data[k][q]=r
        for x in cpu:
            q=tuple(x[k] for k in PAIR_KEYS[:-1])+(x['src'],)
            k=a+'.'+x['method']
            z=data[a+'.same' if x['method']=='relay' else k][q]
            assert z['hash']==x['hash'] and z['n']==x['n'] and int(z['seed'])>=0
            trials[k].append(x)
    ref=data['old.same']
    assert len(ref)==761 or partial
    groupset=defaultdict(list);queries=set()
    for q,r in ref.items():
        queries.add(q[:-1])
        if r['source']=='True' and r['direction']=='A' and r['click']=='0':case.append(r)
        r['local_view']=str(r['scene']=='scan97'and r['view']=='14')
        for group in groups(r):groupset[group].append(q)
    if not partial:
        assert len(queries)==402 and len(case)==60
        for group,n in COUNTS.items():assert len(groupset[group])==n,(group,n,len(groupset[group]))
    for k,table in data.items():
        assert set(table)==set(ref)
        for q in table:assert all(table[q][x]==ref[q][x] for x in ['x','y','name','size','gt_px','source'])
    for group,qs in groupset.items():
        if not qs:continue
        for a,m in product(ARMS,METHODS):
            k=a+'.'+m
            stats.append(dict(group=group,arm=a,method=m,**describe([data[k][q]for q in qs])))
        diffs=[('old.same','control.same'),('control.same','guided.same'),('old.same','guided.same'),
               ('old.same','guided.adaptive'),('old.same','guided.scale'),('guided.near','guided.scale'),('control.scale','guided.scale'),('guided.adaptive','guided.scale'),('old.same','guided.consensus'),('guided.near','guided.consensus'),('control.consensus','guided.consensus'),('old.same','guided.guarded'),
               ('guided.near','guided.adaptive'),('guided.near','guided.guarded'),('guided.near','guided.same'),
               ('control.adaptive','guided.adaptive'),('control.guarded','guided.guarded')]
        diffs+=[(a+'.same',a+'.'+m) for a,m in product(ARMS,METHODS)if m!='same']
        for b,t in diffs:
            x,y=[[float(data[k][q]['iou'])for q in qs]for k in [b,t]]
            d=np.subtract(y,x)
            e=1.e-9
            pairs.append(dict(group=group,base=b,test=t,n=len(qs),base_iou=mean(x),test_iou=mean(y),
                delta=mean(d),median=float(np.median(d)),win=int((d>e).sum()),tie=int((abs(d)<=e).sum()),loss=int((d< -e).sum()),
                up_1pt=int((d>.01).sum()),down_1pt=int((d<-.01).sum()),best=float(max(d)),worst=float(min(d))))
            if group in ['all','five','B','B_five','small','large']:
                scenes0=np.array([physical(ref[q])for q in qs])
                for h in sorted(set(scenes0)):
                    if (scenes0!=h).any():
                        robust.append(dict(group=group,base=b,test=t,exclude=h,n=int((scenes0!=h).sum()),
                                      delta_without=mean(d[scenes0!=h]),delta_for_held_scene=mean(d[scenes0==h])))
    for a in ARMS:
        complete={q[:-1]for q in ref if all(int(data[c+'.same'][q]['seed'])>=0 for c in ARMS)}
        for k in trials:
            if k.split('.')[0]!=a:continue
            for g in ['valid','common','centers','local','second',*scenes]:
                def filt(r):
                    if g=='common':return tuple(r[f] for f in PAIR_KEYS[:-1])in complete
                    if g=='centers':return r['direction']=='A'and r['click']=='0'and r['size']!='dtu'
                    if g in ['local','second']:return int(r['second'])==int(g=='second')
                    return g=='valid' or r['scene']==g
                rows=[r for r in trials[k]if filt(r)]
                if not rows:continue
                ms=np.array([float(r['ms'])for r in rows]);cpu=np.array([float(r['cpu_ms'])for r in rows])
                perf.append(dict(group=g,arm=a,method=k.split('.')[1],n=len(rows),ms=float(np.median(ms)),
                    p95=float(np.percentile(ms,95)),avg_ms=mean(ms),cpu_ms=float(np.median(cpu)),cpu_pct=float(100*cpu.sum()/ms.sum()),
                    delayed_clicks=sum(int(r['delayed'])>0 for r in rows),delayed=sum(int(r['delayed']) for r in rows),
                    local_stops=sum(int(r['blocked'])for r in rows if not int(r['second'])),
                    local_stop_clicks=sum(int(r['blocked'])>0 for r in rows if not int(r['second'])),
                    second=sum(int(r['second'])for r in rows),train_emitter=sum(int(r['train_emitter'])for r in rows)))
        assert len(trials[a+'.same'])==sum(int(r['seed'])>=0 and r['source']=='True'for r in data[a+'.same'].values())
    centers=[]
    for q,z in ref.items():
        if z['direction']!='A'or z['click']!='0':continue
        center={f:z[f]for f in ['scene','idx','name','size','x','y','src','view','gt_px']}
        for k in ['old.same','control.same','guided.near','guided.same','guided.adaptive','guided.guarded','guided.consensus','guided.scale']:
            center[k]=float(data[k][q]['iou'])
        center.update(extended=center['control.same']-center['old.same'],semantic=center['guided.same']-center['control.same'],
                      timing=center['guided.adaptive']-center['guided.same'],scale=center['guided.scale']-center['guided.same'],review=center['guided.consensus']-center['guided.same'],guarding=center['guided.guarded']-center['guided.same'])
        centers.append(center)
    for nm,rows in [('summary',stats),('pairs',pairs),('timing',perf),('checkpoints',info),('sensitivity',robust),('center_results',centers)]:
        if rows:write(nm,rows)
    print('verified',scenes,len(data),'configurations',len(ref),'projections',len(queries),'clicks',len(case),'targets',len(complete),'common valid')
    print('group                n   prev    long   guide    T1      guard   scale   KNN')
    for g in ['all','small','large','five','B','B_five','reverse','reverse_cross','in','out',*scenes,'scan97_clean']:
        qs=groupset[g]
        if qs:print('%-18s %3d'%(g,len(qs)),*['%.5f'%mean(float(data[k][q]['iou'])for q in qs)for k in ['old.same','control.same','guided.same','guided.adaptive','guided.guarded','guided.scale','guided.near']])
    compact=lambda d:{k:round(v,7)if isinstance(v,float)else v for k,v in d.items()}
    bundle=dict(scores={z['group']+'.'+z['arm']+'.'+z['method']:compact(z)for z in stats if z['group'] in ['all','small','large','five','five_small','five_large','B','B_small','B_large','B_five','reverse','reverse_cross','reverse_five','reverse_cross_five','in','out',*scenes,'scan97_clean','scan97_cross','scan24_cross']},
            info={z['arm']+'.'+z['scene']:compact(z)for z in info},perf={z['group']+'.'+z['arm']+'.'+z['method']:compact(z)for z in perf},
            pairs={z['group']+':'+z['base']+':'+z['test']:[z['win'],z['tie'],z['loss']]for z in pairs},
            cases=[{k:r[k]for k in ['scene','idx','size','name','src','x','y']}for r in case])
    (ROOT/'data.js').write_text('window.RESULTS='+json.dumps(bundle,separators=(',',':'),ensure_ascii=False)+';\n')
if __name__=='__main__':main('--partial'in sys.argv)
