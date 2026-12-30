"""Matched ablation table constructed only after final V14 lock. No feedback into selection."""
from fresh14_report import *
from fresh14_influence import leave
from functools import lru_cache
from statistics import mean

def variants():
    d=json.loads((ROOT/'logs/variants.json').read_text())
    assert list(d)[:3]==['12','13','14'] and len(d)>=5
    return d

def ablate(variants):
    out=[];obj=[];behavior=[]
    for arm,title in variants.items():
        # summary uses fixed field labels internally. Here v13 is the comparison arm,
        # v14 is always the locked release.
        z=paired(arm,'14')
        ref=summary(z)
        for r in ref:
            row=dict(arm='V'+arm,description=title,teacher=r['teacher'],group=r['group'],n=r['n'],targets=r['targets'],
                     iou=r['v13'],precision=r['p13'],recall=r['r13'],boundary_iou=r['boundary13'],
                     full_iou=r['v14'],full_precision=r['p14'],full_recall=r['r14'],full_boundary=r['boundary14'],
                     gain_full_minus_arm=r['delta'],from_recall=r['from_recall'],from_leakage=r['from_leakage'],
                     boundary_gain=r['d_boundary'],same_order=r['same_order'],same_mask=r['same_mask'],
                     wins_full=r['wins'],ties=r['ties'],losses_full=r['losses'],lo=r['ci_lo'],hi=r['ci_hi'])
            if arm=='14': assert row['same_order']==row['same_mask']==row['n'] and row['gain_full_minus_arm']==0
            out.append(row)
        for r in targets(z):
            obj.append(dict(arm='V'+arm,teacher=r['teacher'],scene=r['scene'],idx=r['idx'],name=r['name'],size=r['size'],n=r['n'],
                     iou=r['v13'],precision=r['p13'],recall=r['r13'],boundary_iou=r['boundary13'],full_iou=r['v14'],
                     gain_full_minus_arm=r['delta'],from_recall=r['from_recall'],from_leakage=r['from_leakage']))
        # Descriptive counts only. Number of wait/stop events varies with frontier size.
        data,web=read_scores(arm)
        replay={(g['scene'],g['teacher'],str(q['view']),str(q['x']),str(q['y'])):q
                for g in web['replays']for q in g['items']}
        for t in (*TEACHERS,'all'):
            for group in ('small','large','dtu'):
                keep=[r for r in data if r['source']=='1'and r['size']==group and (t=='all'or r['teacher']==t)]
                hits=[replay[r['scene'],r['teacher'],r['src'],r['x'],r['y']]for r in keep]
                vals=[q['events']for q in hits if q.get('events') and q['seed']>=0]
                counts={k:sum(v.get(k,0)for v in vals)for k in ('same','cross','stop','wait','invalid','events','touched')}
                behavior.append(dict(arm='V'+arm,teacher=t,size=group,n=len(hits),valid=len(vals),
                    iou=mean(float(r['iou'])for r in keep),recall=mean(float(r['recall'])for r in keep),
                    selected=mean(q['n']for q in hits),beats=mean(q['waves']-1 for q in hits),
                    stop_fraction=counts['stop']/max(1,counts['touched']),cross_fraction=counts['cross']/max(1,counts['same']+counts['cross']),
                    median_ms=float(np.median([q['ms'] for q in hits])),median_pulse=float(np.median([q['pulse']for q in hits])),**counts))
    return {'fresh14_ablation.csv':out,'fresh14_ablation_targets.csv':obj,'fresh14_activity.csv':behavior}

if __name__=='__main__':
    for name,records in ablate(variants()).items():
        (OUT/name).write_bytes(table(records));print(name,len(records))
