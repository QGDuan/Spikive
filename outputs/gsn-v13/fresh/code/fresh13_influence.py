"""Post-hoc robustness audit. Do not use these results for model selection."""
from statistics import mean
from fresh13_sample import OUT,csvread,table,TEACHERS,SCENES
rows=csvread(OUT/'fresh13_pairs.csv')
regular=[r for r in rows if r['source']=='1' and r['size']!='dtu']
keys=sorted(set((r['scene'],r['idx'],r['target'])for r in regular))
assert len(keys)==43
ret=[]
for t in (*TEACHERS,'all'):
    ref=[r for r in regular if t=='all' or r['teacher']==t]
    all_delta=mean(float(r['delta'])for r in ref)
    for scene,idx,name in keys:
        exc=[r for r in ref if (r['scene'],r['idx'])==(scene,idx)]
        rest=[r for r in ref if (r['scene'],r['idx'])!=(scene,idx)]
        assert len(rest)==42*len(exc)
        m=lambda a,k:mean(float(r[k])for r in a)
        omitted=m(exc,'delta')
        remaining=m(rest,'delta')
        assert abs((omitted+42*remaining)/43-all_delta)<1e-14
        ret.append(dict(teacher=t,omitted_scene=scene,omitted_idx=idx,omitted_target=name,
           omitted_v12=m(exc,'v12'),omitted_v13=m(exc,'v13'),omitted_delta=omitted,
           contribution=omitted/43,n_remaining=len(rest),remaining_v12=m(rest,'v12'),remaining_v13=m(rest,'v13'),remaining_delta=remaining))
(OUT/'leave_one_target_out.csv').write_bytes(table(ret))
def id_(r):return tuple(r[k] for k in ('scene','teacher','idx','draw','view'))
boundary={tag:{id_(r):float(r['boundary_iou'])for r in csvread(OUT/f'boundary_V{tag}.csv')}for tag in (12,13)}
groups={sc:[r for r in rows if r['source']=='1'and r['scene']==sc]for sc in SCENES}
for k in ['scan24','scan97']:
    groups[k+'_other']=[r for r in rows if r['source']=='0'and r['scene']==k]
for g,a in [('main43',regular),('small26',[r for r in regular if r['size']=='small']),('large17',[r for r in regular if r['size']=='large'])]:
    groups[g+'_near']=[r for r in a if int(r['rank'])<2]
    groups[g+'_deep']=[r for r in a if int(r['rank'])>=3]
out=[]
for g,cur in groups.items():
    for t in (*TEACHERS,'all'):
        rr=[r for r in cur if t=='all'or t==r['teacher']]
        a,b=[mean(d[id_(r)]for r in rr) for d in boundary.values()]
        out.append(dict(group=g,teacher=t,n=len(rr),boundary12=a,boundary13=b,delta=b-a))
(OUT/'boundary_subgroups.csv').write_bytes(table(out))
