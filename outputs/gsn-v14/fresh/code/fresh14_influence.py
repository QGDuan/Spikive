"""Post-hoc robustness diagnostic. Never used for training or inference."""
from statistics import mean
from fresh14_sample import OUT,csvread,table,TEACHERS,SCENES
def leave(rows):
    regular=[r for r in rows if str(r['source'])=='1' and r['size']!='dtu']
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
               omitted_v13=m(exc,'v13'),omitted_v14=m(exc,'v14'),omitted_delta=omitted,
               contribution=omitted/43,n_remaining=len(rest),remaining_v13=m(rest,'v13'),remaining_v14=m(rest,'v14'),remaining_delta=remaining))
    return ret
if __name__=='__main__':
    (OUT/'leave_one_target_out.csv').write_bytes(table(leave(csvread(OUT/'fresh14_pairs.csv'))))
