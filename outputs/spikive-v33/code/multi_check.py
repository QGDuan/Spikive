"""Positive/negative support and independent targets. Supplement only, never mixed into single-shot metrics."""
from instances import ray,objects
import json,sys
import numpy as np
from pathlib import Path
T=Path(__file__).resolve().parents[1];M=T/'metrics'
read=lambda p:json.loads(p.read_text())
s='d_kitchen'
def run(j,pairs,tag):
    rs=read(j/'rays.json')[s]
    rows={};outputs={}
    for ix,(c,b) in enumerate(pairs):
        a,z=ray(rs[c]),ray(rs[b]);neg=ray(rs[b],0)
        groups=dict(lid=dict(prompts=[a]),body=dict(prompts=[z]),
                    both=dict(prompts=[a,z]),correct=dict(prompts=[a,neg]),
                    fine=dict(prompts=[a],level='part'),fine_correct=dict(prompts=[a,neg],level='part'))
        if tag=='old':
            groups.update(other=dict(prompts=[ray(rs[0])]),union=dict(prompts=[a,ray(rs[0])]))
            (M/'query.json').write_text(json.dumps(dict(scene=s,groups={k:groups[k]for k in ['lid','body','other','union','correct']}),indent=1))
        out=objects(s,groups)
        r=out['lid']['resolved_ids'][0];k=out['body']['resolved_ids'][0]
        assert r in out['correct']['ids'] and k not in out['correct']['ids']
        assert set(out['both']['ids'])==set(out['lid']['ids'])|set(out['body']['ids'])
        if tag=='main':
            events=read(T/f'predictions/{s}.json')['events']
            for mode,label,q in [('V33','lid',c),('V33','body',b),('V33Part','fine',c)]:
                assert next(h['sha']for h in events if h['q']==q and h['method']==mode)==out[label]['sha']
        else:
            assert set(out['union']['ids'])==set(out['lid']['ids'])|set(out['other']['ids'])
        for k1,a in out.items():
            key=str(c)+'_'+k1
            x=np.zeros(a['n'],'u1');x[a['ids']]=1;outputs[key]=np.packbits(x)
            rows[key]={v:a[v]for v in ['fired','selected','sha','service_ms','resolved_ids','hierarchy']if v in a}
            print(tag,key,rows[key]['fired'],a['hierarchy']['selected'])
    (M/f'multi-{tag}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
    np.savez_compressed(M/f'multi-{tag}.npz',**outputs)
if __name__=='__main__':
 run(T.parent/'spikive-v32/judge/probe',[(5,4)],'old')
 run(T/'judge',[(0,1),(2,3),(9,10)],'main')

