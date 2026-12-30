"""Reconstruct V5's complete shuffled schedule. Cross-check all samples AND archive SHA."""
from r10_pack import ROOT,base,V9,SCENES
from pathlib import Path
import csv,json,random,zipfile,hashlib
from collections import Counter
V5=ROOT.parent/'gsn-online'
V6=ROOT.parent/'gsn-joint'
def audit():
    views=base.read_csv(V5/'metrics/input5_views.csv')
    combined=[];summary=[]
    for sc in SCENES:
        v=sorted((z for z in views if z['scene']==sc),key=lambda z:int(z['uid']))
        logs=base.read_csv(V5/f'metrics/train_relief_{sc}.csv')
        old=base.read_csv(V9/f'render/{sc}/trust_rgb.csv')
        held={int(z['view']) for z in old}
        cold=json.loads((V6/f'input/{sc}.json').read_text())
        coldheld={int(x)for x in cold['held']};coldtrain={int(x)for x in cold['train']}
        with zipfile.ZipFile(V5/f'checkpoints/relief/{sc}.zip')as z:
            info=json.loads(z.read('success.json'))
        cfg=info['cfg']['training']['camera_sampler']
        assert cfg['type']=='planned_random'and cfg['split']=='train'and cfg['refresh_each_epoch']
        available=[q['name']for q in v]
        count=int(logs[-1]['step'])
        def simulate(names):
            rng=random.Random(cfg['seed']);order=[]
            assert len(names)>0
            while len(order)<count:
                now=names.copy();rng.shuffle(now);order+=now
            return order[:count]
        order=simulate(available)
        sha=hashlib.sha256(''.join(x+'\n'for x in order).encode()).hexdigest()
        exact=sha==info['view_digest']
        sampled={int(x['view'])for x in logs}
        hits=Counter(int(q)for q in order)
        print(sc,exact,len(available),len(sampled),len(held),len(held&sampled),len(held&set(hits)),len(coldheld),len(coldtrain),len(held&coldheld),flush=True)
        if not exact:
            print('mismatch',available,logs[0]['view'],order[0],flush=True)
            continue
        assert all(order[int(y['step'])-1]==y['view']for y in logs)
        assert not coldheld&coldtrain
        summary.append(dict(scene=sc,steps=count,schedule_sha=sha,exact=int(exact),all_cameras=len(hits),held=len(held),seen_held=len(held&set(hits)),sampled_held=len(held&sampled),cold_held=len(coldheld),cold_train=len(coldtrain),intersection=len(held&coldheld)))
        for vid in sorted(set(hits)|coldheld|coldtrain|held):
            combined.append(dict(scene=sc,view=vid,v5_visits=hits[vid],trace_sample=int(vid in sampled),
                 v10_hold=int(vid in held),v6_cold_hold=int(vid in coldheld),v6_cold_train=int(vid in coldtrain)))
    if len(summary)==8:
        base.write_csv(ROOT/'metrics/r10_audit.csv',summary)
        base.write_csv(ROOT/'metrics/r10_provenance.csv',combined)
if __name__=='__main__':audit()
