"""Write supplementary per-target summaries, without influencing evaluation."""
from fresh12_sample import OUT,csvread,table
from collections import defaultdict
from statistics import mean
pool=defaultdict(list)
for z in csvread(OUT/'fresh12_pairs.csv'):
    if z['source']=='1':pool[z['scene'],z['idx'],z['target']].append(z)
assert len(pool)==60
targets=[]
for (sc,idx,name),records in pool.items():
    assert len(records)==12
    avg={k:mean(float(r[k])for r in records)for k in ('v11','v12','delta','p11','p12','r11','r12')}
    targets.append(dict(scene=sc,idx=idx,name=name,**avg))
(OUT/'fresh12_targets.csv').write_bytes(table(targets))
