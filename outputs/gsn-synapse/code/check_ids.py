from emit import *
import json,csv
d={}
for t in csv.DictReader((ROOT/'metrics/check.csv').open(encoding='utf-8-sig')):
    if t['source']=='True' and int(t['seed'])>=0:d.setdefault(t['scene'],{})[int(t['seed'])]=None
for sc,tests in d.items():
    e=Emitter(sc)
    for s in tests:
        ids=e.query(s)
        a=2166136261
        for i in ids:a=((a^int(i))*16777619)&0xffffffff
        tests[s]=a
(ROOT/'metrics/raw_id_hash.json').write_text(json.dumps(d))
