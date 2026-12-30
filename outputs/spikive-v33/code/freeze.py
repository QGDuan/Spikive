"""Lock the development decision and every model before running the held panel."""
from pathlib import Path
import hashlib, time,json,sys
T=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_bytes())
hd=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def seal(p,item):
    b=json.dumps(item,ensure_ascii=False,indent=1,allow_nan=False).encode()
    if p.exists():assert p.read_bytes()==b,p
    else:
        p.parent.mkdir(exist_ok=True)
        with p.open('xb')as f:f.write(b)
scenes=sorted(x.stem for x in (T/'learn/models').glob('*.json'));assert len(scenes)==28
out={};full={};traces=[]
for s in scenes:
    path=T/f'learn/models/{s}.json'
    f=read(path);p=read(T/f'triple/models/{s}.json')
    assert f['scene']==s and f['source']==p['source']
    assert f['models']['V33']==p['models']['Nested'] and f['trace']==p['trace']
    for k,(mode,design) in read(T/'learn/config.json').items():
        assert f['fit'][k]['design']==design and f['fit'][k]['mode']==mode and f['fit'][k]['grad_error']<1.e-6
    for tag,keys in [('Time',['adapt','fine_adapt']),('Local',['inhibit','fine_local']),('Cross',['crossW','crossB'])]:
        assert all(f['models']['V33No'+tag][k]==0 for k in keys)
    z=T/f'runtime/{s}.json'
    seal(z,dict(scene=s,source=f['source'],models=dict(V33=f['models']['V33'])))
    out[s]=hd(z);full[s]=hd(path);traces.append(f['trace'])
files=['code/'+k for k in ('neuron.py','event32.cpp','event32.so','repeat.cu','repeat.so','compass.py','dendrite.py','event33.cpp','event33.so','brain.py','tri.py','sense.py','train.py','pairs.py','teach.py','readout.py','decoder.py')]+['learn/config.json','learn/readout.json','learn/forecast.json','triple/config.json']
stamp=T/'lock.json'
lock=dict(release='V33',development='Nested, independent camera forecast, zero margin, pooled fit',raw='SAM2 V43',mask=False,runtime=out,archive=full,head=hd(T/'learn/readout.json'),code={n:hd(T/n)for n in files},pairs={s:hd(T/f'triple/pairs/{s}.json')for s in scenes},created=read(stamp)['created']if stamp.exists()else time.time(),training={k:sum(f[k]for f in traces)for k in ['rows','seeds','edges','mismatch','launch','repeated','paired']})
seal(stamp,lock)
print('V33',len(scenes),hd(stamp),lock['training'])
