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
scenes=sorted(x.stem for x in (T/'feedback/models').glob('*.json'));assert len(scenes)==28
out={};full={};traces=[]
for s in scenes:
    path=T/f'final/models/{s}.json'
    f=read(path);p=read(T/f'feedback/models/{s}.json')
    assert f['scene']==s and f['source']==p['source']
    assert f['models']['V32']==p['models']['Current'] and f['trace']==p['trace']
    for k,(mode,design) in read(T/'final/config.json').items():
        assert f['fit'][k]['design']==design and f['fit'][k]['mode']==mode
        assert f['fit'][k]['grad_error']<1.e-6
    assert f['models']['NoW']['crossW']==f['models']['NoB']['crossB']==f['models']['NoSurface']['surface']==f['models']['NoLaunch']['launch']==0.
    z=T/f'runtime/{s}.json'
    seal(z,dict(scene=s,source=f['source'],models=dict(V32=f['models']['V32'])))
    out[s]=hd(z);full[s]=hd(path);traces.append(f['trace'])
files=['code/'+k for k in ('neuron.py','event32.cpp','event32.so','repeat.cu','repeat.so','fit32.py')]+['feedback/config.json','feedback/summary.csv','final/config.json']
stamp=T/'lock.json'
lock=dict(release='V32',development='Current',raw='SAM2 V43',mask=False,runtime=out,archive=full,files={n:hd(T/n) for n in files},
          created=read(stamp)['created']if stamp.exists()else time.time(),training={k:sum(f[k] for f in traces)for k in ['rows','seeds','edges','mismatch','launch','repeated','paired']})
seal(stamp,lock)
print('V32',len(scenes),hd(stamp),lock['training'])

