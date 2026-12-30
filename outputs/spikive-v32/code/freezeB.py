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
scenes=sorted(x.stem for x in (T/'balance/models').glob('*.json'));assert len(scenes)==28
out={};full={};traces=[]
for s in scenes:
    path=T/f'retrain/models/{s}.json'
    f=read(path);p=read(T/f'balance/models/{s}.json')
    assert f['scene']==s and f['source']==p['source']
    assert f['models']['V32B']==p['models']['negative'] and f['trace']==p['trace']
    for k,(mode,design) in read(T/'retrain/config.json').items():
        assert f['fit'][k]['design']==design and f['fit'][k]['mode']==mode
        assert f['fit'][k]['grad_error']<1.e-6
    assert f['models']['V32B_NoCross']['crossW']==f['models']['V32B_NoCross']['crossB']==0.
    assert f['models']['V32B_NoSurface']['surface']==0.
    assert f['models']['V32B_Unbalanced']==read(T/f'notch/models/{s}.json')['models']['negative']
    # A fresh NoSurface optimization constrains the slope to zero but sees a different
    # gradient in the constrained coordinate. Check objective convergence, retain both full fits.
    prior=read(T/f'final/models/{s}.json')
    assert f['trace']==prior['trace'] and f['fit']['V32B_NoSurface']['mode']=='NoSurface'
    assert abs(f['fit']['V32B_NoSurface']['loss']-prior['fit']['NoSurface']['loss'])<1.e-8
    z=T/f'runtimeB/{s}.json'
    seal(z,dict(scene=s,source=f['source'],models=dict(V32B=f['models']['V32B'])))
    out[s]=hd(z);full[s]=hd(path);traces.append(f['trace'])
files=['code/'+k for k in ('neuron.py','event32.cpp','event32.so','repeat.cu','repeat.so','fit32b.py','dendrite.py')]+['balance/config.json','balance/summary.csv','retrain/config.json']
stamp=T/'lockB.json'
lock=dict(release='V32B',development='negative',raw='SAM2 V43',mask=False,runtime=out,archive=full,files={n:hd(T/n) for n in files},
          created=read(stamp)['created']if stamp.exists()else time.time(),training={k:sum(f[k] for f in traces)for k in ['rows','seeds','edges','mismatch','launch','repeated','paired']})
seal(stamp,lock)
print('V32B',len(scenes),hd(stamp),lock['training'])

