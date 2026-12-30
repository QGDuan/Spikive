from pathlib import Path
import sys,os
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parent/'context/code'))
import engine
import predict as p
from common import *
def alternative(rec,arm):
    assert arm=='Reach'
    return engine.Field(rec,'Context',R/'models')
p.Field=alternative
def lock(sub):
    d=R/sub;plan=d/'metrics/plan.json';assert not plan.exists()
    old=read(Z/'large/metrics/plan.json')
    files=[Z/'large'/k for k in old['sha']]
    files+=[R/'addresses.json',Z/'large/metrics/plan.json']+list((R/'code').glob('*.py'))+list((R/'models').glob('*.*'))
    for s in SCENES:
        k=f'{s}_sam2_Context.json';a=read(R/'models'/k);b=read(Z/'context/models'/k)
        assert all(a[q]==b[q]for q in ('weights','energy','tokens','xyz','graph','trainsha','valsha','lookup','basis')if q in a)
        assert a['from_checkpoint']==hd(Z/'context/models'/k) and a['added']>0
    save(plan,dict(primary='Reach',baseline='Context',arms=['Reach'],cohort=sub,
      timing='Supplement decided after seeing cohort A, before any scores of cohort B. Separate secondary intervention, do not mix with original endpoints.',
      intervention='For each source, sample geometrically closest location at its learned length along its 16 directions. Suppress duplicate addresses; identical W, B, temporal parameter, optical support and stopping function. No relay.',
      sha={os.path.relpath(k,d):hd(k) for k in files}))
    print(sub,hd(plan))
def run(sub):
    assert os.sched_getaffinity(0)=={7}
    p.Z=d=R/sub;cohort=Z if sub=='back'else Z/'large'
    p.SD=cohort/'judge/seeds.csv'
    plan=d/'metrics/plan.json';lock=d/'metrics/predictions.json'
    assert not lock.exists()
    assert all(hd(d/k)==v for k,v in read(plan)['sha'].items())
    assert read(cohort/'eval/protocol.json')['sha']['seeds']==hd(p.SD)
    out=[]
    for s in SCENES:
        rec=load(s);seeds=p.seeds(s)
        name=s+'_sam2_Reach'
        ev=d/f'events/{name}.json';file=d/f'predictions/{name}.npz'
        if not ev.exists():p.predict(rec,'Reach',seeds)
        assert read(ev)['prediction_sha']==hd(file)
        with np.load(file)as z:assert np.array_equal(z['seeds'],seeds)
        out.extend((ev,file));del rec
    save(lock,dict(plan=hd(plan),seeds=hd(p.SD),sha={str(k.relative_to(d)):hd(k)for k in sorted(out)}))
    print('locked',hd(lock))
if __name__=='__main__':
    assert sys.argv[2]in ('back','extra')
    {'plan':lock,'run':run}[sys.argv[1]](sys.argv[2])
