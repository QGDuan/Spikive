"""Second, prelocked ray panel. V33S shares all original V33 spikes, changes only the ranking."""
from decoder import *
import importlib.util
spec=importlib.util.spec_from_file_location("sealed33",T/"code/predict.py")
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
Session,store,drop,U,guard=helper.Session,helper.store,helper.drop,helper.U,helper.guard
from score33 import Auto,gains
import hashlib
def seal():
   names=['code/score33.py','code/current33.py','code/confirm.py','lock.json','supplement/score.json','supplement/validation.json']
   z=dict(head='V33S',optical='current',model='V33',names={n:hd(T/n)for n in names},
          data={p.name:hd(p) for p in sorted((T/'supplement/data').glob('*.json'))},decision='maximum centered, measured and held-camera forecast, equal weight',
          panel=hd(T/'judge/confirm/lock.json'))
   f=T/'supplement/lock.json'
   if f.is_file():assert read(f)==z
   else:save(f,z)
   print(hd(f),flush=True)
@t.inference_mode()
def run():
 j=T/'judge/confirm';dest=T/'confirm'
 dest.mkdir(exist_ok=True)
 new=read(j/'new-seeds.json');lock=read(T/'lock.json')
 gate=Auto(read(T/'supplement/score.json'))
 for s,si in new.items():
    p=dest/f'{s}.npz'
    if p.exists():continue
    data=defaultdict(list);reach=defaultdict(list);rows=[]
    path=T/f'runtime/{s}.json';assert hd(path)==lock['runtime'][s]
    cfg=read(path);source=cfg['source']
    f=Decoder(s,cfg);m=f.n
    for q,i in enumerate(si):
        tic=now();state=f.respond3(i,'V33')
        elapsed=now()-tic
        for k,level in [('V33','auto'),('V33Middle','middle')]:
            tic=now();o=f.choose(i,'V33',state,level,'if',False)
            store(o,k,q,i,m,rows,data,reach,elapsed+now()-tic)
        tic=now()
        h,d,x=state;cues=gains(f.ctx,d,h,i)
        index,scores=gate.choose(x,cues)
        chosen=names[index]
        o=f.choose(i,'V33',state,chosen,'if',False)
        a=o['hierarchy']
        for key in ['gain','inner','intermediate','outer','breadth']:del a[key]
        a.update(requested='auto',automatic=chosen,margin=float(scores[2]-max(scores[:2])),scores=scores)
        store(o,'V33S',q,i,m,rows,data,reach,elapsed+now()-tic)
        del state,d,h
    assert sha(cpu(f.e.token))==source['token']
    del f;drop()
    c=Session();c.process('warm',dict(scene=s,mode='V31C'))
    assert c.active.n==m and c.active.e.lock==source and c.active.base=='V31C'
    for q,i in enumerate(si):
        tic=now();o=c.active.one(i,'V31')
        store(o,'V31C',q,i,m,rows,data,reach,now()-tic)
    c.close();del c;drop()
    oldcfg=read(U/f'runtime/{s}.json')
    z=U/f'runtimeC/{s}.json'
    assert hd(z)==read(U/'lockC.json')['runtime'][s] and read(z)['source']==source
    oldcfg['models'].update(read(z)['models'])
    f=ModelC(s,oldcfg);f.prepare('V32C');assert f.n==m and f.e.lock==source
    for q,i in enumerate(si):
        tic=now();o=f.one(i,'V32C')
        store(o,'V32C',q,i,m,rows,data,reach,now()-tic)
    del f;drop()
    save(p.with_suffix('.json'),dict(scene=s,methods=list(data),n=m,events=rows,source=source))
    for dest1,arrays in [(p.with_suffix('.reach.npz'),reach),(p,data)]:
        a={k:np.stack(v)for k,v in arrays.items()}
        assert all(z.shape==(len(si),(m+7)//8)for z in a.values())
        with dest1.with_suffix('.tmp').open('wb')as file:np.savez_compressed(file,**a)
        dest1.with_suffix('.tmp').replace(dest1)
    print(s,len(si),len(rows),flush=True)
if __name__=='__main__':
    sys.addaudithook(guard);seal()
    if 'seal'not in sys.argv:setup();run()

