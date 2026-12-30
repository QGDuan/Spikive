"""One event decode per prompt, revision-only archives for old panels and a complete holdout."""
from emit32 import *
from dendrite import Both
@t.inference_mode()
def forwardB():
    lock=read(T/'lockB.json');jobs={}
    for tag,out in [('main','revision'),('extra','extra-revision'),('holdout','holdout')]:
        j=T/'judge'/('' if tag=='main'else tag);dest=T/out;dest.mkdir(exist_ok=True)
        new=read(j/'new-seeds.json')
        for s,si in new.items():
            picks=read(T/f'metrics/{tag}-picks/{s}.json')
            assert [a['id']for a in picks['after']['picks']]==si
            if (dest/f'{s}.npz').exists():continue
            jobs.setdefault(s,[]).append((tag,dest,si))
    for s,panels in jobs.items():
        path=T/f'retrain/models/{s}.json';assert hd(path)==lock['archive'][s]
        cfg=read(path);q=read(T/f'runtime/{s}.json');assert q['source']==cfg['source']
        assert cfg['models']['V32B']==read(T/f'runtimeB/{s}.json')['models']['V32B']
        keysB=list(cfg['models']);cfg['models'].update(q['models'])
        f=Both(s,cfg)
        for tag,dir,si in panels:
            p=dir/f'{s}.npz';data={};rows=[]
            prior=T/({'main':'predictions','extra':'extra','holdout':'preblind'}[tag])/p.name
            assert prior.exists()
            old=read(prior.with_suffix('.json'));assert old['source']==cfg['source']
            prev=record(f,'V32',si,'V32',[])
            with np.load(prior)as z:
                assert np.array_equal(prev,z['V32'])
                if tag=='holdout':data=dict(z);rows=old['events']
            for k in keysB:data[k]=record(f,k,si,k,rows)
            assert sha(cpu(f.e.token))==cfg['source']['token']
            assert all(a.shape==(len(si),(f.n+7)//8)for a in data.values())
            save(p.with_suffix('.json'),dict(scene=s,methods=list(data),events=rows,n=f.n,source=cfg['source'],previous=hd(prior)))
            with p.with_suffix('.tmp').open('wb')as file:np.savez_compressed(file,**data)
            p.with_suffix('.tmp').replace(p)
            print(tag,s,len(si),flush=True)
        del f;drop()
if __name__=='__main__':
    sys.addaudithook(guard);setup();forwardB()

