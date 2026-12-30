"""Final held evaluation. Emit a single set per source. Independently replay old versions."""
from emit32 import *
from compass import ModelC
@t.inference_mode()
def run():
    lock=read(T/'lockC.json');lockB=read(T/'lockB.json')
    target=T/'probe';target.mkdir(exist_ok=True)
    reg=read(T/'judge/probe/new-seeds.json')
    for s,si in reg.items():
        p=target/f'{s}.npz'
        if p.exists():continue
        path=T/f'refine/models/{s}.json';assert hd(path)==lock['archive'][s]
        b=T/f'retrain/models/{s}.json';assert hd(b)==lockB['archive'][s]
        cfg=read(path);q=read(T/f'runtime/{s}.json')
        assert q['source']==cfg['source']==read(b)['source']
        assert cfg['models']['V32C']==read(T/f'runtimeC/{s}.json')['models']['V32C']
        cfg['models'].update(read(b)['models']);extra=list(cfg['models'])
        cfg['models'].update(q['models'])
        f=ModelC(s,cfg)
        for tag,sub,path in [('main','revision','predictions'),('extra','extra-revision','extra'),('holdout','holdout','holdout')]:
            js=T/'judge'/(''if tag=='main'else tag)
            points=read(js/'new-seeds.json').get(s)
            if not points:continue
            for mode,src in [('V32B',sub),('V32',path)]:
                with np.load(T/src/p.name) as prev:
                    saved=record(f,mode,points,mode,[])
                    assert np.array_equal(prev[mode],saved),(s,mode,tag)
        prev=T/'preprobe'/p.name
        old=read(prev.with_suffix('.json'));assert old['source']==cfg['source']
        rows=old['events']
        with np.load(prev)as z:data=dict(z)
        assert np.array_equal(data['V32'],record(f,'V32',si,'V32',[]))
        for k in extra:data[k]=record(f,k,si,k,rows)
        assert sha(cpu(f.e.token))==cfg['source']['token']
        assert all(a.shape==(len(si),(f.n+7)//8)for a in data.values())
        save(p.with_suffix('.json'),dict(scene=s,methods=list(data),events=rows,n=f.n,source=cfg['source'],previous=hd(prev)))
        with p.with_suffix('.tmp').open('wb')as file:np.savez_compressed(file,**data)
        p.with_suffix('.tmp').replace(p)
        print(s,len(si),flush=True)
        del f;drop()
if __name__=='__main__':
    sys.addaudithook(guard);setup();run()

