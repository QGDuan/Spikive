"""Only historical V30 physical click IDs. No scoring data or reference labels."""
from core31 import *
@t.inference_mode()
def predict(s,tag):
    cfg=read(U/f'work/{tag}/{s}.json')
    f=Field(s,cfg)
    previous=read(OLD/f'data/{s}.json')
    assert previous['source']==f.e.lock
    f.models['V30Observed']=previous['models']['Tied']['parameters']
    arrays={}
    seeds=read(OLD.parent/'judge/seeds.json')[s]
    for mode in f.models:
        rows=[pack(f.one(i,mode)['ids'],f.n)for i in seeds]
        arrays[mode]=np.stack(rows)
    with np.load(OLD/f'observed/{s}.npz')as z:assert np.array_equal(arrays['V30Observed'],z['V30Observed']),s
    target=U/f'dev/{tag}'
    target.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(target/f'{s}.npz',**arrays)
    print(s,{k:round(np.unpackbits(v).sum()/len(seeds))for k,v in arrays.items()},flush=True)
if __name__=='__main__':
    setup()
    for s in (sys.argv[2:]or SCENES):predict(s,sys.argv[1]);t.cuda.empty_cache()
