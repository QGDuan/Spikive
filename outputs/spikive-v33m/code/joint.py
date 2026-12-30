"""Mask loss and self-supervision update the identical 17 parameters on locked V33 traces."""
from m33base import *
sys.addaudithook(guard_train)
from maskfit import *
import gc
def data(s):
 p=DATA/f'prefix/{s}.npz'
 u=DATA/f'labels/{s}.npz'
 original=baseline(s)
 stats=read(M/f'qa/reproduce/{s}.json')
 meta=read(M/f'labels/{s}.json')
 assert stats['digest']==file_sha(p) and meta['labels']==file_sha(u)
 assert stats['token']==original['source']['token']==meta['token']
 with np.load(p,allow_pickle=False) as z:
    row,idx=z['source_index'],z['idx']
    r={k:gpu(z[k]) for k in z.files if k not in ('idx','source_index')}
 r['phase']=0
 with np.load(u,allow_pickle=False) as z:
    assert z['seeds'].tolist()==[a['seed'] for a in original['trace']['starts']]
    assert not (idx==z['seeds'][row]).any()
    den=z['den'][row,idx]
    num=z['yes'][row,:,idx]
 assert np.all(num<=den[:,None]) and den.max()>0
 truth=num.astype(np.float64)/np.maximum(1,den[:,None])
 valid=den>0
 return r,truth,valid,dict(seeds=int(len(set(row[valid]))),n=len(row),valid=int(valid.sum()),positive=truth[valid].mean(0).tolist(),views=int(den.sum()),labels=meta['labels'],prefix=stats['digest'])
def joint(s):
 f=M/f'models/{s}.json'
 if f.exists():return
 start=now();t.cuda.reset_peak_memory_stats()
 r,truth,valid,sample=data(s)
 original=baseline(s);design=original['fit']['V33']['design']
 models={'V33':original['models']['V33']};fits={}
 # The middle voltage learns the quality winner; the other two learn the area extremes.
 pair=truth[:,[0,3,2]].copy()
 shuffled=pair.copy()
 shuffled[valid]=np.random.default_rng(330109).permutation(shuffled[valid],axis=0)
 assert np.allclose(pair.sum(0),shuffled.sum(0))
 for name,target in [('V33M',pair),('V33Sham',shuffled),('V33Top',truth[:,[3,3,3]].copy())]:
    tic=now()
    info=fit_mask(r,'V33',design,gpu(np.ascontiguousarray(target)),gpu(valid.astype(np.float64)))
    info['ms']=now()-tic
    models[name]=dict(info.pop('parameters'),law=design['law'],angle=design['angle'])
    fits[name]=info
    assert info['grad_error']<1.e-6
    assert all(np.isfinite(models[name][x]) for x in theta)
 dump(f,dict(scene=s,sample=sample,source=original['source'],models=models,fit=fits,ms=now()-start,MiB=t.cuda.max_memory_reserved()//2**20))
 print(s,sample['valid'],[round(fits[n]['mask']['final']['loss'],4) for n in fits],round(now()-start),flush=True)
if __name__=='__main__':
 setup()
 order=sorted(SC,key=lambda s:((not (DATA/f'labels/{s}.npz').exists()),s!='d_kitchen',s))
 for s in sys.argv[1:] or order:
    if not (DATA/f'labels/{s}.npz').exists():continue
    joint(s);gc.collect();t.cuda.empty_cache()
