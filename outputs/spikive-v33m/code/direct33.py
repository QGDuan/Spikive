"""Add SAM2 co-activation targets on the same firing-prefix synapses without changing the graph."""
from joint import *
def direct(s):
 f=M/f'direct/{s}.json'
 if f.exists():return
 original=baseline(s);design=original['fit']['V33']['design']
 r,truth,valid,sample=data(s)
 meta=read(M/f'labels/edge/{s}.json')
 path=DATA/f'labels/edge/{s}.npz'
 assert meta['input']==file_sha(DATA/f'edges/{s}.npz') and meta['labels']==file_sha(path)
 assert meta['teacher']==sample['labels']
 with np.load(path,allow_pickle=False) as e:
    pre=[]
    for pos,obs in (('inter','union'),('yes','den')):
        n,N=e[pos].astype('f8'),e[obs].astype('f8')
        assert np.all(n<=N)
        pre.extend([gpu(n/N.clip(min=1)),gpu((N>0).astype('f8'))])
 pre[1]=pre[1]*r['both'];pre[3]=pre[3]*r['vis']
 assert pre[1].sum()>0 and pre[3].sum()>0
 tic=now()
 rec=fit_mask(r,'V33',design,gpu(np.ascontiguousarray(truth[:,[0,3,2]])),gpu(valid.astype('f8')),pre)
 m=dict(rec.pop('parameters'),law=design['law'],angle=design['angle'])
 dump(f,dict(scene=s,source=original['source'],models={'V33D':m},fit=rec,ms=now()-tic,inputs=meta['labels'],usable=[int(pre[1].sum()),int(pre[3].sum())]))
 print(s,round(m['edge'],4),round(m['crossW'],4),round(m['emit'],4),rec['converged'],round(now()-tic),flush=True)
if __name__=='__main__':
 setup()
 for s in (sys.argv[1:] or SC):direct(s);gc.collect();t.cuda.empty_cache()
