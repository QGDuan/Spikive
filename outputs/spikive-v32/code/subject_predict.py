"""Decode the identical source pin once per arm. No target view or SAM2 mask is loaded here."""
from compass import *
import gc,model30
from observed import Observed
sys.path.insert(0,str(V/'code'))
from plus import Session
model30.scene=scene
def drop():
    gc.collect();t.cuda.empty_cache()
def record(f,mode,si,name,rows):
    bits=[]
    for q,i in enumerate(si):
        tic=now()
        o=f.one(i,mode);ii=o['ids']
        rows.append(dict(method=name,q=q,seed=i,n=len(ii),sha=sha(ii),cross=int(o['needs'].sum()),
                         touch=int(o['seen'].sum()),events=o['events'],blocked=int(o['block'].sum()),ms=now()-tic,
                         observed=o['observed'],propagate_ms=o['propagate_ms'],depth=int(o['ticks'].max())))
        assert ii[0]==i
        bits.append(pack(ii,f.n))
    return np.stack(bits)
def guard(event,args):
    if event=='open'and isinstance(args[0],str)and any(w in args[0] for w in ('/references/','/reference_lock','/objects.json','/images.csv','/novelty.csv','/tasks/','/enrolled.csv')):raise PermissionError(args[0])
@t.inference_mode()
def main(tag):
    j=T/'subjects';dest=j/'predictions'
    dest.mkdir(exist_ok=True);old=read(j/'seeds.json');new=read(j/'new-seeds.json');lock=read(T/'lock.json')
    for s,si in new.items():
        p=dest/f'{s}.npz'
        if p.exists():continue
        first=old[s];rows=[]
        picks=read(T/f'metrics/{tag}-picks/{s}.json')
        assert [a['id'] for a in picks['after']['picks']]==si and [a['peak']for a in picks['before']['picks']]==first
        masked=T/f'masked-{tag}/{s}.npz'
        assert read(masked.with_suffix('.json'))['seeds']==first
        with np.load(masked)as z:data=dict(z)
        f=Observed(s)
        data['V30Observed']=record(f,'V30',first,'V30Observed',rows)
        data['V30New']=record(f,'V30',si,'V30New',rows)
        m=f.n;source=f.e.lock
        del f;drop()
        c=Session();c.process('warm',dict(scene=s,mode='V31C'))
        assert c.active.n==m and c.active.e.lock==source and c.active.base=='V31C'
        data['V31C']=record(c.active,'V31',si,'V31C',rows)
        c.close();del c;drop()
        path=T/f'final/models/{s}.json'
        assert hd(path)==lock['archive'][s]
        cfg=read(path)
        for suf in ['B','C']:
            r=read(T/f'runtime{suf}/{s}.json')
            assert r['source']==cfg['source'] and hd(T/f'runtime{suf}/{s}.json')==read(T/f'lock{suf}.json')['runtime'][s]
            cfg['models'].update(r['models'])
        f=ModelC(s,cfg)
        assert f.n==m and cfg['source']==source and cfg['models']['V32']==read(T/f'runtime/{s}.json')['models']['V32']
        for k in ('V32','V32B','V32C'):
            data[k]=record(f,k,si,k,rows)
        assert all(a.shape==(len(si),(m+7)//8)for a in data.values())
        assert sha(cpu(f.e.token))==source['token']
        save(p.with_suffix('.json'),dict(scene=s,methods=list(data),n=m,events=rows,source=source))
        with p.with_suffix('.tmp').open('wb')as file:np.savez_compressed(file,**data)
        p.with_suffix('.tmp').replace(p)
        print(s,len(si),len(rows),round(t.cuda.max_memory_reserved()/2**20),flush=True)
        del f;drop()
if __name__=='__main__':
    sys.addaudithook(guard);setup()
    for tag in sys.argv[1:]:main(tag)

