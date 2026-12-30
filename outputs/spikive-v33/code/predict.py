"""Each reference decoder is loaded in turn for comparison, with no transfer of currents or weights."""
from decoder import *
import gc,model30
sys.path.insert(0,str(V/'code'))
from plus import Session
model30.scene=scene
U=T.parent/'spikive-v32'
def drop():
 gc.collect();t.cuda.empty_cache()
def guard(event,args):
 if event=='open'and isinstance(args[0],str) and any(w in args[0] for w in ('/references/','/reference_lock','/objects.json','/images.csv','/novelty.csv','/tasks/','/enrolled.csv')):raise PermissionError(args[0])
def store(o,k,q,i,n,rows,data,reach,ms):
 ii=o['ids'];seen=o['seen']
 rows.append(dict(method=k,q=q,seed=i,n=len(ii),sha=sha(ii),cross=int(o['needs'].sum()),touch=int(seen.sum()),events=o['events'],
   blocked=int(o['block'].sum()),ms=ms,observed=o['observed'],propagate_ms=o['propagate_ms'],depth=int(o['ticks'].max()),hierarchy=o.get('hierarchy')))
 assert ii[0]==i and seen[ii].all()
 data[k].append(pack(ii,n));reach[k].append(np.packbits(seen))
@t.inference_mode()
def main(scenes):
 j=T/'judge';dest=T/'predictions';dest.mkdir(exist_ok=True)
 old=read(j/'seeds.json');new=read(j/'new-seeds.json');lock=read(T/'lock.json')
 for s in scenes or new:
    si=new[s];p=dest/f'{s}.npz'
    if p.exists():continue
    first=old[s];rows=[];picks=read(T/f'metrics/main-picks/{s}.json')
    assert [a['id']for a in picks['after']['picks']]==si and [a['peak']for a in picks['before']['picks']]==first
    masked=T/f'masked-main/{s}.npz'
    assert read(masked.with_suffix('.json'))['seeds']==first
    data=defaultdict(list);reach=defaultdict(list)
    with np.load(masked)as z:data.update(dict(z))
    path=T/f'learn/models/{s}.json'
    assert hd(path)==lock['archive'][s]
    cfg=read(path);source=cfg['source']
    f=Decoder(s,cfg);m=f.n
    assert f.e.lock==source
    for mode in f.models:
        f.prepare(mode)
        for q,i in enumerate(si):
            tic=now();state=f.respond3(i,mode)
            dt=now()-tic
            arms=[(mode,'auto','if')]
            if mode=='V33':
                arms+=[('V33'+k.title(),k,'if')for k in names]+[('V33MLP','auto','mlp'),('V33Mean','auto','mean')]
            for name,level,method in arms:
                tic=now();o=f.choose(i,mode,state,level,method,False)
                store(o,name,q,i,m,rows,data,reach,dt+now()-tic)
            del state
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
    assert len(data)==13 and len(reach)==11
    for key in names:
        k='V33'+key.title()
        for r in rows:
            if r['method']=='V33' and r['hierarchy']['selected']==key:assert np.array_equal(data[k][r['q']],data['V33'][r['q']])
    save(p.with_suffix('.json'),dict(scene=s,methods=list(data),n=m,events=rows,source=source))
    for dest1,arrays in [(p.with_suffix('.reach.npz'),reach),(p,data)]:
        a={k:np.stack(v)for k,v in arrays.items()}
        assert all(z.shape==(len(si),(m+7)//8)for z in a.values())
        with dest1.with_suffix('.tmp').open('wb')as file:np.savez_compressed(file,**a)
        dest1.with_suffix('.tmp').replace(dest1)
    print(s,len(si),len(rows),round(t.cuda.max_memory_reserved()/2**20),flush=True)
if __name__=='__main__':
 sys.addaudithook(guard);setup();main(sys.argv[1:])

