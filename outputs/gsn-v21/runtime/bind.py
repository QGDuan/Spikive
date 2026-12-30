"""Pick the current PLY, activate the original soma once, then emit present descendants.
The classifier is intentionally not part of the lineage or instance computation."""
from start import *
import sys
from lock21 import validate
BRANCHES=('Pruned21','Identity21','Support21')
NATIVE=('Protected15','Protected30','Projected30')
def mount(s,t,d,arms):
    info=meta(d/'meta');src=LIVE/s/(t+'.ply');f=ply(src)[1][:,61:93]
    src_ids=np.load(src.with_suffix('.parent.npy'))
    tmp=d/'states'
    if set(arms)&set(BRANCHES):
        subprocess.run(['bash','-ec','source "$1"; "$PY" -B export21.py "$2" "$3" "$4"',
                     'bind',J/'fhgs/env.sh',s,t,tmp],check=True,stdout=subprocess.DEVNULL)
    if set(arms)&set(NATIVE):
        assert (s,t)==('scan97','sam1')
        for a in arms:
            if a not in NATIVE:continue
            subprocess.run(['bash','-ec','source "$1"; "$PY" -B cold21.py "$2" --dest "$3"',
                        'bind',J/'fhgs/env.sh',a,tmp],check=True,stdout=subprocess.DEVNULL)
    for arm in arms:
        p=tmp/arm/s/(t+'.ply')
        h=meta(p);ix=np.load(p.with_suffix('.u16.npy'));roots=np.load(p.with_suffix('.parent.npy'))
        assert sha(ix)==h['u16_index']and len(ix)==h['n'] and ix.dtype==np.int32
        assert 0<=ix.min()and ix.max()<len(f)
        assert sha(roots)==h['parent_sha']and np.array_equal(src_ids[ix],roots)
        assert np.array_equal(ply(p)[1][:,61:93],f[ix])
        if arm!='Pruned21':assert len(np.unique(ix))==len(f)
        h.update(teacher=t,scene=s,feature=info['feature'],anchor=info['ply'],model21=info['model21'])
        (d/f'{arm}.json').write_text(json.dumps(h))
        (d/f'{arm}.ply').symlink_to(p)
        ix.tofile(d/f'{arm}.uid')
def run_bound(s,t,arms,labels,batch):
    name=next(iter(labels));tag=job(s,t)
    with tempfile.TemporaryDirectory(dir=L/'tmp')as temp:
        d=Path(temp);configure(s,t,d,labels);mount(s,t,d,arms)
        command=['node','--v8-pool-size=1',RUNTIME/'bind.cjs',d,name]
        if not batch:
            subprocess.run([*command,arms[0]],check=True);return
        test=[dict(view=int(r['src']),x=int(r['x']),y=int(r['y']))for r in read(J/'objects/query21.csv')if r['scene']==s]
        other=meta(J/'objects/cameras.json')[s]
        warm=[dict(view=a['view'],x=a['size'][0]//2,y=a['size'][1]//2)for a in other]
        (d/'rays.json').write_text(json.dumps(dict(arms=arms,warm=(warm*8)[:8],test=test)))
        subprocess.run([*command,'batch'],check=True)
        ref=meta(J/f'metrics/proof/{tag}_{name}')['trace']['rec']
        src_ids=np.load((LIVE/s/(t+'.parent.npy')))
        result=[]
        for arm in arms:
            answer=json.loads((d/f'{arm}.answer').read_bytes())
            body=np.fromfile(d/f'{arm}.ids','<i4')
            uid=np.fromfile(d/f'{arm}.uid','<i4')
            k=0
            for q,(r,a)in enumerate(zip(answer,ref,strict=True)):
                orig=body[k:k+r['sourceN']];k+=len(orig)
                active=body[k:k+r['n']];k+=len(active)
                if r['hit']>=0:
                    assert active[0]==r['hit']and orig[0]==r['uid']==uid[r['hit']]
                    assert r['mother']==src_ids[r['uid']]
                assert sha(orig)==r['sourceHash']and sha(active)==r['idsHash']
                lut=np.zeros(len(src_ids),bool);lut[orig]=True
                assert np.array_equal(np.flatnonzero(lut[uid]),np.sort(active))
                assert np.array_equal(lut,lut[src_ids])
                same=r['uid']==a['seed']
                if same:assert r['sourceHash']==a['sha']
                result.append(dict(scene=s,teacher=t,arm=arm,method=name,q=q,**test[q],**{k:v for k,v in r.items() if k not in ('waves','events')},
                                   same_seed=int(same),same_mother=int(r['mother']==src_ids[a['seed']]),old=a['seed']))
            assert k==len(body)
        path=RUNTIME/'binding'/f'{tag}.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result))
        print(tag,len(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--teacher',choices=FIELDS);p.add_argument('--scene',choices=SCENES)
    p.add_argument('--method',default='U21',choices=['U21','NoMoment21','U19','U20'])
    p.add_argument('--state',default='Support21',choices=BRANCHES+NATIVE)
    p.add_argument('--batch',action='store_true')
    opt=p.parse_args()
    choices=validate()['methods'];arms={opt.method:choices[opt.method]}
    if opt.batch:
        assert opt.method=='U21'
        def batch(pair):
            s,t=pair
            if (RUNTIME/f'binding/{job(s,t)}.json').exists():return
            run_bound(s,t,BRANCHES+(NATIVE if pair==('scan97','sam1')else ()),arms,True)
        with ThreadPoolExecutor(2)as pool:
            list(pool.map(batch,[(s,t)for s in SCENES for t in FIELDS]))
    else:
        assert opt.scene and opt.teacher
        run_bound(opt.scene,opt.teacher,[opt.state],arms,False)

