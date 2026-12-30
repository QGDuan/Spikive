"""Run native family-membrane inference and verify the ordered trace. No labels."""
from data17 import *
from concurrent.futures import ThreadPoolExecutor
import argparse,tempfile,time,subprocess
E=RAM/'eval'
sys.path.append(str(X/'code'))
import run16 as base16
base16.R=R; base16.LIVE=LIVE
stage=base16.stage
def build(s,t,ver,methods,out,harddir):
    roots={k:v.split('+')[0]for k,v in methods.items()}
    model=base16.build(s,t,ver,roots,out,harddir)
    tag=job(s,t)
    parts=set(x for v in methods.values()for x in v.split('+')[1:])
    for key in sorted(parts):
        assert key.isalnum()
        if key in ('unbound','scale','rank','mix','blend'):continue
        if key=='bias':
            loc=Z/f'bias/models/{tag}.npz'
            a=np.load(loc)['bias17'];assert sha(a)==meta(loc)['delta']
        else:
            other=key in ('budget','margin','firing','adaptive','focus','local')
            folder='contrast' if other else 'trained'
            info='contrast' if other else 'models'
            if key in ('diffuse','flow','damp','excite','signed','biasfield'):folder=info='screen'
            if key in ('witness','decide','extend','chain','link','calibrated','correct','narrow','tuned','gated','aware','balanced','conserve','route','permit','agree','assent','avoid','reverse'):folder=info='ranges'
            if key in ('positive','confirm'):folder=info='agree'
            loc=Z/f'models/{tag}.npz'
            if not loc.is_file():loc=R/f'{folder}/{tag}.npz'
            while not loc.exists() and os.getenv('FOLLOW')=='1':time.sleep(1)
            a=np.load(loc)[key]
            assert sha(a)==meta(Z/f'train/{info}/{tag}')[key]
        assert a.shape==(2048,2048) and a.dtype in ('uint8','int8')
        model['extra'][key]=sha(a)
        a.tofile(out/key)
    model.update(methods=methods)
    return model
def execute(out,rec,rows,warm):
    (out/'meta.json').write_text(json.dumps(dict(rec,rows=rows,warm=warm)))
    subprocess.run(['node','--v8-pool-size=1',Z/'code/field17.cjs',out],check=True)
    result={}
    for tag,method in rec['methods'].items():
        summary=meta(out/tag);jr=summary['rec']
        a={k:np.array([r.get(k,0)for r in jr],dtype='f8' if k.endswith('ms')else 'i4')for k in 'seed N ms cpu_ms anchor_ms pulse_ms waves blocked same cross stop wait terminal terminalStop terminalWait invalid touched events aliases'.split()}
        a['seeds']=a.pop('seed');a['ids']=np.fromfile(out/(tag+'.bin'),'<i4')
        a['offsets']=np.r_[0,a.pop('N')].cumsum(dtype='<i4')
        assert a['offsets'][-1]==len(a['ids']) and np.array_equal(a['seeds'],[v['seed']for v in rows])
        for i,x in enumerate(jr):
            y=a['ids'][a['offsets'][i]:a['offsets'][i+1]]
            assert x['sha']==sha(y) and (not len(y)or y.max()<rec['total'] and y.min()>=0)
        result[tag]=(a,summary)
    return result
def group(sc,t,a,methods):
    start=time.monotonic()
    tag=job(sc,t);ver=a.version
    dev=E/f'dev/in/{tag}_{ver}.json'
    qry=E/f'{a.split}/in/{tag}_{ver}.json'
    seed=json.loads(qry.read_bytes());warm=json.loads(dev.read_bytes())['rows']if a.split=='blind' else []
    with tempfile.TemporaryDirectory(dir=R/'tmp')as root:
        out=Path(root);rec=build(sc,t,ver,methods,out,a.harddir)
        assert seed['ply_sha']==rec['ply'] and seed['n']==rec['total']
        result=execute(out,rec,seed['rows'],warm)
        for label,(arr,summary)in result.items():
            dst=E/a.split/'out'/f'{tag}_{label}.npz';dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.with_suffix('.part').open('wb')as f:np.savez(f,**arr)
            dst.with_suffix('.part').replace(dst)
            if a.split=='blind':
                details=dict(sha=sha(dst.read_bytes()),ids_sha=sha(arr['ids']),input=sha(qry.read_bytes()),model=rec,trace=summary)
                (Z/f'metrics/proof/{tag}_{label}.json').write_text(json.dumps(details))
            if ver=='U14' and methods[label]=='base':
                old=np.load(dst.parent/f'{tag}_U14.npz')
                for k in ('ids','offsets','seeds'):assert np.array_equal(arr[k],old[k])
    print(sc,t,round(time.monotonic()-start,2))
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('version',choices=['U14','U15','U16']);c.add_argument('methods',nargs='+')
    c.add_argument('--split',choices=['dev','blind'],default='dev')
    c.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    c.add_argument('--fields',nargs='+',choices=FIELDS,default=FIELDS)
    c.add_argument('--workers',type=int,default=5)
    c.add_argument('--harddir',type=Path,default=Z/'learn/models')
    a=c.parse_args();m=dict(x.split('=')for x in a.methods)
    if a.split=='blind':
        lock=json.loads((Z/'metrics/lock.json').read_text())
        assert all(lock['methods'][k]==v for k,v in m.items()) and all(lock['geometry'][k]==a.version for k in m)
        for k,v in lock['sha'].items(): assert sha((Z/k).read_bytes())==v,k
    (Z/'metrics/proof').mkdir(exist_ok=True)
    for s in a.scenes:stage(s,a.fields[0])
    with ThreadPoolExecutor(a.workers)as pool:
        list(pool.map(lambda pair:group(*pair,a,m),[(s,t)for t in sorted(a.fields,key=lambda x:x=='sam2')for s in a.scenes]))
