"""Run native family-membrane inference and verify the ordered trace. No labels."""
from data16 import *
from concurrent.futures import ThreadPoolExecutor
import argparse,tempfile,time,subprocess
E=RAM/'eval'
def stage(s,t):
    d=R/'stage'/job(s,t)
    if not d.with_suffix('.json').exists():subprocess.run(['node',Z/'code/origins16.cjs',s],check=True)
def params(s,t):
    tag=job(s,t);d=R/'mix'/tag
    proof=meta(Z/'models'/tag)
    if not d.with_suffix('.raw').is_file():
        with np.load(Z/f'models/{tag}.npz')as z:
            for k in z.files:
                assert sha(z[k])==proof[k];z[k].tofile(d.with_suffix('.'+k))
        w=[np.fromfile(R/f'stage/{tag}.w','u1')]+[np.load(U/f'refit/{k}/models/{tag}.npz')['gain']for k in ('X','I')]
        w=np.stack(w);assert sha(w)==proof['raw'];w.tofile(d.with_suffix('.raw'))
    return proof
def build(s,t,ver,methods,out,harddir):
    src={'U14':V/'ply','U15':U/'ply','U16':LIVE}[ver]/s/(t+'.ply')
    tag=job(s,t);d=R/'stage'/tag
    stage(s,t)
    rec=meta(d);n=meta(V/f'ply/{s}/{t}.ply')['n']
    _,x=ply(src)
    if ver=='U14':p=np.arange(n,dtype='i4')
    else:
        p=np.load(src.with_suffix('.parent.npy'))
        assert sha(p)==meta(src)['parent_sha'] and np.array_equal(p[:n],np.arange(n))
    f=x[:n,61:93]
    if ver=='U15':f=ply(V/f'ply/{s}/{t}.ply')[1][:,61:93]
    elif ver=='U16':assert np.array_equal(f[p],x[:,61:93])
    assert sha(f)==rec['feature']
    # Surface optical mass as a symmetric barycentre. Children never add membrane votes.
    xyz=x[:n,:3].copy()
    if n<len(p):
        ids=p[n:];assert len(set(ids))==len(ids)
        def mass(y):return np.exp(y[:,55].astype(float)+y[:,56])/(1.+np.exp(-y[:,54].astype(float)))
        a=mass(x[ids]);b=mass(x[n:])
        xyz[ids]=xyz[ids]+(x[n:,:3]-xyz[ids])*(b/(a+b+1e-35))[:,None]
    p=p.astype('<i4')
    for k,v in dict(parent=p,xyz=xyz,features=f).items():v.tofile(out/k)
    (out/'adj').symlink_to(R/f'stage/{s}.adj')
    rec['extra']={};rec['packs']={}
    for mode in set(methods.values()):
        if mode=='hard':fp=harddir/f'{tag}.npz'
        elif mode.startswith('group'):
            arm=mode[5:];assert arm.isalpha()
            fp=Z/f'compact/{arm}/{tag}.npz'
            if not fp.is_file():fp=R/f'contacts/{arm}/{tag}.npz'
        else:continue
        while not fp.is_file() and os.getenv('FOLLOW16')=='1':time.sleep(1)
        with np.load(fp)as b:
            rec['packs'][mode]=dict(codes=sha(b['codes']),gain=sha(b['gain']))
            assert b['codes'].shape==(n,) and b['gain'].size==2048*2048
            b['codes'].tofile(out/(mode+'.codes'));b['gain'].tofile(out/(mode+'.W'))
    joint=set(methods.values())-set(rec['packs'])-{'base'}
    if joint:
        proof=params(s,t)
        for mode in joint:
            if '_' not in mode:continue
            key=mode.split('_')[1];assert key.isalpha()
            a=R/'study'/key/tag
            if not (out/key).exists():(out/key).symlink_to(a)
            rec['extra'][key]=sha(a.read_bytes())
        for k in ('codes','raw','cal','alpha'):(out/k).symlink_to(R/f'mix/{tag}.{k}')
    else:
        (out/'codes').symlink_to(d.with_suffix('.c'));(out/'raw').symlink_to(d.with_suffix('.w'))
        proof=dict(codes=rec['idx'],raw=rec['W'])
    rec.update(scene=s,teacher=t,n=n,total=len(p),xyz=sha(xyz),parent=sha(p),methods=methods,ply=meta(src)['ply_sha'],factors=proof)
    return rec
def execute(out,rec,rows,warm):
    (out/'meta.json').write_text(json.dumps(dict(rec,rows=rows,warm=warm)))
    subprocess.run(['node','--v8-pool-size=1',Z/'code/field16.cjs',out],check=True)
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
