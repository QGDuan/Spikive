"""Run native family-membrane inference and verify the ordered trace. No labels."""
from data18 import *
from concurrent.futures import ThreadPoolExecutor
import argparse,tempfile,time,subprocess
E=RAM/'eval'
sys.path.append(str(X/'code'))
import run16 as base16
base16.R=R; base16.LIVE=LIVE
stage=base16.stage
def build(s,t,ver,methods,out,harddir):
    roots={k:v.split('+')[0]for k,v in methods.items()}
    if harddir is None:harddir=Z/'learn/models'
    model=base16.build(s,t,ver,{k:'base' if v=='long' else v for k,v in roots.items()},out,harddir)
    tag=job(s,t)
    if 'long'in roots.values():
        with np.load(Z/f'learn/long/{tag}.npz') as l:
            model['packs']['long']=dict(codes=sha(l['codes']),gain=sha(l['spread']))
            l['codes'].tofile(out/'long.codes');l['spread'].tofile(out/'long.W')
    parts=set(x for v in methods.values()for x in v.split('+')[1:])
    for key in sorted(parts):
        assert key.isalnum()
        if key in ('half','radius','twice','pure','wide'):
            import zstandard
            def values(arm):
                blob=(Z/f'models/{tag}_{arm}.zst').read_bytes()
                return np.frombuffer(zstandard.ZstdDecompressor().decompress(blob),'<u2').reshape(-1,12)
            mode='pure' if key=='pure' else 'U16'
            var=values('U16')
            if key=='pure':var=var^values('pure')
            var=var.view('<f2')
            stamp=next(r for r in read(Z/f'learn/overlap/{mode}.csv') if r['scene']==s and r['teacher']==t)
            assert sha(var)==stamp['values'] and sha((out/'xyz').read_bytes())==stamp['xyz'] and model['adj']==stamp['adj']
            assert var.shape==(model['n'],12) and var.dtype=='<f2'
            length={'half':.5,'twice':2.,'wide':4.}.get(key,1.)
            a=np.rint(np.exp(var.astype('f')*(-.5/length**2))*4095).astype('<u2')
            a.tofile(out/key);model.setdefault('radii',{})[key]=sha(a)
            continue
        if key=='bias':
            loc=A/f'bias/models/{tag}.npz'
            a=np.load(loc)['bias17'];assert sha(a)==meta(loc)['delta']
        elif key in ('centerW','rawW','centerbias','addbias','reduceW','raiseW'):
            f=Z/f'online/contrast/{tag}.npz'
            src={'addbias':'centerbias','reduceW':'centerW','raiseW':'centerW'}.get(key,key)
            a=np.load(f)[src];assert sha(a)==meta(f)[src]
            if key=='addbias':a=np.clip(a.astype('i2')+np.load(A/f'bias/models/{tag}.npz')['bias17'],-128,127).astype('i1')
            elif key in ('reduceW','raiseW'):
                old=np.load(X/f'compact/spread/{tag}.npz')['gain'].reshape(2048,2048)
                a=(np.minimum if key=='reduceW' else np.maximum)(a,old)
        elif key in ('both','plus','minus','odds','oddsplus','oddsminus','reciprocal','regulated','cycle18'):
            w=np.load(X/f'compact/spread/{tag}.npz')['gain'].reshape(2048,2048)
            if key.startswith('odds') or key in ('reciprocal','cycle18','regulated'):
                b=np.load(A/f'bias/models/{tag}.npz')['bias17'].astype('f')/32
                if key=='reciprocal':b=(b-b.T)*.5
                if key=='regulated':b*=np.sqrt(4*(w/255.)*(1-w/255.))
                if key=='cycle18':b=np.minimum(b,b.T)
                a=np.rint(w*255./(w+(255.-w)*np.exp(-b))).clip(0,255).astype('u1')
            else:a=np.load(Z/f'online/fit/{tag}.npz')['both']
            if key.endswith('plus'):a=np.maximum(a,w)
            if key.endswith('minus'):a=np.minimum(a,w)
        elif re.fullmatch(r'(rec|src)\d+bias',key):
            u=np.load(Z/f'online/fit/{tag}.npz')
            k=int(key[3:-4]);j=int(key.startswith('src'))
            v=u['b'][u['steps'].tolist().index(k),j]
            orig=np.load(A/f'bias/models/{tag}.npz')['bias17']
            x=np.load(X/f'compact/spread/{tag}.npz')['gain'].reshape(2048,2048)
            adj=np.rint(v[None,:]*32 if j==0 else v[:,None]*32)
            a=np.clip(orig+adj*((x>0)&(x<255)),-128,127).astype('i1')
        elif key=='confirm':
            loc=A/f'models/{tag}.npz';a=np.load(loc)[key]
            assert sha(a)==meta(A/f'train/agree/{tag}')[key]
        elif key=='longbias':
            a=np.load(Z/f'learn/long/{tag}.npz')['bias17'].reshape(2048,2048)
        elif key in ('budget','rebudget'):
            a=np.load(Z/f'learn/budget/{tag}.npz')['fixed' if key=='budget' else 'new']
        elif key in {'newbias','spread18','fixed18'}:
            src='fixed'if key=='fixed18'else'models'
            with np.load(Z/f'learn/{src}/{tag}.npz')as u:
                a=u[dict(newbias='bias17',spread18='spread',fixed18='gain')[key]].reshape(2048,2048)
        else:
            assert key in 'center bundle spaced mutual unit soft self merge invert flat inc homeo adaptive down up localmix reversed evidence adaptboth bypass agreement'.split(),key
            continue
        assert a.shape==(2048,2048) and a.dtype in ('uint8','int8')
        model['extra'][key]=sha(a)
        a.tofile(out/key)
    model.update(methods=methods)
    return model
def execute(out,rec,rows,warm):
    (out/'meta.json').write_text(json.dumps(dict(rec,rows=rows,warm=warm)))
    subprocess.run(['node','--v8-pool-size=1',Z/'code/field18.cjs',out],check=True)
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
