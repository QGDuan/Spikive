"""Use a common frozen geometry and one independent W/B bundle per teacher."""
import run18
from data18 import *
import argparse,tempfile,subprocess
from concurrent.futures import ThreadPoolExecutor
N=Path(__file__).resolve().parents[1]
D=Path('/dev/shm/gsn19')
E=D/'eval'
BASE='groupspread+bias+confirm+up+bundle+radius'
BASELINES={'U16':'groupspread','U17':'groupspread+bias+confirm','U18':BASE}
K=2048
def values(tag,key,info):
    vector=key in {'jfeature','jreceiver','soma'}
    dtype='<f4' if vector else 'i1' if key.endswith(('bias','gain')) else 'u1'
    shape=(info['soma']['n'],) if key=='soma' else (K,) if vector else (K,K)
    src=D/f'fit/{tag}.{key}'
    if src.exists(): out=np.fromfile(src,dtype).reshape(shape)
    else:
        with np.load(N/f'models/{tag}.npz')as pack:out=pack[key]
    assert out.dtype==np.dtype(dtype) and out.shape==shape and sha(out)==info['files'][key]
    return out
def build(s,t,methods,d,contacts=None):
    tag=job(s,t)
    info=meta(N/f'metrics/fit/{tag}') if (N/f'metrics/fit/{tag}.json').exists()else {'files':{}}
    optional=set(info['files'])|{'sync','unique','separate','offset','noPair','noSimilarity','current','hardStop','noInput','noCos','broad','temper','conflict','cohere','reliable','shrink','spreadTrust'}
    roots={k:'+'.join(q for q in v.split('+') if q not in optional)for k,v in methods.items()}
    if any('offset' in v for v in methods.values()):roots['_anchor']='groupspread+bias'
    if any('shrink' in v or 'spreadTrust' in v for v in methods.values()):roots['_gain']='groupspread+confirm'
    rec=run18.build(s,t,'U16',roots,d,None)
    rec.update(methods=methods,contacts=contacts)
    for key in {x for v in methods.values() for x in v.split('+') if x in info['files']}:
        assert (info['scene'],info['teacher'],info['address'])==(s,t,rec['packs']['groupspread']['codes'])
        assert rec['packs']['groupspread']['gain']==info['previousW'] and rec['parent']==info['parent']
        a=values(tag,key,info)
        a.tofile(d/key)
        rec['extra'][key]=sha(a)
    return rec
def execute(out,rec,rows,warm):
    (out/'meta.json').write_text(json.dumps(dict(rec,rows=rows,warm=warm)))
    subprocess.run(['node','--v8-pool-size=1',N/'code/field19.cjs',out],check=True)
    for tag in rec['methods']:
        summary=meta(out/tag);jr=summary['rec']
        a={k:np.array([r.get(k,0) for r in jr],dtype='f8' if k.endswith('ms')else 'i4')for k in 'seed N ms cpu_ms anchor_ms pulse_ms waves blocked same cross stop wait terminal terminalStop terminalWait invalid touched events aliases'.split()}
        a['seeds']=a.pop('seed');a['ids']=np.fromfile(out/(tag+'.bin'),'<i4')
        a['offsets']=np.r_[0,a.pop('N')].cumsum(dtype='<i4')
        assert a['offsets'][-1]==len(a['ids']) and np.array_equal(a['seeds'],[v['seed']for v in rows])
        for i,x in enumerate(jr):
            y=a['ids'][a['offsets'][i]:a['offsets'][i+1]]
            assert x['sha']==sha(y) and (not len(y)or y.max()<rec['total'] and y.min()>=0)
            assert len(y)==len(np.unique(y))
        yield tag,a,summary
def group(s,t,methods,split):
    tag=job(s,t)
    dev=E/f'dev/in/{tag}_U16.json'
    qry=E/f'{split}/in/{tag}_U16.json'
    seed=json.loads(qry.read_bytes());warm=json.loads(dev.read_bytes())['rows'] if split=='blind' else []
    touch=[k for k in methods if k in ('U17','U18','U19')] if split=='blind' else []
    with tempfile.TemporaryDirectory(dir=D/'tmp')as tmp:
        d=Path(tmp);rec=build(s,t,methods,d,touch)
        assert seed['ply_sha']==rec['ply'] and seed['n']==rec['total']
        for label,arr,summary in execute(d,rec,seed['rows'],warm):
            dst=E/split/'out'/f'{tag}_{label}.npz';dst.parent.mkdir(parents=True,exist_ok=True)
            if split=='dev'and label in BASELINES:
                old=meta(Z/f'metrics/proof/{tag}_{label}')
                assert old['ids_sha']==sha(arr['ids']),label
            if label in touch:
                f=E/'contacts'/f'{tag}_{label}.npy';f.parent.mkdir(exist_ok=True)
                bits=np.fromfile(d/(label+'.touch'),'u1').reshape(len(seed['rows']),-1)
                assert bits.shape[1]==(rec['n']+7)//8 and np.array_equal(np.unpackbits(bits,axis=1).sum(1),arr['touched']+(arr['seeds']>=0))
                with f.with_suffix('.tmp').open('wb')as w:np.save(w,bits)
                f.with_suffix('.tmp').replace(f)
            with dst.with_suffix('.part').open('wb')as f:np.savez(f,**arr)
            if split=='blind':
                details=dict(sha=sha(dst.with_suffix('.part').read_bytes()),ids_sha=sha(arr['ids']),input=sha(qry.read_bytes()),model=rec,trace=summary)
                path=N/f'metrics/proof/{tag}_{label}.json'
                with path.open('x')as h:json.dump(details,h)
            dst.with_suffix('.part').replace(dst)
    print(tag,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='*')
    parser.add_argument('--blind',action='store_true')
    parser.add_argument('--scenes',nargs='+',default=SCENES,choices=SCENES)
    parser.add_argument('--teachers',nargs='+',default=FIELDS,choices=FIELDS)
    parser.add_argument('--workers',type=int,default=6)
    arg=parser.parse_args()
    if arg.blind:
        assert not arg.arms
        lock=meta(N/'metrics/lock')
        for k,h in lock['sha'].items():assert sha((N/k).read_bytes())==h,k
        methods=lock['methods']
    else: methods=dict(x.split('=')for x in arg.arms) if arg.arms else BASELINES
    with ThreadPoolExecutor(arg.workers)as pool:
        list(pool.map(lambda st:group(*st,methods,'blind' if arg.blind else 'dev'),[(s,t) for t in arg.teachers for s in arg.scenes]))
