"""One post-hoc contrast. Independent, locked coefficients and the same event gate."""
from infer import *
from seal import check
J=HERE/'pair'
def steps():
    check()
    info=meta(J/'lock')
    for p,h in info['sha'].items():assert sha((J/p).read_bytes())==h
    body=inspect.getsource(setting)
    source="HERE/f'models/"
    assert body.count(source)==1
    space=globals().copy()
    exec(body.replace(source,"J/f'models/"),space)
    return space['setting'],dict(Pair20=info['method'])

def run_pair(st,wrap,arms):
    s,t=st;tag=job(*st)
    rows=[];length={}
    for key,path in [('main',HERE),('extra',HERE/'large')]:
        a=[r for r in read(path/'objects/seed20.csv')if (r['teacher'],r['scene'],r['geometry'])==(t,s,'U16')]
        a.sort(key=lambda r:int(r['q']))
        assert a and [int(r['q'])for r in a]==list(range(len(a)))
        rows.extend({k:int(r[k])for k in ('seed','x','y','src')} for r in a)
        length[key]=len(a)
    with tempfile.TemporaryDirectory(dir=F/'tmp')as tmp:
        d=Path(tmp)
        rec=wrap(s,t,arms,d,[])
        (name,arr,summary),=list(execute(d,rec,rows,[]))
        stored=dict(seeds=arr['seeds'],ids=arr['ids'],off=arr['offsets'])
        details=dict(scene=s,teacher=t,split=length,ply=rec['ply'],feature=rec['feature'],model=rec['model20'],
                     parameters=arms,sha={k:sha(v)for k,v in stored.items()})
        file=J/f'proof/{tag}.json'
        if file.exists():assert meta(file)==details
        else:
            np.savez_compressed(file.with_suffix('.npz'),**stored)
            file.write_text(json.dumps(details))
        print(tag,len(rows),name,flush=True)
if __name__=='__main__':
    a,b=steps()
    with ThreadPoolExecutor(5)as pool:
        list(pool.map(lambda st:run_pair(st,a,b),[(s,t)for s in SCENES for t in FIELDS]))

