"""Lock one global choice for all scenes and publish the exact archives consumed by the CLI."""
from g10_predict import *
from g10_sh import variants,set_graph
from g10_store import payload,load_npz
import shutil

def save_release(branch,policy,kernel):
    assert (branch in ('locrep','locedge','dualtree','locbias','flow') and policy in ('normal','second','consensus')
            and kernel in ('half','full'))
    from g10_store import pack
    src=TMP/'store'/branch
    if not(src/'manifest.csv').exists():pack(branch)
    files=read(src/'manifest.csv')
    assert len(files)==32
    dest=W/'dictionaries';dest.mkdir(exist_ok=True,parents=True)
    for r in files:
        sc,t=r['scene'],r['teacher']
        path=f'{sc}_{t}.zst'
        b=(src/path).read_bytes()
        assert sha(b)==r['archive']
        (dest/path).write_bytes(b)
    shutil.copyfile(src/'manifest.csv',dest/'manifest.csv')
    (W/'release.json').write_text(json.dumps(dict(backbones=branch,sam='local',policy=policy,kernel=kernel,tag='Z',geometry='safe',folds=7),indent=2))

def deploy(sc):
    release=json.loads((W/'release.json').read_text())
    os.environ['GSN10_SOURCE']='safe'
    for t in T:
        branch=release['sam']if t in ('sam1','sam2')else release['backbones']
        z=load(sc,t,branch)
        verify=json.loads((W/f'proof/{sc}_{t}_{branch}_edges.json').read_text())
        assert all(verify[k]==v for k,v in z.meta.items())
        path=H/f'ply/{sc}/{t}.json'
        wait(path)
        file=json.loads(path.read_text())
        assert z.frozen_sha==file['feature_sha']
        seeds=get_seeds(sc,t,'safe')
        modelval=model(branch,t,sc,False)
        z.params['joint']=modelval
        graph,_,relay=variants(sc,z,amplitude=release['kernel']=='full')
        set_graph(z,graph,relay)
        if release['policy']!='normal':
            z.prompts=Calibrated(z,'T' if release['policy']=='second'else'CA')
        evidence.bind(z)
        ids=benchmark(z,t,seeds,release['tag'],mode=13)
        assert z.prompts.retries==0
        info=dict(**z.meta,held=ENV[sc],fields=file['feature_sha'],physical=file['geometry_sha'],
                  deployment=release,decoder=sha(modelval),seed_sha=sha(seeds),deployed_graph=sha(relay),
                  exported=file['ply_sha'],queries=len(seeds),selected=sum(map(len,ids)))
        proof(sc,t+'_release',info)
        print(sc,t,len(ids),info['selected'],flush=True)
        z.prompts=None;del z;gc.collect()
if __name__=='__main__':
    if sys.argv[1]=='choose':save_release(*sys.argv[2:])
    else:
        for sc in sys.argv[1:]:deploy(sc)
