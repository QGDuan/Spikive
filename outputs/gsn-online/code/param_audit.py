"""Fail on hidden scene knobs. Inspect recorded configuration, policy and actual edge ranges."""
from audit5 import *
import re,zipfile
def flatten(d,base=''):
    for k,v in d.items():
        if isinstance(v,dict):yield from flatten(v,base+k+'.')
        else:yield base+k,v
def sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def run():
    common=None;ext=set();items=[];edgecounts=[]
    gate=json.loads((M/'route5_weights.json').read_text())
    shared=json.loads((M/'shared5_weights.json').read_text())
    assert len(gate['folds'])==7 and len(shared['W'])==4 and 'folds'not in shared
    raw=(W/'corrected/libs/non_diff_mechanism/cuda_rasterizer/auxiliary.h').read_text()
    vals=dict(re.findall(r'^\s*__device__ const float cos_sim_(\w+)\s*=\s*([0-9.]+)',raw,re.M))
    assert float(vals['lambda'])==.85 and float(vals['k'])==100
    for sc in SCENES:
        env=physical(dict(scene=sc))
        assert env not in gate['folds'][env]['trained_on']
        for a in ('v5','paired'):
            t=json.loads((OUT/f'models/training_{a}_{sc}.json').read_text())
            d=t['cfg'];opt=d['optimization'];u=t['online'];start=t['start']
            assert t['scene']==sc and t['version']==a and u['exact_inheritance'] and len(u['views'])==15
            assert (start>0)==('warm_start'in d) and d['training']['save_iterations']==[opt['iterations']]
            assert (opt['densify_from_iter'],opt['densify_until_iter'],opt['opacity_reset_interval'],opt['opacity_cull'])==(
                (30000,35000,10**9,.005) if start else (500,15000,3000,.05))
            assert start in (0,30000) and t['freeze_growth_at']==480000
            check={k:v for k,v in flatten(d)if not k.startswith('warm_start.') and k not in {
             'model_path','training.save_iterations','optimization.iterations','optimization.densify_from_iter',
             'optimization.densify_until_iter','optimization.opacity_reset_interval','optimization.opacity_cull'}}
            if common is None:common=check
            assert check==common,(sc,a,check)
            ext.add(t['extension'])
            if a=='v5':first=t
            else:assert d['optimization']==first['cfg']['optimization'] and first['view_digest']==t['view_digest']
            rel=opt['iterations']-start
            items.append(dict(arm=a,scene=sc,start=start,stop=opt['iterations'],steps=rel,normal_steps=opt['iterations']-max(start,min(7000,opt['iterations'])),
                        reset_every=opt['opacity_reset_interval'],cull=opt['opacity_cull'],grow_from=opt['densify_from_iter'],
                        grow_to=opt['densify_until_iter'],configured_budget=t['freeze_growth_at'],updates=u['updates'],feature_unchanged=u['exact_inheritance'],
                        common_digest=sha(common),fold=env,shared_gate_digest=sha(shared)))
        with zipfile.ZipFile(OUT/f'checkpoints/v5/{sc}.zip') as z:
            for typ in ('rbf','relay'):
                arr=np.frombuffer(z.read(next(f for f in z.namelist() if f.endswith(f'/{sc}_{typ}.bin'))),'<u4')
                n=int(arr[0]);e=arr[3+n:];assert n==first['n'] and len(e)==int(arr[1])
                weights=e&4095
                edgecounts.append(dict(scene=sc,branch=typ,n=n,edges=len(e),minimum=int(weights.min()),weak=int((weights<4095).sum()),
                                       small=int((weights<1365).sum()),strong=int((weights==4095).sum())))
    assert len(ext)==1
    output('parameters5',items);output('weights5',edgecounts)
    (M/'common5.json').write_text(json.dumps(dict(config=common,common_digest=sha(common),shader=vals,
        current_extension_sha256=digest(Path(next(iter(ext)))),shared_gate=shared),indent=2)+'\n')
    print('common settings',len(common),'minimum current',min(q['minimum']for q in edgecounts),'edges',sum(q['edges']for q in edgecounts))
if __name__=='__main__':run()
