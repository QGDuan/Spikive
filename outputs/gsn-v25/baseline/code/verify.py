"""Independent replay of the registered 264 F25 queries in the V24 raw LIF kernel.
Consumes only locked 3D seeds and parameters. Comparison is an explicit second step.
"""
from countercheck import replay
from replay import D,X,S,T,sha,read,store,table
import argparse,csv,json,gzip
import numpy as np
from concurrent.futures import ProcessPoolExecutor
dest=D/'metrics/forward';seed_file=X/'judge/seeds.csv'
def plan():
    register=X/'metrics/plan.json';spec=read(register)
    for path,h in spec['sha'].items():
        if path.startswith(('models/own/','models/native/','models/receiver/','ref24/code/core.cjs','judge/seeds.csv','code/forward.cjs')):
            assert sha((X/path).read_bytes())==h,path
    with seed_file.open(encoding='utf-8-sig',newline='') as h:query=list(csv.DictReader(h))
    assert len(query)==264
    return dict(register=sha(register.read_bytes()),seeds=sha(seed_file.read_bytes()),kernel=spec['sha']['ref24/code/core.cjs'],
                runner=spec['sha']['code/forward.cjs'],n=len(query)),query
def one(inputs):
    s,t,queries=inputs
    tag=s+'_'+t
    queries=sorted(queries,key=lambda x:x['q'])
    assert [x['q'] for x in queries]==list(range(len(queries)))
    outcome=replay(s,t,queries)
    store(dest/(tag+'.json'),outcome)
    return tag,sha((dest/(tag+'.json')).read_bytes())
def decode():
    header,query=plan()
    jobs=[]
    for s in S:
        for t in T:
            requests=[dict(q=int(q['q']),seed=int(q['seed'])) for q in query if (q['scene'],q['teacher'])==(s,t)]
            assert requests
            jobs.append((s,t,requests))
    with ProcessPoolExecutor(4) as p:digests=dict(p.map(one,jobs))
    store(dest/'manifest.json',dict(plan=header,raw_sha=digests))
    print('Raw CPU replay',len(query),len(jobs),flush=True)
def compare():
    header,queries=plan();manifest=read(dest/'manifest.json')
    assert header==manifest['plan']
    checks=[];summary=[]
    for tag,h in manifest['raw_sha'].items():
        assert sha((dest/(tag+'.json')).read_bytes())==h
        reference=read(dest/(tag+'.json'));eventfile=X/'metrics/events'/(tag+'_F25.json')
        live=read(eventfile);npz=X/'predictions'/(tag+'_F25.npz')
        assert live['method']=='F25' and sha(npz.read_bytes())==live['prediction_sha']
        assert len(reference)==len(live['out'])
        s,t=tag.split('_');coded=read(X/'models/own'/(tag+'.json'))
        assert (s,t)==(live['scene'],live['teacher'])
        assert live['code']==coded['codes'] and live['W']==coded['F25']
        assert live['graph']==coded['adj'] and live['feature']==coded['feature']
        assert live['w']==read(X/'models/receiver'/(tag+'.json'))['w']
        assert live['readout']==read(X/'models/native/end14'/(tag+'.json'))['sphere']
        with np.load(npz,allow_pickle=False) as saved:
            ids=saved['ids'];off=saved['offsets']
            assert len(off)==len(reference)+1 and off[0]==0 and off[-1]==len(ids)
            for i,(a,b) in enumerate(zip(reference,live['out'])):
                assert a['q']==b['q']==i and a['seed']==b['seed']==saved['seeds'][i]
                u,v=a['ev'],b['ev']
                assert a['ids']==b['ids']==sha(ids[off[i]:off[i+1]])
                assert a['n']==b['n']==off[i+1]-off[i]
                assert a['waves']==b['waves']
                assert a['touched']==sha(saved['touched_bits'][i])
                assert a['fired']==sha(saved['fired_bits'][i])
                for key in ['same','cross','terminal']:
                    assert u.get(key,0)==v.get(key,0)==saved[key][i],(tag,i,key)
                assert b['active']==a['n']-u.get('terminal',0)
                assert u.get('touched',0)==v.get('touched',0)
                assert u.get('terminalStop',0)+u.get('terminalWait',0)==u.get('terminal',0)
                assert v.get('terminalStop',0)+v.get('terminalWait',0)==v.get('terminal',0)
                # Early stopping may turn waits into stops and shorten the event trace.
                moved=v.get('stop',0)+v.get('terminalStop',0)-u.get('stop',0)-u.get('terminalStop',0)
                assert moved>=0
                assert moved==u.get('wait',0)+u.get('terminalWait',0)-v.get('wait',0)-v.get('terminalWait',0)
                assert u.get('events',0)>=v.get('events',0)
                checks.append(dict(scene=s,teacher=t,q=i,seed=a['seed'],ordered_ids=a['ids'],selected=a['n'],core=b['active'],
                   same=u.get('same',0),cross=u.get('cross',0),terminal=u.get('terminal',0),touched=u.get('touched',0),
                   raw_events=u.get('events',0),bounded_events=v.get('events',0),wait_to_stop=moved,
                   changed_terminal_reason=v.get('terminalStop',0)-u.get('terminalStop',0),identical=1))
        summary.append(dict(scene=s,teacher=t,queries=len(reference),events_sha=sha(eventfile.read_bytes()),prediction_sha=live['prediction_sha']))
    assert len(checks)==len(queries)==264
    out={k:sum(x[k] for x in checks) for k in ('selected','core','same','cross','terminal','touched','raw_events','bounded_events','wait_to_stop','changed_terminal_reason','identical')}
    out.update(fields=len(summary),queries=len(checks),failed_seed=sum(x['seed']<0 for x in checks),changed_stops=sum(x['wait_to_stop']!=0 for x in checks),
               avoided_events=out['raw_events']-out['bounded_events'],changed_event_count=sum(x['raw_events']!=x['bounded_events'] for x in checks))
    table(dest/'queries.csv',checks);table(dest/'digests.csv',summary);store(dest/'summary.json',out)
    print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compare',action='store_true');args=p.parse_args()
    if args.compare:compare()
    else:decode()
