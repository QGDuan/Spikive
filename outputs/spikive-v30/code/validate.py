"""Read-only end-to-end checks for the frozen V30 tables and deployed geometry."""
from release import *
from collections import Counter
K=D.parent/'spikive-v30/masked'
def check():
 test()
 live=js(V/'studio/proof/live/http.json')
 assert live['files']==js(V/'release.json')['sha']and live['conditional']==live['count']==1355
 proof=js(V/'studio/proof/replay30.json');assert proof['pass']and proof['matched']==744
 assert js(V/'metrics/live/api.json')['total']==819
 assert digest(V/'metrics/freeze.json')=='286d966391035a56137670fb81d2d154cbcf7acac0c7f95ed9677ff046e77837'
 freeze=js(V/'metrics/freeze.json')
 for k,h in freeze['inputs'].items():assert digest(V/k)==h,k
 retired=js(V/'metrics/retired.json')
 for s,inspect in freeze['items'].items():
    assert digest(V/f'work/models/{s}/main.json')==inspect['methods']
    assert digest(K/f'v12cue/{s}_sam2.npz')==retired['frozen'][s]['cue']
    assert (K/f'eval/rays/{s}.npz').is_file()
    ready=js(V/f'work/stable/ready/{s}.json');assert not ready['unassigned'] and ready['frozen']
    assert sha((V/f'work/stable/eval/learn/V30/{s}_sam2.aff').read_bytes())==ready['W']
    assert sha((V/f'work/stable/eval/learn/V30/{s}_sam2.idx').read_bytes())==ready['idx']
    assert js(V/f'free/data/{s}.json')['source']['xyz']==ready['xyz_sha']
 print('PASS records, manifests, 20 training banks')
 queries=csvread(V/'metrics/live/query.csv')
 for f,sub,suffix in [('predictions','judge',''),('extra','judge/extra','-extra')]:
    seeds=js(V/sub/'seeds.json')
    times={'V30':0,'Instant':0,'Short':0}
    for s,ids in seeds.items():
       rec=js(V/f/f'{s}.json');assert rec['seeds']==ids
       with np.load(V/f/f'{s}.npz')as z:
         for k,a in rec['methods'].items():assert len(z[k])==len(ids) and sha(z[k])==a['sha']
       with np.load(V/f'free/observed{suffix}/{s}.npz')as a,np.load(V/f'free/observed-modes{suffix}/{s}.npz')as b:
         for row in queries:
            if row['scene']!=s or row['panel']!=('extra'if suffix else'main'):continue
            q=int(row['q']);key=row['mode']
            assert ids[q]==int(row['seed'])
            alpha=a if key=='V30'else b
            assert np.unpackbits(alpha[key+'Observed'][q]).sum()==int(row['n'])
            times[key]+=1
    assert set(times.values())=={sum(map(len,seeds.values()))}
    print('PASS',sub,len(seeds),times)
 assert len(csvread(V/'metrics/isolate_details.csv'))==2871
 assert len(csvread(V/'metrics/links.csv'))==273
 for sub in ('judge','free'):
    subprocess.run(['sha256sum','--check','--quiet','qa/evidence.sha256'if sub=='free'else 'evidence.sha256'],cwd=V/sub,check=True)
 print('PASS archived scoring, free training and inference evidence')
if __name__=='__main__':check()
