"""Numeric provenance and timing. Never opens new view ground truth or reference scores."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json
import numpy as np
U=Path(__file__).resolve().parents[1]
Q=U/'qa'
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(values):
    x=np.asarray(list(values),dtype='f8')
    return dict(count=int(len(x)),min=float(x.min()),median=float(np.median(x)),avg=float(x.mean()),p95=float(np.percentile(x,95)),max=float(x.max()))
def write(p,rows):
    with p.open('w')as f:
        c=csv.DictWriter(f,list(rows[0]))
        c.writeheader();c.writerows(rows)
def audit():
    s=read(Q/'session.json')
    h=H(Q/'freeze.json')
    assert s['freeze']==h and all(H(U.parents[1]/f)==v for f,v in read(Q/'freeze.json')['sha256'].items())
    parameters=[];rows=[]
    for x in sorted((U/'data').glob('*.json')):
        f=read(x)
        for mode,m in f['models'].items():
            d=dict(m);v=d.pop('parameters')
            parameters.append(dict(scene=x.stem,**d,**v,clock_s_for_four=f['seconds'],peak_MiB=f['MiB']))
        r=f['models']['Tied']['parameters']
        assert r['pair']==r['context'] and min(r[k]for k in ['pair','rho','G','edge','emit'])>0
    write(Q/'fit.csv',parameters)
    cfg=[d for d in parameters if d['objective']=='Tied']
    assert len(cfg)==28 and len(parameters)==112
    info=dict(freeze=h,device=s['device'],peak_runtime_mib=s['peak_reserved_mib'],gradient_abs_max=max(m['gradient_error']for m in parameters),
              training={k:stats(z[k]for z in cfg) for k in ['steps','b','pair','G','rho','edge','emit','train','held','gradient_error','accuracy','clock_s_for_four','peak_MiB']},
              rho_capped=sum(m['rho']==.9999 for m in cfg),load_ms=stats(d['load_ms']for d in s['scenes']),
              invalid=sum(d['invalid']for d in s['scenes']),api_single=len(s['tests']),api_multi_reversal=len(s['multi']),
              multi_ms=stats(d['service_ms'] for d in s['multi']),missing=[(x['scene'],x['unobserved'],x['fired']) for x in s['missing']])
    for scope in ('predictions','extra'):
        pack=read(Q/f'{scope}.json')
        seedpath=U.parent/'judge'/('seeds.json'if scope=='predictions'else'extra/seeds.json')
        assert H(seedpath)==pack['seedsha'] and pack['freeze']==h
        seeds=read(seedpath)
        count=0;compared=0;st=[]
        for scene,v in pack['sha256'].items():
            p=U/f'{scope}/{scene}.npz'
            assert H(p)==v
            r=read(U/f'metrics/{scope}/{scene}.json')
            assert r['freeze']==h and r['seeds']==pack['seedsha']
            n=r['n'];points=seeds[scene];count+=len(points);compared+=r['old_dev_exact_per_arm']
            with np.load(p)as z:
                assert len(z.files)==8
                for k in z.files:
                    a=z[k]
                    assert a.shape==(len(points),(n+7)//8) and a.dtype==np.uint8
                    assert hashlib.sha256(a).hexdigest()==r['arrays'][k]
                    x=np.unpackbits(a,axis=1,bitorder='big')
                    assert not x[:,n:].any() and x[np.arange(len(points)),points].all()
            st.extend(r['events'])
        assert count==pack['count'] and len(st)==8*count
        public=[d for d in s['tests'] if d['group']==scope]
        for mode in sorted({e['method'] for e in st}):
            a=[z for z in st if z['method']==mode]
            seen=sum(x['seen']for x in a)
            cross=sum(x['cross']for x in a)
            fired=sum(x['fired']-1 for x in a)
            rows.append(dict(scope=scope,mode=mode,points=len(a),observed=sum(x['observed']for x in a),
                             median_query_ms=np.median([x['query_ms']for x in a]),p95_query_ms=np.percentile([x['query_ms']for x in a],95),
                             median_prop_ms=np.median([x['propagate_ms']for x in a]),p95_prop_ms=np.percentile([x['propagate_ms']for x in a],95),
                             extra_firings=fired,history_needed=cross,history_fraction=cross/max(1,fired),
                             waves_with_history=sum(x['cross']>0 for x in a),total_seen=seen,blocked=sum(x['blocked']for x in a)))
        info[scope]=dict(count=count,scenes=len(pack['sha256']),replay_old=compared,arms=8,
                 session={m:{k:stats(d[k]for d in public if d['mode']==m) for k in ('propagate_ms','ms','service_ms','fired')}for m in ('V30','Instant','Short')})
    write(Q/'events.csv',rows)
    (Q/'summary.json').write_text(json.dumps(info,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(info['device'],info['peak_runtime_mib'],'MiB',info['api_single'],info['api_multi_reversal'],info['invalid'])
    for group in ('predictions','extra'):
        print(group,info[group]['session']['V30'])
if __name__=='__main__':audit()
