"""Replay only the dev prompt ledger. Optional positional argument rebuilds it from the dev trigger directory."""
import csv, hashlib, sys, json
from pathlib import Path
root=Path(__file__).resolve().parent
schedule=list(csv.DictReader(open(root/'../../metrics/schedule.csv')))
fields='seeds waves same cross events terminal aliases touched stop wait'.split()
def build(folder):
    import numpy as np
    def read(tag,ver):
        with np.load(folder/f'{tag}_{ver}.npz',allow_pickle=False) as src:
            return {k:src[k] for k in fields+['ids','offsets']}
    def key(x):return hashlib.sha256(x.astype('<i4',copy=False).tobytes()).hexdigest()
    saved=None
    with open(root/'ledger.csv','w') as f:
        for tag in sorted({s['tag'] for s in schedule}):
            old,new=read(tag,'U18'),read(tag,'T1')
            assert np.array_equal(old['seeds'],new['seeds'])
            for q in range(len(old['seeds'])):
                row=dict(tag=tag,q=q)
                sample={}
                for name,x in [('old',old),('new',new)]:
                    for k in fields:row[name+k]=int(x[k][q])
                    a,b=x['offsets'][q:q+2]
                    ids=x['ids'][a:b]
                    row[name+'n']=len(ids)
                    row[name+'queue']=key(ids)
                    row[name+'set']=key(np.sort(ids))
                    assert len(np.unique(ids))==len(ids)
                    sample[name]=ids
                assert np.array_equal(np.sort(sample['old']),np.sort(sample['new']))
                if not saved:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                    saved='header'
                if saved=='header' and row['oldcross']>row['newcross'] and row['oldqueue']!=row['newqueue'] and len(ids)<5000:
                    saved=tag+':'+str(q)
                    (root/'example.json').write_text(json.dumps(dict(tag=tag,q=q,**{n:v.tolist() for n,v in sample.items()})))
                writer.writerow(row)
if len(sys.argv)>1:build(Path(sys.argv[1]))
rows=list(csv.DictReader(open(root/'ledger.csv')))
ref={(s['tag'],int(s['q'])):s for s in schedule}
assert len(rows)==len(ref)==len(schedule)==1200
example=json.loads((root/'example.json').read_text())
from collections import Counter
out=Counter(); tags=set()
for r in rows:
    k=r['tag'],int(r['q']);s=ref.pop(k)
    tags.add(k[0])
    num=lambda field:int(r[field])
    order=r['oldqueue']==r['newqueue']
    assert int(s['order'])==int(order) and int(s['member'])==1
    assert r['oldset']==r['newset']
    for field in ['waves','n','seeds','terminal','aliases','touched','stop','wait']:
        assert r['old'+field]==r['new'+field],(k,field)
    for name in ['old','new']:
        get=lambda field:num(name+field)
        assert get('n')==1+get('same')+get('cross')+get('terminal')+get('aliases')
        assert get('touched')==get('same')+get('cross')+get('terminal')+get('stop')+get('wait')
        for fld in ['same','cross']:
            assert r[name+fld]==s[('new_' if name=='new' else '')+fld]
        for fld in ['same','cross','events','n']:out[name+fld]+=num(name+fld)
        if k==(example['tag'],example['q']):
            from struct import pack
            x=example[name]
            assert hashlib.sha256(pack('<'+'i'*len(x),*x)).hexdigest()==r[name+'queue']
    delta=num('oldcross')-num('newcross')
    assert delta==num('newsame')-num('oldsame')==int(s['dt']) and delta>=0 and int(s['beats'])==0
    assert num('oldwaves') >= 1+int(num('oldterminal')>0)
    out['causal_depth']+=num('oldwaves')-1-int(num('oldterminal')>0)
    out['terminal_groups']+=num('oldterminal')>0
    out['changes']+=delta>0;out['relabelled']+=delta
    out['reordered']+=not order;out['reordered_only']+=not order and not delta
    out['prompts']+=1;out['valid']+=num('oldseeds')>=0
assert not ref and sorted(example['old'])==sorted(example['new']) and example['old']!=example['new']
assert len(tags)==32
print(json.dumps(dict(out,tags=len(tags),example=[example['tag'],example['q']]),indent=2))
