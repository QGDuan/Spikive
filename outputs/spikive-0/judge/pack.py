from pathlib import Path
import json, os, hashlib, csv
import numpy as np
from collections import defaultdict
J=Path(__file__).resolve().parent;O=J.parents[1];T=O/'spikive-v33';M=Path(os.environ['M'])
def read(x):return json.loads(Path(x).read_bytes())
def digest(x):return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x)).hexdigest()
def table(name,recs):
    with open(J/name,'w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(recs[0]));w.writeheader();w.writerows(recs)
def pack():
    ordered=[];rays=[];checks=[];hist=[]
    for s in (J/'scenes.txt').read_text().split():
        z=read(J/'base'/f'{s}.json')
        n=z['n'];rays.extend(z['rays'])
        rec=read(T/f'masked-main/{s}.json')['methods']['W14']
        values=(M/'ordered'/f'{s}.i32').read_bytes();assert digest(values)==z['order']
        items=np.frombuffer(values,dtype='<i4')
        ptr=0
        for b in ('main','confirm','clock'):
            batch=z['batches'][b];st=read(J/'seeds'/f'{b}.json')[s]
            assert len(st)==len(batch)
            bits=np.fromfile(M/'base'/b/f'{s}.bin',dtype=np.uint8).reshape(len(batch),-1)
            assert bits.shape[1]==(n+7)//8
            for i,a in enumerate(batch):
                assert a['seed']==st[i] and a['member']==digest(bits[i])
                sel=items[ptr:ptr+a['n']]
                assert sel[0]==st[i] and digest(sel)==a['sha']
                assert np.array_equal(np.sort(sel),np.flatnonzero(np.unpackbits(bits[i])))
                assert a['same']+a['cross']+a['terminal']+1==len(sel)
                ordered.append(dict(**a,offset_i32=ptr))
                ptr+=a['n']
            if b=='main':
                with np.load(T/f'predictions/{s}.npz') as lock:assert np.array_equal(lock['W14'],bits)
                hist.extend(int(a['sha']==rec['results'][i]['sha'])for i,a in enumerate(batch))
            dest=J/'frozen'/b/f'{s}.npz';dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():
                with np.load(dest) as lock:assert np.array_equal(lock['V0.0'],bits)
            else:np.savez_compressed(dest,**{'V0.0':bits})
        assert ptr==len(items)
        checks.append(dict(scene=s,n=n,order=z['order'],graph=z['graph'],syn=z['syn'],ply=z['source'],**z['binding']))
    assert sum(hist)==len(hist)==260
    assert len(ordered)==465 and len(rays)==1246
    table('orders.csv',ordered);table('rays.csv',rays);table('binding.csv',checks)
    for b in ('main','confirm','clock','all'):
        a=[r for r in rays if r['batch']==b or b=='all']
        q=[r for r in a if r['source']]
        print(b,len(q),len(a)-len(q),'changed',sum(r['seed']!=r['main_seed'] for r in q),'mapped',sum(r['browser']!='' for r in a),sum(r['browser']!='' for r in q),'mismatch',sum(r['page_match']==0 for r in a),'same',sum(r['matched']for r in a)-len(q))
if __name__=='__main__':pack()
