"""Compare every spike time, membership and edge-read count, including DTU and randomized networks."""
import itertools, time,sys, json,csv
import numpy as np
from pathlib import Path
from compact import Decoder,compile_edges
from native import Fast
from pulse import Network
root=Path(__file__).resolve().parents[1]
def read(file):
    with open(root/'metrics'/file,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check(a,b):
    assert np.array_equal(a[1],b[1]) and a[2]==b[2]
    def canonical(q):
        ids,ends,_=q
        return ids[np.lexsort((ids,np.repeat(np.arange(len(ends)),np.diff(np.r_[0,ends]))))]
    assert np.array_equal(canonical(a),canonical(b))
def synthetic():
    gen=np.random.default_rng(42)
    for _ in range(50):
        n=60
        row=np.arange(n+1,dtype='i4')*6
        dst=np.hstack([gen.choice(n,size=6,replace=False) for _ in range(n)]).astype('i4')
        # Ties, exact threshold hits, two insufficient events, self loops.
        w=gen.choice([.375,.390625,.40625,.45,.46875,.5,.89,1.1],size=len(dst)).astype('f4')
        bias=-gen.choice([.75,.78125,.8125,.85,.875],size=n).astype('f4')
        a=Fast(Network(row,dst,w,bias,0))
        b=Decoder(*compile_edges(row,dst,w,bias))
        for i in range(n):check(a.click(i),b.click(i))
    print('3000 synthetic checks passed')
def measure():
    synthetic()
    where=root/'models'/'compact';where.mkdir(exist_ok=True)
    rows=[]
    tests=[x for x in read('extra.csv') if x['method']=='ray_instant_snn']
    tests.extend(x for x in read('dtu_pulse.csv') if x['view']=='23' and x['method']=='ray_instant_snn')
    for name in sorted(set(r['scene'] for r in tests)):
        points=[(int(r['seed']),int(r.get('click',0))) for r in tests if r['scene']==name]
        for mode in ('pulse','near_pulse'):
            with np.load(root/'models'/(name+'.npz')) as z:
                arrays=[z[mode+'_'+v] for v in ('row','dst','W','Bn')]
            net=Fast(Network(*arrays,0.))
            row,edge=compile_edges(*arrays)
            if mode=='pulse':np.savez_compressed(where/(name+'.npz'),row=row,edge=edge)
            fast=Decoder(row,edge)
            for seed,click in points:
                if seed<0:continue
                a,b=net.click(seed),fast.click(seed)
                check(a,b)
                row_data=dict(scene=name,mode=mode,seed=seed,click=click,n=len(a[0]),waves=len(a[1]),reads=a[2],bytes_float=sum(x.nbytes for x in arrays),bytes_int=row.nbytes+edge.nbytes)
                if click==0:
                    # Alternate order. Includes Python dispatch and copying selected IDs and wave offsets.
                    times=[[],[]]
                    for t in range(32):
                        for i in [t%2,1-t%2]:
                            f=[net,fast][i]
                            begin=time.perf_counter_ns()
                            f.click(seed)
                            elapsed=(time.perf_counter_ns()-begin)*.001
                            if t>=2:times[i].append(elapsed)
                    row_data.update(float_us=float(np.median(times[0])),int_us=float(np.median(times[1])))
                else:row_data.update(float_us='',int_us='')
                rows.append(row_data)
        print(name,len(points))
    with (root/'metrics/compact.csv').open('w',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    print('pair-wise spike times, memberships and reads verified',len(rows))
    for mode in ('pulse','near_pulse'):
        one=[r for r in rows if r['mode']==mode and not r['click'] and not r['scene'].startswith('scan')]
        models={r['scene']:r for r in one}
        print(mode,len(one),*[np.median([r[k] for r in one]) for k in ['float_us','int_us']],*[sum(r[k] for r in models.values()) for k in ['bytes_float','bytes_int']])
if __name__=='__main__':measure()
