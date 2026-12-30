"""Structural audit from packed bytes. Never invoke evaluation or open any label."""
from native8 import *
from table6 import write

def validate_graph(a,n):
    degree=np.diff(a[2:n+3])
    assert int(degree.min())>=12 and int(degree.max())<=27
    words=a[n+3:]
    assert len(words)==int(a[1]) and np.all((words&4095)>=2048)
    targets=words>>12
    assert targets.max()<n and np.all(targets!=np.repeat(np.arange(n,dtype='u4'),degree))
    asc=targets[1:]>targets[:-1]
    asc[a[3:n+2]-1]=True
    assert np.all(asc)
    return int(degree.min()),int(degree.max()),int(np.count_nonzero((words&4095)==4095))

def main():
    receipts=[]
    for sc,p in plan.items():
        old=[]
        for teacher in TEACHERS:
            z=decoder(sc,teacher,1)
            md=json.loads((STORE/teacher/f'{sc}.ready').read_text())
            key=sha(z.f.c)
            old.append((key,sha(z.surface)))
            n=z.n
            assert not z.ptr and not z.params
            assert np.all(z.p.model[0]==1)
            for v,(loc,bits,_)in enumerate(z.f.views):
                flag=np.unpackbits(bits,axis=1)
                assert np.all(flag[0]==0)
                assert np.all(flag[1:].sum(1)==len(LEVELS))
                i=0
                for k in LEVELS:
                    assert np.all(flag[1:,i:i+k].sum(1)==1)
                    assert np.all(flag[1:,i:i+k].sum(0)>0)
                    i+=k
                valid=loc>0
                ids=z.f.winner[v,valid].astype('i4')-1
                assert np.all((ids>=LEVELS[0])&(ids<i-LEVELS[-1]))
                assert np.all(flag[loc[valid],ids])
                pos=z.f.offset[v]+1
                obs=(z.f.c[v].sum()/255.)
                for k in LEVELS:
                    assert np.isclose(z.f.mass[pos:pos+k].sum(),obs,rtol=1.e-5)
                    pos+=k
            low,high,strong=validate_graph(z.p.remote,n)
            assert validate_graph(z.p.graph,n)[:2]==(12,12)
            receipts.append(dict(scene=sc,teacher=teacher,view_count=z.f.k,visible=int(np.count_nonzero(z.f.c)),
                              confidence=key,surface=sha(z.surface),min_degree=low,max_degree=high,direct=strong,
                              relay_edges=int(z.p.remote[1]),dictionary=md['dictionary'],local=md['local'],relay=md['remote']))
            print(sc,teacher,'ok',low,high,strong,flush=True)
            del z
        assert len(set(old))==1
    assert len(receipts)==len(plan)*len(TEACHERS)
    write(ROOT/'metrics/native8_check.csv',receipts)
    # Recompute a complete dictionary and graph in memory. No old file written.
    sc=min(plan,key=lambda k:plan[k]['n'])
    teacher='dinov3'
    b,winner,_=table(sc,teacher)
    g,r=graph(xyz(sc),winner)
    ref=json.loads((STORE/teacher/f'{sc}.ready').read_text())
    for key,val in [('dictionary',b),('local',g),('remote',r)]: assert sha(val)==ref[key]
    print('fresh recomputation agrees',sc,teacher,flush=True)

if __name__=='__main__':main()
