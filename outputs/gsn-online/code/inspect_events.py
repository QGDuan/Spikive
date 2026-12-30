"""Auditable scalar replay of one real, labeled-after-the-fact query."""
from stage5 import OUT
from scalebatch import load_aligned
import csv,json,struct,hashlib
import numpy as np

def decode(buf,seed):
    n,k=struct.unpack_from('<II',buf);off=8;views=[]
    for i in range(k):
        h,w,r=struct.unpack_from('<III',buf,off);off+=12
        r+=2
        q=np.frombuffer(buf,'u1',count=w,offset=off);off+=w
        data=np.frombuffer(buf,'u1',h*r,offset=off).reshape(h,r);off+=h*r
        ptr=np.frombuffer(buf,'<u2',count=n,offset=off);off+=2*n
        c=np.frombuffer(buf,'u1',count=n,offset=off);off+=n
        label=int.from_bytes(data[ptr[seed],:2].tobytes(),'little')
        if c[seed] and q[label]:
            assert label>0
            views.append((i,int(q[label]),int(c[seed]),label,data,c,ptr))
    assert off==len(buf)
    def evidence(j):
        rows=[]
        for i,w,cs,label,data,c,ptr in views:
            if c[j]:
                val=w*min(cs,int(c[j]))
                vote=(int(data[ptr[j],2+(label-1)//8])>>(7-(label-1)%8))&1
                rows.append([i,val,vote])
        return rows
    return evidence
def run():
    sc='scan97'
    p,f=load_aligned(sc,archive=True)
    with open(OUT/f'metrics/aligned_{sc}.csv',encoding='utf-8-sig')as h:
        row=next(z for z in csv.DictReader(h)if z['method']=='aligned'and z['source']=='True')
    seed=int(row['seed'])
    ids,ends,reads=p.click(seed,'joint');ref=p.trace()
    assert len(ids)==int(row['n'])
    final=f.click(seed,base=ids,direct=False)['relative'];same=bool(np.array_equal(ids,final))
    assert same
    remote=bool(ref['second']);assert remote
    graph=p.remote if remote else p.graph
    n=int(graph[0]);ri=graph[2:3+n];edges=graph[3+n:]
    get=decode(p.buf,seed)
    queue=[seed];done={seed};history={};at=t=declined=delayed=0
    waves=[];events={};curve=[]
    while at<len(queue):
        t+=1;end=len(queue);waves.append(end)
        prev=(len(queue),declined,delayed)
        while at<end:
            i=queue[at];at+=1
            for packed in edges[ri[i]:ri[i+1]]:
                j=int(packed)>>12;w=int(packed)&4095
                if j in done:continue
                memory=int(p.model[0,j]);bias=int(p.model[2,j])
                h=history.setdefault(j,[])
                h.append((i,t,w))
                # The shortest triggering suffix is the event recorded by Cell.
                s=0;fired=[]
                for v in reversed(h):
                    if t-v[1]>memory:break
                    fired.append(v);s+=v[2]
                    if s>=4095:break
                if s<4095:continue
                done.add(j);lag=t-fired[-1][1]
                views=get(j);total=sum(x[1]for x in views);yes=sum(x[1]*x[2]for x in views)
                vote=100*yes/max(total,1)
                ok=yes>=13770 and vote>=bias
                if ok:queue.append(j);delayed+=int(lag>0)
                else:declined+=1
                name=None
                if ok and lag==0 and len(fired)>=2:name='sync'
                if ok and lag>0:name='delay'
                if not ok and yes>=13770 and vote>=53 and bias>53:name='learned_stop'
                if not ok and yes>=13770 and vote<bias:name=name or 'veto'
                if name and name not in events:
                    events[name]=dict(neuron=j,at=t,window=memory,bias=bias,history=h.copy(),used=fired[::-1],current=s,
                      lag=lag,observations=views,yes=yes,total=total,percent=vote,fire=ok)
        curve.append([t,end-prev[0]+(end-(waves[-2]if t>1 else 0)),len(queue)-prev[0],declined-prev[1],delayed-prev[2]])
    assert queue==ids.tolist()and waves==ends.tolist()
    assert declined==int(row['blocked']) and delayed==int(row['delayed'])
    result=dict(scene=sc,seed=seed,view=int(row['src']),xy=[int(row['x']),int(row['y'])],n=len(queue),same_after_scale=same,
        blocked=declined,delayed=delayed,waves=curve,examples=events,hash=hashlib.sha256(ids.tobytes()).hexdigest())
    (OUT/'metrics/events5.json').write_text(json.dumps(result,indent=2))
    print(sc,len(queue),len(waves),declined,delayed,[(k,r['neuron'],len(r['history']),r['window'],r['bias'],round(r['percent'],1))for k,r in events.items()])
if __name__=='__main__':run()
