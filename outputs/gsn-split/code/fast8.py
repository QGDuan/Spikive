"""CPU selector acceleration for select8.Selector. No mask caching or changed weights.

C++ scans packed memberships, removes scale duplicates, constructs and
standardizes the 16 inputs, ranks candidates and computes camera weights.
Use the same NumPy matvec/matmul, sigmoid and op order as the reference so
CPU BLAS accumulation and exact ties are preserved. Single-call workspaces.

After base8.open_scene completes and before z.clicks:
    z.prompts = fast8.Selector(z, path_to_selector_weights)
or, for the trained conditional cascade:
    z.prompts = fast8.Anchor(z, path_to_selector_weights, standard=True)
    z.params["joint"] = np.fromfile(path_to_cascade_stop_weights / "stop.bin", "<f4")

Optional verify=True checks each result against the reference Python path,
and switches to it if any label or weight differs. The benchmark independently
checks all outputs and sets the fallback on the first mismatch. Its timed
blocks alternate the reference and accelerated calls. No prompt result cache.
The paired labels, scores, ordered 3D IDs and wave counts use the same shell.
CPU process data (one worker) excludes 2D projection and browser rendering.
scene_setup_ms, cpp_compile_ms, *_load_ms and *_first_head_ms are separate
from steady-state timings. Warm per-click means are computed as sum of
*_sum_ms divided by sum of n across scenes. Never average scene medians.
For cascade keys, sel denotes the standardized prior and previous fitted
gate; split denotes the same prior and the newly trained conditional gate.
Prompt/refine use the split branch in published predictions. The sel replay
for those keys is an additional diagnostic without an archived baseline.

    source code/env8.sh
    OMP_NUM_THREADS=1 "$py" code/fast8.py live live_cascade
    OMP_NUM_THREADS=1 "$py" code/fast8.py combine live live_cascade

"""
from pathlib import Path
import ctypes as ct,functools,tempfile,subprocess,json,time,hashlib
import numpy as np
import select8 as slow
P,I=ct.c_void_p,ct.c_uint32
class Data(ct.Structure):
    _fields_=[('n',I),('w',I)]+[(k,P)for k in
        'row edges feat sums key c table surf offset quality mass bg'.split()]+[('variance',ct.c_double),('par',P)]

@functools.lru_cache(None)
def library():
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'fast.so'
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared',
            '-fno-fast-math','-ffp-contract=off',str(Path(__file__).with_suffix('.cpp')),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path))
    lib.collect8.argtypes=[ct.POINTER(Data),I,P,P,ct.c_int,P,P,P,P,ct.c_int]
    lib.collect8.restype=ct.c_int
    lib.rank8.argtypes=[ct.POINTER(Data),I,P,I,P,P,P,P,P,P]
    lib.rank8.restype=None
    return lib

class Selector(slow.Selector):
    def __init__(self,z,dest,verify=False):
        super().__init__(z,dest)
        self.verified=bool(verify)
        self.fallback=False
        self.retries=0
        self.lib=library()
        self.model=self.m.base
        assert self.model.dtype==np.float32 and self.model.shape==(321,) and (self.std>0).all()
        s=z.f
        n,w=s.f.shape
        assert s.k==15 and s.c.shape==(15,n) and s.winner.shape==(15,n) and z.surface.shape==(n,15)
        self.arr=(s.row,s.edges,s.f,s.sums,s.winner,s.c,z.p.buf,z.surface,s.offset,s.quality,s.mass,s.background)
        ptr=[]
        for a,dtype in zip(self.arr,('u4','u4','f4','f4','u2','u1',None,'u1','i4','f8','f8','f8')):
            if dtype is None:
                assert isinstance(a,bytes)
                ptr.append(ct.cast(ct.c_char_p(a),P).value)
            else:
                assert a.flags.c_contiguous and a.dtype==np.dtype(dtype),(a.dtype,dtype)
                ptr.append(a.ctypes.data)
        assert s.sums.shape==(len(s.mass),w) and len(s.mass)==len(s.quality) and len(s.offset)==15
        self.data=Data(n,w,*ptr,s.variance,self.model.ctypes.data)
        self.ptr=ct.byref(self.data)
        # A tight capacity upper bound using set bits per row and local degree.
        self.limit=sum(int(np.max(np.unpackbits(b,axis=1).sum(1)))for _,b,_ in s.views)
    def inputs(self,seeds,norm=True):
        s=self.z.f;m=len(seeds)
        nb=[]
        for x in seeds:
            if x>=len(s.f):raise IndexError(x)
            ids=s.edges[s.row[x]:s.row[x+1]]>>12
            nb.append(s.f[ids]@s.f[x])
        sim=nb[0]if m==1 else np.concatenate(nb)
        cap=max(m*self.limit+(m+len(sim))*15,1)
        X=np.empty((cap,16),'f4')
        idx=np.empty((3,cap),'u4')
        g,k,col=idx
        n=self.lib.collect8(self.ptr,m,seeds.ctypes.data,sim.ctypes.data,cap,X.ctypes.data,
                          g.ctypes.data,k.ctypes.data,col.ctypes.data,int(norm))
        if n<0:raise RuntimeError(f'selector capacity or data failure {n}')
        return X[:n],g[:n],k[:n],col[:n]
    def fast(self,seeds):
        x,g,k,col=self.inputs(seeds)
        pred=np.maximum(x@self.w+self.b,0)@self.out+self.bias
        prob=1./(1.+np.exp(-pred.astype('f8').clip(-60,60)))
        y=np.empty((len(seeds),15),'u4');a=np.empty_like(y,'f4')
        self.lib.rank8(self.ptr,len(seeds),seeds.ctypes.data,len(x),g.ctypes.data,k.ctypes.data,
                       col.ctypes.data,prob.ctypes.data,y.ctypes.data,a.ctypes.data)
        return y,a
    def __call__(self,seeds):
        if len(seeds)>128:
            chunks=[self(a)for a in np.array_split(seeds,(len(seeds)+127)//128)]
            return tuple(np.concatenate(x)for x in zip(*chunks))
        if not len(seeds):return np.empty((0,15),'u4'),np.empty((0,15),'f4')
        raw=np.maximum(0,np.asarray(seeds))
        if raw.ndim!=1 or raw.dtype.kind not in 'iu' or raw.max()>=self.z.n:raise ValueError('invalid seeds')
        # Stale binding to a replaced feature bank must never be reused.
        if self.fallback or self.arr[2] is not self.z.f.f or self.arr[3] is not self.z.f.sums:
            self.retries+=1
            return super().__call__(raw)
        ids=np.ascontiguousarray(raw,'u4')
        try:result=self.fast(ids)
        except RuntimeError:
            self.retries+=1
            return super().__call__(raw)
        if self.verified:
            ref=super().__call__(raw)
            if not all(np.array_equal(a,b) for a,b in zip(ref,result)):
                self.fallback=True;self.retries+=1
                return ref
        return result

class Anchor(Selector):
    """accelerate anchor8.Anchor while preserving the exact NumPy posterior."""
    def __init__(self,z,dest,standard=False,verify=False):
        import anchor8
        super().__init__(z,dest,verify)
        self.standard=standard
        self.slow=anchor8.Anchor(z,dest,standard)
    def fast(self,seeds):
        s=self.z.f
        x,g,labels,col=self.inputs(seeds,False)
        i,v=np.divmod(g,15)
        valid=(x[:,14]>0)&(s.mass[col]>x[:,0]*(s.c[:,seeds].T[i,v]/255.))
        x,i,v,labels,col=[h[valid]for h in (x,i,v,labels,col)]
        pred=np.maximum(((x-self.m)/self.std)@self.w+self.b,0)@self.out+self.bias
        logp=-np.logaddexp(0.,-pred.astype('f8'))
        k=np.sqrt(2.*s.rank)if self.standard else s.rank
        var=x[:,12].astype('f8')
        score=-.5*k*(var+x[:,11]*np.exp(-var))+logp
        joint=score+np.log(s.quality[col]*np.expm1(x[:,14].astype('f8')))
        g=i*15+v;unique=np.full(len(seeds)*15,-np.inf)
        np.maximum.at(unique,g,joint)
        ix=np.flatnonzero(joint==unique[g])
        keep=ix[np.r_[True,np.diff(g[ix])!=0]]if len(ix)else ix
        winner=np.ascontiguousarray(s.winner[:,seeds].T,'u4')
        r=(i[keep],v[keep]);winner[r]=labels[keep]
        ll=np.full(winner.shape,-np.inf);ll[r]=score[keep]
        null=-.5*k*(np.log(s.variance)+np.square(s.f[seeds]-s.background).sum(1)/s.variance)+np.log(.5)
        alpha=np.exp(ll-np.logaddexp(ll.max(1),null)[:,None])
        alpha*=(s.c[:,seeds].T/255.)*s.quality[s.offset[None,:]+winner]
        return winner,np.ascontiguousarray(alpha,'f4')
    def __call__(self,seeds):
        if len(seeds)>64:
            chunks=[self(a)for a in np.array_split(seeds,(len(seeds)+63)//64)]
            return tuple(np.concatenate(x)for x in zip(*chunks))
        if not len(seeds):return np.empty((0,15),'u4'),np.empty((0,15),'f4')
        raw=np.maximum(0,np.asarray(seeds))
        if raw.ndim!=1 or raw.dtype.kind not in 'iu' or raw.max()>=self.z.n:raise ValueError('invalid seeds')
        if self.fallback or self.arr[2] is not self.z.f.f or self.arr[3] is not self.z.f.sums:
            self.retries+=1;return self.slow(raw)
        try:result=self.fast(np.ascontiguousarray(raw,'u4'))
        except RuntimeError:
            self.retries+=1;return self.slow(raw)
        if self.verified:
            ref=self.slow(raw)
            if any(not np.array_equal(a,b)for a,b in zip(ref,result)):
                self.fallback=True;self.retries+=1;return ref
        return result

# Read-only paired benchmark. Do not use predictions as a response cache.
def tick(call):
    wc=time.perf_counter_ns();cpu=time.thread_time_ns()
    x=call()
    return x,(time.perf_counter_ns()-wc)/1.e6,(time.thread_time_ns()-cpu)/1.e6

def paired(z,dest,key,stop,setup,compile_ms):
    native=key.endswith(('_native','_prompt'))
    old=z.params.get('joint',np.zeros_like(stop))
    raw=slow.data.eval6.tasks(z.sc)
    seeds=np.array([r['seed']for r in raw],dtype='i4')
    positive=seeds.clip(0)
    prior=dest
    if key.endswith('_cascade'):
        import anchor8
        name=key[:-8]
        prior=slow.MODELS/name
        if name!='live':old=np.fromfile(slow.data.ROOT/f'models/{name}_full_fit/joint.bin','<f4')
        ref,ref_open,_=tick(lambda:anchor8.Anchor(z,prior,True))
        fast,fast_open,_=tick(lambda:Anchor(z,prior,True))
    else:
        ref,ref_open,_=tick(lambda:slow.Selector(z,dest))
        fast,fast_open,_=tick(lambda:Selector(z,dest))
    selectorhash=json.loads((prior/'selector.json').read_text())['sha256']
    assert slow.j.digest(fast.model)==selectorhash and slow.j.digest(stop)==json.loads((dest/'stop.json').read_text())['sha256']
    ref0,cold_ref,_=tick(lambda:ref(seeds[:1]))
    fast0,cold_fast,_=tick(lambda:fast(seeds[:1]))
    row=dict(key=key,scene=z.sc,n=len(seeds),width=z.f.f.shape[1],selector=selectorhash,gate=slow.j.digest(stop),
          scene_setup_ms=setup,cpp_compile_ms=compile_ms,py_load_ms=ref_open,cpp_load_ms=fast_open,
          py_first_head_ms=cold_ref,cpp_first_head_ms=cold_fast)
    def verify_candidates():
        x,i,v,label,col=slow.candidate(z,positive)
        X,g,k,cc=fast.inputs(positive.astype('u4'),False)
        stdX=fast.inputs(positive.astype('u4'),True)[0]
        assert len(x)==len(X)
        row['candidate_rows']=len(X)
        row['candidate_ids_diff']=int((g!=15*i+v).sum()+(k!=label).sum()+(cc!=col).sum())
        row['input_diff']=int(np.count_nonzero(x!=X))
        row['standardized_diff']=int(np.count_nonzero((x-fast.m)/fast.std!=stdX))
        y,a=ref(seeds);u,b=fast(seeds)
        row['batch_labels_diff']=int(np.count_nonzero(y!=u))
        row['batch_weight_diff']=int(np.count_nonzero(a!=b))
        return all(row[k]==0 for k in row if k.endswith('_diff'))
    fast.fallback=not verify_candidates()
    print('checked',key,z.sc,[(k,x)for k,x in row.items() if k.endswith('_diff')and x],flush=True)
    times={k:[]for stage in ('head','sel','split')for tag in ('py','cpp')for k in (tag+'_'+stage,tag+'_'+stage+'_cpu')}
    checks={k:hashlib.sha256()for k in ('head','sel','split')}
    row.update(label_diff=0,weight_diff=0,id_sel_diff=0,id_split_diff=0,trace_diff=0)
    for j,q in enumerate(seeds):
        order=(('py',ref),('cpp',fast)) if j%2==0 else (('cpp',fast),('py',ref))
        pair=seeds[j:j+1]
        vals={}
        for tag,head in order:
            vals[tag],t,u=tick(lambda:head(pair))
            times[tag+'_head'].append(t);times[tag+'_head_cpu'].append(u)
        lab,w=vals['py'];lab2,w2=vals['cpp']
        row['label_diff']+=int((lab!=lab2).sum())
        row['weight_diff']+=int((w!=w2).sum())
        checks['head'].update(lab);checks['head'].update(w)
        if not (np.array_equal(lab,lab2)and np.array_equal(w,w2)):fast.fallback=True
        for stage in ('sel','split'):
            z.params['joint']=stop if stage=='split'else old
            mode=6 if native and stage=='sel'else 1
            traces={}
            for tag,head in (order if stage=='split'else order[::-1]):
                z.prompts=head
                out,t,u=tick(lambda:z.clicks([int(q)],'joint',threads=1,mode=mode))
                vals[tag]=out[0]
                traces[tag]=z.trace[0]
                times[tag+'_'+stage].append(t);times[tag+'_'+stage+'_cpu'].append(u)
            checks[stage].update(np.array([len(vals['py'])],'<u4'));checks[stage].update(vals['py'])
            row['id_'+stage+'_diff']+=int(not np.array_equal(vals['py'],vals['cpp']))
            row['trace_diff']+=int(not np.array_equal(traces['py'],traces['cpp']))
    row['fallback']=fast.retries
    for name,h in checks.items():row[name+'_sha256']=h.hexdigest()
    for key,arr in times.items():
        row[key+'_sum_ms']=float(np.sum(arr))
        row[key+'_median_ms']=float(np.median(arr))
        row[key+'_p95_ms']=float(np.percentile(arr,95))
    del z.prompts
    assert z.frozen_sha==slow.j.digest(z.f.f)
    return row

def benchmark(key):
    import gc
    dest=slow.MODELS/key
    native=key.endswith('_native');name=key[:-7] if native else key
    if key.endswith('_cascade'):name=key[:-8]
    prior=slow.MODELS/name if key.endswith('_cascade')else dest
    for _ in range(1200):
        if all((base/(s+ext)).is_file()for s,base in [('stop',dest),('selector',prior)]for ext in ('.json','.bin')):break
        time.sleep(1)
    else:raise TimeoutError(key)
    # Keep the replay benchmark from starving ongoing training. A slot
    # limits concurrent whole-scene copies. No model or prediction locks.
    import fcntl
    slot=None
    for _ in range(2400):
        for i in range(2):
            handle=(slow.TMP/f'fast8.{i}.lock').open('a')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:handle.close();continue
            slot=handle;break
        if slot:break
        time.sleep(1)
    if not slot:raise TimeoutError('benchmark slot')
    stop=np.fromfile(dest/'stop.bin','<f4')
    assert len(stop)==417
    first=not library.cache_info().currsize
    _,compile_ms,_=tick(library)
    rows=[]
    for sc in slow.plan:
        need=6 if name=='radio' else 4
        for _ in range(1200):
            avail=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
            if avail>need*1024**2:break
            time.sleep(1)
        else:raise MemoryError('replay budget')
        z,setup,_=tick(lambda:slow.open_scene(sc,name,native,threads=1))
        row=paired(z,dest,key,stop,setup,compile_ms if first and not rows else 0.)
        rows.append(row)
        print(key,sc,len(rows),row['fallback'],row['py_split_sum_ms'],row['cpp_split_sum_ms'],flush=True)
        f=slow.ROOT/f'logs/fast8_{key}.csv'
        slow.write(f,rows)
        del z;gc.collect()
    slot.close()
    assert len(rows)==8 and sum(r['n']for r in rows)==402
    assert not any(r[k]for r in rows for k in r if k.endswith('_diff')or k=='fallback')

def stored_hash(key,sc,stage):
    method=key if key.endswith(('_native','_refine','_prompt')) and stage=='split' else key+'_'+stage
    if key.endswith('_cascade'):method=key if stage=='split' else key[:-8]+'_balanced'
    f=slow.TMP/f'pred/{method}/{sc}.npz'
    if not f.is_file():return ''
    h=hashlib.sha256()
    with np.load(f)as z:
        offsets=z[method+'__offsets'];ids=z[method+'__ids']
        for a,b in zip(offsets,offsets[1:]):
            h.update(np.array([b-a],'<u4'));h.update(ids[a:b])
    return h.hexdigest()

def combine(keys):
    rows=[]
    for key in keys:
        block=slow.read(slow.ROOT/f'logs/fast8_{key}.csv')
        assert len(block)==8 and sum(int(r['n'])for r in block)==402
        assert not any(int(r[k])for r in block for k in r if k.endswith('_diff')or k=='fallback')
        for item in block:
            for stage in ('sel','split'):
                digest=stored_hash(key,item['scene'],stage)
                assert not digest or digest==item[stage+'_sha256'],(key,item['scene'],stage)
                item[stage+'_stored_sha256']=digest
        rows+=block
        print(key,*[round(sum(float(r[k+'_sum_ms'])for r in block)/402,4) for k in ('py_head','cpp_head','py_split','cpp_split')])
    out=slow.ROOT/'metrics/fast8.csv'
    slow.write(out.with_suffix('.tmp'),rows)
    out.with_suffix('.tmp').replace(out)

if __name__=='__main__':
    import sys
    args=sys.argv[1:]
    if args and args[0]=='combine':combine(args[1:])
    else:
        for key in args:benchmark(key)
