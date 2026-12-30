"""Finite-pulse diagnosis on frozen IDs. A posteriori prefix maxima never re-enter prediction."""
from data15 import *
import ctypes as c,subprocess,gzip,io,time,tempfile,gc
sys.path.insert(0,str(Z/'history'))
import common15 as h,repick15 as pick
# Use the native per-Gaussian ordering before the optional final pixel sort.
import inspect
orig=inspect.getsource(pick.dtu_scene.render)
sort='hits[np.argsort(hits["pix"], kind="stable")]'
assert orig.count(sort)==1
env=dict(vars(pick.dtu_scene))
exec(orig.replace(sort,'hits'),env)
render_by_id=env['render']
from collections import defaultdict
D=Z/'frontier';D.mkdir(exist_ok=True)
names='low_alpha unreachable either veto_only wait_only joint_only stop_more_tp stop_more_fp wait_more_tp wait_more_fp all_more_tp all_more_fp'.split()
def lib():
    path=R/'frontier.so'
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I',str(OUT/'gsn-interactive/code/frozen'),Z/'code/frontier15.cpp','-o',path],check=True)
    f=c.CDLL(str(path));p=c.c_void_p;i=c.c_int
    f.index_hits.argtypes=[i,i,c.c_longlong,p,p,p,p]
    f.census.argtypes=[i,i,p,p,p,p,p,p,p,i,p,i,p,i,p,p]
    return f
def addr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data
def slices(d,q,key):
    k='offsets'if key=='ids'else key+'_off';a,b=d[k][q:q+2]
    return d[key][a:b]
def stat(sc,t,v,fun,op):
    tag=f'{sc}_{t}_{v}';tick=time.monotonic()
    z,b=h.load_field(sc,t,v);n=z['n'];geo=pick.field(b)
    with np.load(R/'trace'/f'{tag}.npz')as a:data={k:a[k]for k in a.files}
    proof=json.loads((Z/f'pulse/checks/{tag}.json').read_text())['variants']['']
    assert sha(data['ids'])==proof['ids']
    Q=h.queries(sc)
    assert len(Q)==len(data['seeds'])
    views=defaultdict(list)
    for item in h.expand(Q):views[item['view']].append(item)
    report=[];curves=[]
    for view,queries in views.items():
        camera=pick.cam(sc,view)
        a,_,hits=render_by_id(op,geo,camera,1,True)
        assert hits.dtype.itemsize==16 and len(hits)<2**31
        start,end=np.zeros((2,n),'<i4');alpha=np.zeros(a.shape,'<f8')
        assert fun.index_hits(n,a.size,len(hits),*map(addr,(hits,start,end,alpha)))==0
        truth={}
        for item in queries:
            q=item['q'];seed=int(data['seeds'][q])
            if item['source']:assert a[item['y'],item['x']]==seed
            if item['idx']not in truth:
                gt=h.truth(sc,item['idx'],view).astype('u1',order='C')
                assert gt.shape==a.shape
                truth[item['idx']]=gt,int(gt.sum())
            gt,area=truth[item['idx']]
            ids,ends,stop,wait=[slices(data,q,k)for k in ('ids','ends','stop','wait')]
            assert np.unique(np.r_[ids,stop,wait]).size==len(ids)+len(stop)+len(wait)
            if not len(ends):ends=np.array([0],'<i4')
            assert ends[-1]==len(ids) and all(np.diff(ends)>0)
            track=np.zeros((len(ends),2),'<i4');counts=np.zeros(len(names),'<i4')
            assert fun.census(n,a.size,*map(addr,(hits,start,end,alpha,gt,ids,ends)),len(ends),addr(stop),len(stop),addr(wait),len(wait),addr(track),addr(counts))==0
            tp,fp=map(int,track[-1])
            assert tp+sum(counts[:6])==area and sum(counts[2:6])==counts[10]
            iou=track[:,0]/(area+track[:,1]);best=int(np.argmax(iou))
            report.append(dict(**item,teacher=t,method=v,seed=seed,area=area,selected=len(ids),veto=len(stop),waiting=len(wait),
              terminal=int(data['terminal'][q]),layers=len(ends)-1,tp=tp,fp=fp,fn=area-tp,**dict(zip(names,counts)),
              iou=iou[-1],best_iou=iou[best],peak_step=best,peak_fp=track[best,1],peak_tp=track[best,0],
              all_iou=(tp+counts[10])/(area+fp+counts[11]),stop_iou=(tp+counts[6])/(area+fp+counts[7]),wait_iou=(tp+counts[8])/(area+fp+counts[9])))
            curves.append(dict(q=q,view=view,area=area,selected=ends.tolist(),tp=track[:,0].tolist(),fp=track[:,1].tolist()))
        del hits
    h.save(D/(tag+'_trace.json.gz'),gzip.compress(json.dumps(curves,separators=(',',':')).encode(),compresslevel=4,mtime=0))
    h.save(D/(tag+'.csv.gz'),gzip.compress(h.table(report),compresslevel=4,mtime=0))
    print('DONE',tag,len(report),round(time.monotonic()-tick,2))
if __name__=='__main__':
    f=lib()
    (R/'engine').mkdir(exist_ok=True)
    op=pick.dtu_scene.build(R/'engine')
    jobs=[(sc,t,v)for sc in SCENES for t in FIELDS for v in ['U15','U14'] if not (D/f'{sc}_{t}_{v}.csv.gz').exists()]
    while jobs:
        for sc,t,v in jobs.copy():
            if not(R/'trace'/f'{sc}_{t}_{v}.npz').is_file():continue
            stat(sc,t,v,f,op);jobs.remove((sc,t,v));gc.collect()
        if jobs:time.sleep(4)
