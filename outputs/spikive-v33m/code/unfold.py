"""Forward equivalence diagnostic independent of training. Constants are the frozen prompt currents."""
from infer import *
import csv
lib=ct.CDLL(str(M/'code/gates.so')).ff
lib.restype=ct.c_int
lib.argtypes=2*[ct.c_int]+4*[ct.c_void_p]+3*[ct.c_float]+[ct.c_void_p,ct.c_float]+3*[ct.c_void_p]
@t.inference_mode()
def run(s):
 dest=M/f'unfold/{s}.csv';dest.parent.mkdir(exist_ok=True)
 if dest.is_file():return
 tic=now();f=Model(s);c=f.ctx;rows=[]
 for panel,where in panels.items():
    seeds=verify(SRC/where/'new-seeds.json',read(M/'lock.json')['panels'][panel])[s]
    for q,i in enumerate(seeds):
        d=f.ctx.query(i)
        cost=cpu(d['debt'])
        assert cost.min()>=0 and cost.max()<=1
        for code in ('V33','V33M','V33Top','V33D'):
            m=f.models[code];w=f.prepare(code)
            h,_=f.branches(i,code,d)
            B=current(d['x'],d['c'],d['z'],m)+m['crossB']*d['cross']+m['span']*d['span']+m['surface']*c.surface.clamp_max(0.)+m['neighbors']*d['near']
            B[~c.visible]=-1000.
            if not bool(c.visible[i]):B.fill_(-1000.)
            B=cpu(B);amp=cpu(t.sigmoid(m['emit']*d['x']))
            parent=None
            for k,local,adapt in [(2,0.,0.),(1,m['inhibit'],m['adapt']),(0,m['inhibit']+m['fine_local'],m['adapt']+m['fine_adapt'])]:
                b=B-np.float32(local)*cost
                high=np.iinfo('i4').max
                layer=np.full(f.n,high,'i4');diag=np.zeros(4,'f8')
                ref=layer.copy();ref[h[k]['ids']]=h[k]['ticks']
                count=lib(f.n,i,*map(ptr,(f.dst,w,b,amp)),m['G'],m['rho'],m['launch'],ptr(cost),adapt,None if parent is None else ptr(parent),ptr(layer),ptr(diag))
                assert count>0 and (layer<high).sum()==count,(s,panel,i,k,code,count)
                parent=layer
                xor=int(np.sum((layer==high)!=(ref==high)))
                rows.append(dict(scene=s,batch=panel,i=q,seed=i,arm=code,level=names[k],fired=len(h[k]['ids']),relu=count,decisions=int(diag[1]),min_margin=diag[0],relu_rational_disagreement=int(diag[2]),terms=int(diag[3]),xor=xor,timing=int((layer!=ref).sum()),agreement=1.-2.*xor/(count+len(h[k]['ids'])+xor)))
 with dest.with_suffix('.tmp').open('w') as g:
    csvout=csv.DictWriter(g,fieldnames=rows[0]);csvout.writeheader();csvout.writerows(rows)
 dest.with_suffix('.tmp').replace(dest)
 print(s,len(rows),sum(r['xor']for r in rows),sum(r['timing']for r in rows),round(now()-tic),flush=True)
if __name__=='__main__':
 setup()
 for s in SC[int(sys.argv[1])::int(sys.argv[2])]:run(s);gc.collect();t.cuda.empty_cache()
