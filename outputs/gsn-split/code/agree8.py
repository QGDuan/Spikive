"""Single bounded bilateral surface agreement control. No fitting or threshold selection.

source code/env8.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -uB code/agree8.py
python3 -B code/agree8.py --summary

The original V6 core is read as text and compiled into a temporary shared library.
During inference, only the post-MLP multiplier in the new mode is different.
The two surface ratios can be supported by different cameras. Their product
is the requested aggregate agreement, not a same-camera intersection.

For the shipped Anchor, exp(ll - logaddexp(max(ll), null)) and the candidate
quality are in [0,1]. Thus a <= conf, and for each receiver c in [0,1],
1 - a*c >= 1 - conf*c. Multiplication of the nonnegative factors preserves
the ordering, giving q_a <= q_vis. The kernel also checks the numerics at
every receiver it visits. Local acceptance comparisons refer to that common
receiver event, not two independent end-to-end trajectories.

agree8.csv compares the released geometry/decoder, uncoupled mode 8 and
this mode 10 (columns ending in 0, 8, or no suffix). The aggregate file
averages four teachers and sums pixel counts. No method is chosen per scene.
"""
import ctypes as ct
import functools,gc,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import uncouple8 as U
from uncouple8 import (A,G,model,SCENES,TEACHERS,MET,eval6,require,stat8,sha,TMP)
MODE=10
AUDIT=('receivers','negative_gap','qa_outside','qv_outside','forward_outside','backward_outside',
       'q_outside','nonfinite','unsupported','partial','full','boosted','accepted0','accepted',
       'newly_accepted','newly_rejected','sum_qa','sum_qv','sum_q','sum_agreement',
       'min_gap','max_gap','min_q','max_q','max_excess')
HELPER=r"""
static thread_local double diag8[25];
extern "C" void read8(double* out){
 if(out)memcpy(out,diag8,sizeof(diag8));
 std::fill(diag8,diag8+25,0.);
 diag8[20]=diag8[22]=1.;
 diag8[21]=diag8[23]=-1.;
}
static inline float agree8(float p,float a0,float v0,float x20,float x21){
 const auto clip=[](float h){return std::clamp(h,0.f,1.f);};
 const float a=clip(a0),v=clip(v0),f=clip(x20),r=clip(x21);
 const float raw=a+std::max(0.f,v-a)*f*r;
 const float q=std::clamp(raw,a,std::max(a,v));
 double* s=diag8;
 ++s[0];s[1]+=v0<a0;s[2]+=a0!=a;s[3]+=v0!=v;s[4]+=x20!=f;s[5]+=x21!=r;
 s[6]+=q<a || q>std::max(a,v) || q<0.f || q>1.f;
 s[7]+=!(std::isfinite(p)&&std::isfinite(a0)&&std::isfinite(v0)&&
         std::isfinite(x20)&&std::isfinite(x21)&&std::isfinite(q));
 s[8]+=f*r==0;s[9]+=f*r>0&&f*r<1;s[10]+=f*r==1;s[11]+=q>a;
 bool base=p*a>=.5f,now=p*q>=.5f;
 s[12]+=base;s[13]+=now;s[14]+=now&&!base;s[15]+=base&&!now;
 s[16]+=a;s[17]+=v;s[18]+=q;s[19]+=f*r;
 s[20]=std::min(s[20],double(v0-a0));s[21]=std::max(s[21],double(v0-a0));
 s[22]=std::min(s[22],double(q));s[23]=std::max(s[23],double(q));
 s[24]=std::max(s[24],double(a0-v0));
 return p*q-.5f;
}
"""


@functools.lru_cache(None)
def kernel(width=32):
    import joint6 as j
    src=(j.HERE/'code/pulse6.cpp').read_text()
    for old,new in [
       ('struct Param{',HELPER+'\nstruct Param{'),
       ('float unobserved=1,unsup=1;', 'float hidden8=1.f,unobserved=1,unsup=1;'),
       ('unobserved*=1.f-z.a*c;', 'unobserved*=1.f-z.a*c; hidden8*=1.f-z.conf*c;'),
       ('evidence[0]=1-unobserved;', 'evidence[0]=1-unobserved;evidence[3]=1.f-hidden8;'),
       ('float x[D],info[3];','float x[D],info[4];'),
       ('if(mode==7)', 'if(mode==10)value=agree8(p,info[0],info[3],x[20],x[21]); if(mode==7)')]:
        require(src.count(old)==1,'unexpected kernel source: '+old)
        src=src.replace(old,new)
    with tempfile.TemporaryDirectory(dir=TMP)as td:
        cpp=Path(td)/'agree8.cpp';so=cpp.with_suffix('.so')
        cpp.write_text(src)
        subprocess.run(['g++',f'-DFEATURE_WIDTH={width}','-O3','-std=c++17','-march=native',
                        '-fno-strict-aliasing','-fopenmp','-fPIC','-shared',str(cpp),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
        for method in ('open6','infer6','close6'):
            new=getattr(lib,method);old=getattr(j.native(width=width),method)
            new.argtypes=old.argtypes;new.restype=old.restype
        lib.read8.argtypes=[ct.c_void_p];lib.read8.restype=None
        return lib


def change(z):
    require(z.f.f.shape[1]==32,'wrong feature width')
    z.lib.close6(z.ptr);z.ptr=None;z.lib=kernel()
    z.ptr=z.lib.open6(z.p.remote.ctypes.data,z.p.buf,z.p.model.ctypes.data,z.surface.ctypes.data,z.f.f.ctypes.data,z.threads)


def decode(sc,t,seeds,proof):
    import base8 as b
    from anchor8 import Anchor
    z=b.open_scene(sc,t+'_refine')
    prior,stop=model(t)
    z.prompts=Anchor(z,prior,True)
    z.params['joint']=np.fromfile(stop/'stop.bin','<f4')
    checksum=dict(teacher=t+'_refine',scene=sc,width=32,semantics=z.frozen_sha,graph=b.j.digest(z.p.remote),
                  tokens=b.j.digest(z.p.buf),surface=b.j.digest(z.surface),window=b.j.digest(z.p.model[0]),
                  selector=A.digest(prior/'selector.bin'),stop=sha(z.params['joint']))
    require(checksum==proof,f'changed model {t}/{sc}')
    old=[z.clicks([int(s)],'joint',1,mode=1)[0]for s in seeds]
    change(z)
    new=[];details=[]
    z.lib.read8(None)
    for i,s in enumerate(seeds):
        labels=[int(s)]
        ids=z.clicks(labels,'joint',1,mode=MODE)[0]
        totals=np.zeros(len(AUDIT),dtype='f8')
        z.lib.read8(totals.ctypes.data)
        a=dict(zip(AUDIT,totals))
        require(not a['nonfinite'] and not a['q_outside'] and not a['newly_rejected'],'unsafe gate')
        require(a['unsupported']+a['partial']+a['full']==a['receivers'],'bad receiver totals')
        require(a['accepted']==max(0,len(ids)-1),'activation audit mismatch')
        require(a['accepted']+int(z.trace[0][:,1].sum())==a['receivers'],'stop audit mismatch')
        require((s<0 and not len(ids))or (len(ids) and ids[0]==s),'seed mismatch')
        new.append(ids)
        details.append(dict(method=t,scene=sc,index=i,seed=int(s),**a))
    require(sha(z.f.f)==z.frozen_sha and not z.f.f.flags.writeable,'mutated feature')
    z.prompts=None
    return old,new,details


def run():
    import torch
    import observations as ob
    S=eval6._runtime()
    torch.cuda.set_per_process_memory_fraction(1500*2**20/torch.cuda.get_device_properties(0).total_memory)
    TMP.mkdir(exist_ok=True,parents=True)
    kernel()
    rows=[];audit=[];checks={}
    # Delegate the frozen V8 re-pick, projection and exact baseline checks to
    # the existing runner. No other module or on-disk code is edited.
    def adapter(sc,t,seeds,proof):
        old,new,details=decode(sc,t,seeds,proof)
        checks[sc,t]=details
        return old,new
    previous=U.decode
    try:
        U.decode=adapter
        with tempfile.TemporaryDirectory(dir=TMP)as d,torch.no_grad():
            ray=ob.build(Path(d))
            for sc in SCENES:
                with tempfile.TemporaryDirectory(dir=d)as sub:r,a=U.one(sc,S,Path(sub),ray)
                rows.extend(r);audit.extend(a)
                gc.collect();torch.cuda.empty_cache()
    finally:U.decode=previous
    require(len(rows)==3044 and sum(r['queries']for r in audit)==1608,'incomplete experiment')
    A.save_csv(MET/'agree8_views.csv',rows)
    A.save_csv(MET/'agree8_audit.csv',audit)
    A.save_csv(MET/'agree8_gates.csv',[r for k in sorted(checks)for r in checks[k]])
    print('peak reserved MiB',round(torch.cuda.max_memory_reserved()/2**20,1),flush=True)


def report():
    ref={}
    for sc in SCENES:ref.update(A.reference(sc))
    groups=stat8.indexed(ref)
    baseline={(r['method'],r['group']):r for r in eval6.read_csv(MET/'delivery8_summary.csv')
              if r['mode']=='repick'and r['geometry']=='teacher'}
    raw=eval6.read_csv(MET/'agree8_views.csv')
    previous=eval6.read_csv(MET/'uncouple8_views.csv')
    gates=eval6.read_csv(MET/'agree8_gates.csv')
    require(len(gates)==1608 and len(previous)==len(raw)==3044,'missing rows')
    table=[];bound=[];stats=[]
    for t in TEACHERS:
        rows={A.key(r):r for r in raw if r['method']==t}
        mode8={A.key(r):r for r in previous if r['method']==t}
        q={}
        for sc in SCENES:
            q.update({(sc,o['direction'],o['idx'],o['click'],o['src']):i for i,o in enumerate(eval6.tasks(sc))})
        by_pick={(r['scene'],int(r['index'])):r for r in gates if r['method']==t}
        require(len(q)==len(by_pick)==402 and rows.keys()==ref.keys()==mode8.keys(),'incomplete comparisons')
        require(all(all(rows[k][f]==mode8[k][f]for f in ['picked','x','y','n0','iou0','precision0','recall0','fp0','fn0'])
                    and rows[k]['picked']==by_pick[k[0],q[k[:-1]]]['seed'] for k in ref),'unpaired experiment')
        x={f:np.array([float(rows[k][f]or 0)for k in ref])for f in
           ('iou','iou0','precision','precision0','recall','recall0','fp','fn','bleed','fp0','fn0','bleed0','n0','n1')}
        y={f:np.array([float(mode8[k][f]or 0)for k in ref])for f in
           ('iou','precision','recall','fp','fn','bleed','n1')}
        keys=list(ref)
        for group,ix in groups.items():
            base=baseline[t,group]
            delta=x['iou'][ix]-x['iou0'][ix]
            d=dict(method=t,group=group,n=len(ix),iou0=x['iou0'][ix].mean(),iou8=y['iou'][ix].mean(),iou=x['iou'][ix].mean(),
                   delta=delta.mean(),delta_vs8=(x['iou'][ix]-y['iou'][ix]).mean(),**stat8.paired_directions(delta),
                   drop10=int((delta<=-.1+1e-12).sum()),gain10=int((delta>=.1-1e-12).sum()))
            for f in ('precision','recall','fp','fn','bleed','points'):
                integer=f in ('fp','fn','bleed')
                for col,arr,key in [(f+'0',x,'n0'if f=='points'else f+'0'),
                                    (f+'8',y,'n1'if f=='points'else f),(f,x,'n1'if f=='points'else f)]:
                    d[col]='' if f=='bleed'and not group.startswith('scan')else (
                           int(arr[key][ix].sum())if integer else arr[key][ix].mean())
            require(int(base['n'])==len(ix)and all(abs(float(base[f])-d[f+'0'])<1e-10
                    for f in ('iou','precision','recall','fp','fn','points'))and str(d['bleed0'])==base['bleed'],
                    f'delivery8 summary drift {t}/{group}')
            table.append(d)
            if group in stat8.PROBES:
                _,result=stat8.clustered(delta,ix,keys,dict(method=t,group=group))
                if result:stats.append(result)
            picks=sorted({(keys[i][0],q[keys[i][:-1]])for i in ix})
            totals=np.array([[float(by_pick[pick][f])for f in AUDIT]for pick in picks])
            a=dict(zip(AUDIT,totals.sum(0)))
            for j,k in enumerate(AUDIT):
                if k.startswith('min_'):a[k]=totals[:,j].min()
                if k.startswith('max_'):a[k]=totals[:,j].max()
                if k.startswith('sum_'):a[k.replace('sum_','mean_')]=a[k]/max(1,a['receivers'])
            ii=np.array(list({keys[j][:-1]:j for j in ix}.values()))
            bound.append(dict(method=t,group=group,queries=len(picks),
                         fewer_points_than_original=int((x['n1'][ii]<x['n0'][ii]).sum()),
                         more_points_than_mode8=int((x['n1'][ii]>y['n1'][ii]).sum()),**a))
    # Each method uses the same prompts. Equal weighting across teachers is
    # descriptive and does not multiply the number of independent scenes.
    means=[]
    for g in groups:
        block=[r for r in table if r['group']==g]
        require(len(block)==len(TEACHERS),'unpaired teacher panel')
        combined=dict(group=g,teachers=len(block),n_per_teacher=block[0]['n'])
        for field in ('iou','precision','recall','points','fp','fn','bleed'):
            for suffix in ('0','8',''):
                col=field+suffix
                values=[r[col]for r in block]
                combined[col]=''if values[0]==''else (sum(values)if field in ('fp','fn','bleed')else np.mean(values))
        combined['delta']=combined['iou']-combined['iou0']
        combined['delta_vs8']=combined['iou']-combined['iou8']
        means.append(combined)
    for title,values in [('',table),('_bounds',bound),('_inference',stats),('_aggregate',means)]:
        A.save_csv(MET/f'agree8{title}.csv',values)
    for group in ('all','small','large','horse','garden','horse_large','garden_large','five','B','reverse','plate','handle','scan24','scan97'):
        print(group,*[f"{100*r['iou0']:.2f}/{100*r['iou8']:.2f}/{100*r['iou']:.2f}"for r in table if r['group']==group])
    print('bounds', {f:sum(int(float(r[f]))for r in gates)for f in AUDIT[:16]})
    print('qv−qa min/max',min(float(r['min_gap'])for r in gates),max(float(r['max_gap'])for r in gates))


if __name__=='__main__':
    if '--summary'not in sys.argv:run()
    report()
