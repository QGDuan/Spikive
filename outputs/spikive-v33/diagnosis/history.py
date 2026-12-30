"""Historical source row audit. No labels, image, downstream output or test data."""
from pathlib import Path
import os,sys
T=Path(__file__).resolve().parent
base=T.parents[1]/'spikive-v32'
sys.path.insert(0,str(base/'code'))
def guard(event,args):
    if event!='open'or not isinstance(args[0],str):return
    f=Path(args[0]).absolute()
    if args[2]&(os.O_WRONLY|os.O_RDWR):
        if '/outputs/'in str(f)and not f.is_relative_to(T):raise PermissionError(f)
    elif ('/outputs/'in str(f)or'/Spikive/'in str(f))and any(z in str(f)for z in ('/judge/','/metrics/extra-tests/','/references/','/predictions/','/masked/','/features32/','/release/','/studio/','/diagnosisC/','/runtimeC/')):raise PermissionError(f)
sys.addaudithook(guard)
import numpy as np,pandas as pd
from compass import scene,apertures,ALL,A,H,t,cpu,gpu,sha,read,unit,Angular,all_scenes
from io30 import rawmatch
def setup():
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(3600*2**20/t.cuda.get_device_properties(0).total_memory)
    t.backends.cuda.matmul.allow_tf32=False
def corr(x,y):
    return float(np.corrcoef(x,y)[0,1])if len(x)>1 else np.nan
@t.no_grad()
def run():
    e=scene('d_kitchen');r=apertures(e)
    ids=[39630,174137,214428];i=gpu(ids)
    print('source angles',cpu(e.obs[i]%4096),cpu(e.obs[i]>=0),flush=True)
    rec=[]
    for j,k in [(0,1),(0,2),(1,2)]:
        x,y=ids[j],ids[k]
        dist=float((e.x[x]-e.x[y]).norm())
        print('pair',x,y,'distance',dist,'local spacing',float((e.x[x]-e.x[e.g[x]]).norm(dim=1).median()),flush=True)
        for v in range(15):
            u,w=map(int,cpu(e.obs[[x,y],v]))
            if min(u,w)<0:continue
            cell,peer=u%4096,w%4096
            X=e.token[4096*v:4096*(v+1)]
            a=X[cell];b=X[peer];mu=X.mean(0)
            p=unit(a-mu);q=unit(b-mu)
            direct=unit(X-mu)
            aa=direct@p;bb=direct@q
            AB=e.tab[v,cell];BA=e.tab[v,peer]
            overlap=float((t.minimum(aa.relu().square(),bb.relu().square()).sum()/t.maximum(aa.relu().square(),bb.relu().square()).sum()))
            sep=float(np.hypot(cell%64-peer%64,cell//64-peer//64))
            d=dict(x=x,y=y,v=v,u=cell%64,v0=cell//64,x2=peer%64,y2=peer//64,grid_sep=sep,same=int(u==w),
                orig_cos=float(unit(a)@unit(b)),raw_response=float(p@q),prior=float(AB[peer]),soft_overlap=overlap,
                rank=float((AB<AB[peer]).float().mean()),direct_rank=float((aa<(p@q)).float().mean()),
                rms_x=float(r[u,1]),rms_y=float(r[w,1]),near_x=float(r[u,3]),near_y=float(r[w,3]))
            for label,row,seed,alt,na,nb in [('x',x,AB,BA,aa,bb),('y',y,BA,AB,bb,aa)]:
                others=e.obs[e.g[row],v];members=others[others>=0]%4096
                d[label+'_nbr']=len(members)
                for key,var in [('self',seed),('peer',alt),('raw_self',na),('raw_peer',nb)]:
                    d[label+'_'+key]=float(var[members].mean()) if len(members)else np.nan
            rec.append(d)
    f=pd.DataFrame(rec);f.to_csv(T/'historical-pairs.csv',index=False)
    cols=['grid_sep','same','orig_cos','raw_response','prior','rank','direct_rank','rms_x','rms_y','near_x','near_y','soft_overlap']
    print(f.groupby(['x','y'])[cols].mean().round(3).to_string())
    print(f[(f.x==39630)&(f.y==174137)][['v','u','v0','x2','y2',*cols]].round(3).to_string(index=False))
    assert e.lock['token']==sha(cpu(e.token))
if __name__=='__main__':setup();run()
