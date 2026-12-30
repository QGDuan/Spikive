from compass import *
import pandas as pd
U=T.parent/'spikive-v32'
@t.inference_mode()
def inspect(s,ids):
 cfg=read(U/f'runtimeC/{s}.json');cfg['models']['V32']=cfg['models']['V32C']
 f=ModelC(s,cfg);c=f.ctx
 rows=[]
 for j,q in enumerate(ids):
    out,d=c.respond(q,cfg['models']['V32'],f.prepare('V32'),f.dst)
    r=out['ids'];ticks=out['ticks'];x=cpu(d['x']);cross=cpu(d['cross']);k=f.dst[r]
    a=cpu(c.link[gpu(r)]);local=a.mean(1)
    g=x[k]
    aff=g.mean(1)
    vec=f.x[r]-f.x[q];dist=np.linalg.norm(vec,axis=1)
    print(s,j,q,len(r),'tick',ticks[-1], 'sd,threshold,D,Z,surf,ang',np.round([float(c.sd),float(d['c']),float(c.wide[q]),float(d['z']),float(c.surface[q]),*cpu(d['angles'])],3))
    for l in np.unique(ticks):
        sel=ticks==l;rr=r[sel]
        z=dict(q=q,t=l,n=len(rr),mean=np.mean(x[rr]),med=np.median(x[rr]),pos=(x[rr]>float(d['c'])).mean(),deficit=(x[rr]-local[sel]).mean(),contrast=(aff[sel]-local[sel]).mean(),local=local[sel].mean(),cross=cross[rr].mean(),surf=cpu(c.surface[gpu(rr)]).mean(),dist=dist[sel].mean(),views=float(d['counts'][gpu(rr)].float().mean()))
        rows.append(z)
    if j<2:print(pd.DataFrame(rows)[lambda z:z.q==q].round(3).to_string(index=False))
 pd.DataFrame(rows).to_csv(T/'metrics/waves32.csv',index=False)
setup();inspect('d_kitchen',[39630,174137,214428,199687])

