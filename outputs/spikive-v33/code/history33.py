"""Training-free descriptive diagnostics for older V31 trajectories. No mask or instance label."""
from compass import *
import pandas as pd
U=T.parent/'spikive-v32'
@t.inference_mode()
def get(s,seeds):
 cfg=read(U/f'runtimeC/{s}.json');cfg['models']['V32']=cfg['models']['V32C']
 f=ModelC(s,cfg);c=f.ctx;rows=[]
 loc=cpu(c.link).clip(-1,1).mean(1)
 for j,q in enumerate(seeds):
    out,d=c.respond(q,cfg['models']['V32'],f.prepare('V32'),f.dst)
    r=out['ids'];ticks=out['ticks'];x=cpu(d['x']);cross=cpu(d['cross']);k=f.dst[r]
    z=dict(scene=s,i=j,seed=q,n=len(r),tick=ticks[-1],nc=int(d['counts'][q]),mu=float(c.mean),sd=float(c.sd),C=float(d['c']),D=float(c.wide[q]),nul=float(d['alt']),Z=float(d['z']),L=loc[q],surf=float(c.surface[q]),pop=float(c.pop))
    z.update(dict(zip(['contrast','radius','peak','near','mid','persistence'],cpu(d['angles']/c.sd))))
    for key,vals in [('x',x),('cross',cross),('margin',(x-z['nul'])/z['sd']),('local',(x-loc)/z['sd']),('joint',(x-.5*(z['C']+loc))/z['sd'])]:
        for tag,idx in [('first',ticks==1),('second',ticks==2),('mid',(ticks>1)&(ticks<=4)),('later',ticks>4),('all',ticks>0)]:
            if idx.any():z[f'{key}_{tag}']=vals[r[idx]].mean()
    rows.append(z)
 return rows
if __name__=='__main__':
 setup();data=[]
 for s,seeds in read(V/'judge/new-seeds.json').items():
    data+=get(s,seeds+([39630,174137,199687]if s=='d_kitchen'else[]));t.cuda.empty_cache()
    pd.DataFrame(data).to_csv(T/'metrics/history.csv',index=False);print(s,len(data))

