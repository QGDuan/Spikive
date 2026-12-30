"""Single-step interventions on nonzero learned terms at actual decision prefixes. No refitting."""
from audit32 import *
import pandas as pd
assert tag=='final'
@t.no_grad()
def measure(s):
 cfg=read(root/f'{tag}/models/{s}.json')
 m={k:cfg['models']['V32'][k]for k in keys};v=gpu(np.array(list(m.values())))
 e=scene(s);assert cfg['source']==e.lock
 R=scales(e);a=Evidence(e,R,A);b=Evidence(e,R,H)
 r,log=traces(e,a,b,m)
 assert [d['seed'] for d in log['starts']]==[d['seed']for d in cfg['trace']['starts']]
 U=forward(v,r)[0]
 assert log['mismatch']==0
 assert sha(cpu(e.token))==e.lock['token']
 dt=t.segment_reduce((r['age']>0).double(),'sum',lengths=r['num'])>0
 n=r['rep_count'];m1=r['launch']>0
 groups={'first':m1,'later':~m1,'all':n>=0,'unpaired':n<2,'paired':n>=2,'delayed':dt,'one_tick':~dt}
 out=[]
 pairs=[('crossW',),('crossB',),('crossW','crossB'),('surface',),('span',),('launch',),('context',)]
 for skip in pairs:
    null=v.clone()
    for k in skip:null[keys.index(k)]=0.
    bare=forward(null,r)[0]
    delta=U-bare
    for name,test in groups.items():
        if not test.any():continue
        out.append(dict(scene=s,drop='+'.join(skip),group=name,rows=int(test.sum()),spikes=int(((U>=0)&test).sum()),
          lower=int(((delta< -1.e-7)&test).sum()),higher=int(((delta>1.e-7)&test).sum()),
          inhibited=int(((U<0)&(bare>=0)&test).sum()),assisted=int(((U>=0)&(bare<0)&test).sum()),
          robust_inhibited=int(((U< -1.e-5)&(bare>1.e-5)&test).sum()),robust_assisted=int(((U>1.e-5)&(bare< -1.e-5)&test).sum()),
          dU=float(delta[test].mean())))
 return out
if __name__=='__main__':
 rows=[]
 for s in all_scenes:
    rows.extend(measure(s));t.cuda.empty_cache()
    print(s,t.cuda.max_memory_reserved()//2**20,flush=True)
 res=pd.DataFrame(rows)
 agg=res.groupby(['drop','group']).sum(numeric_only=True).drop(columns='dU')
 agg['inhibition_scenes']=(res.inhibited>0).groupby([res['drop'],res.group]).sum()
 agg['assistance_scenes']=(res.assisted>0).groupby([res['drop'],res.group]).sum()
 assert agg.loc[('crossB','unpaired'),'inhibited']==0 and agg.loc[('crossB','unpaired'),'assisted']==0
 assert agg.loc[('launch','later'),'inhibited']==0 and agg.loc[('launch','later'),'assisted']==0
 res.to_csv(D/'inhibition32.csv',index=False,mode='x')
 agg.to_csv(D/'inhibition32-total.csv',mode='x')
 print(agg.xs('all',level='group'))

