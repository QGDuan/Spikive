"""Frozen one-dimensional loss slices. No evaluation rows, labels or images."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
import json,hashlib
base=Path(__file__).resolve().parent
paths=sorted((base/'work/events').glob('*.npz'))
assert len(paths)==28
def corr(x,y):
 a=x-x.mean();b=y-y.mean()
 return (a@b)/max(np.sqrt(a@a)*np.sqrt(b@b),1.e-30)
def residual(x,P,w):
 root=np.sqrt(w)
 m=np.linalg.lstsq(P*root[:,None],x*root,rcond=None)[0]
 return x-P@m
def detail(f):
 z=dict(np.load(f));s=f.stem
 n=len(z['x']);ones=np.ones(n)
 p=z['p'];q=z['q'];u=z['u'];h=z['h']
 d=q-p;w=p*(1-p)
 assert np.max(np.abs(h-z['signed']-z['spread']))<1.e-6
 def loss(lam):
  v=u-lam*h;return (np.logaddexp(v,0)-q*v).mean()+.5*lam**2/n
 def grad(lam):
  return ((q-expit(u-lam*h))*h).mean()+lam/n
 # Intercept fixed to Receiver, all other coefficients and event prefixes frozen.
 opt=brentq(grad,-n,n)
 assert abs(grad(opt))<1.e-11 and opt<0 and loss(opt)<loss(0)
 mid=1.e-5
 err=abs((loss(mid)-loss(-mid))/(2*mid)-grad(0))
 phase=(z['tick']==1).astype(float)
 x=z['x']-z['c'];cx=z['mean_neighbour']-z['c']
 P=np.stack([ones,x,z['z'],z['u']],1)
 blocks={'ones':ones[:,None],'current':P,'current_phase':np.c_[P,phase,z['count']**.5,(z['history']>0).astype(float)],
 'current_neighbour':np.c_[P,cx],'current_neighbour_phase':np.c_[P,cx,phase,z['count']**.5,(z['history']>0).astype(float)]}
 deltas={name:z[name]for name in ['h','rev','spread','signed','camera','persistent','absolute','interface','views','count']}
 aggregate=dict(scene=s,n=n,grad=grad(0),fd_error=err,signed_opt=opt,loss_unprojected=loss(opt),loss_zero=loss(0),
      improvement=loss(0)-loss(opt),shift=(p>=.5).mean(),loose=(expit(u-opt*h)>=.5).mean(),corr_x=corr(x,z['y']),corr_H=corr(h,z['alt_h']),
      corr_signed=corr(z['signed'],z['alt_signed']),corr_dispersion=corr(z['spread'],z['alt_spread']),corr_cam=corr(z['camera'],z['alt_camera']),
      corr_interface=corr(z['interface'],z['alt_interface']),corr_reverse=corr(z['rev'],z['alt_rev']),
      corr_support=corr(z['views'],z['alt_views']),repeat_support=(z['repeated']>0).mean(),repeated_nonzero=(z['persistent']>0).mean(),
      launch_gradient=(d*phase).mean(),late_gradient=(d*(1-phase)).mean(),
      alllower=(d[z['x']<=z['mean_neighbour']]).mean(),allhigher=(d[z['x']>z['mean_neighbour']]).mean())
 for key,X in blocks.items():
  a=residual(h,X,w)
  aggregate['partial_'+key]=(d*a).mean()
 for label,v in deltas.items():
  aggregate['g_'+label]=(d*v).mean()
  aggregate['rms_'+label]=np.sqrt(np.mean(v*v))
 common_x=np.c_[ones,x]
 common_y=np.c_[ones,z['y']]
 aggregate['corr_H_given_self']=corr(residual(h,common_x,ones),residual(z['alt_h'],common_y,ones))
 # Control for the linear component of the running evidence, then for the physical neighbourhood mean.
 J=np.c_[common_x,cx]

 alt_x=z['y']+2*z['alt_signed']/z['alt_sigma']
 aggregate['corr_H_given_self_neighbours']=corr(residual(h,J,ones),residual(z['alt_h'],np.c_[common_y,alt_x],ones))
 on=phase==1
 groups={'all':ones>0,'launch':on,'later':~on,'same_tick_only':z['history']==0,'memory':z['history']>0,'one_in':z['count']==1,'many_in':z['count']>1,
         'tick_2':z['tick']==2,'tick_3_4':(z['tick']>=3)&(z['tick']<=4),'tick_5plus':z['tick']>=5,
         'self_above':z['x']>z['mean_neighbour'],'self_not_above':z['x']<=z['mean_neighbour'],
         'views0':z['views']==0,'views1':z['views']==1,'views2plus':z['views']>=2,'views4plus':z['views']>=4,
         'V31C':ones>0}
 by=[]
 for key,sel in groups.items():
  if not np.any(sel):continue
  v,pref=(z['q0'],expit(z['u0']))if key=='V31C' else (q,p)
  dv=v-pref
  by.append(dict(scene=s,group=key,n=int(sel.sum()),frac=sel.mean(),grad=(dv*h)[sel].mean(),g_signed=(dv*z['signed'])[sel].mean(),g_spread=(dv*z['spread'])[sel].mean(),
   contribution=(dv*h*sel).mean(),mean_error=dv[sel].mean(),goal=v[sel].mean(),pred=pref[sel].mean(),
   corr_H=corr(h[sel],z['alt_h'][sel]),corr_x=corr(x[sel],z['y'][sel]),grad_complement=(dv*z['alt_h'])[sel].mean(),
   H=h[sel].mean(),H2=z['alt_h'][sel].mean()))
 return aggregate,by
if __name__=='__main__':
 aggregate=[];rows=[]
 for f in paths:
  a,b=detail(f);aggregate.append(a);rows.extend(b)
 frame=pd.DataFrame(aggregate)
 stable=pd.DataFrame(rows)
 frame.to_csv(base/'loss-profile.csv',index=False)
 stable.to_csv(base/'phase-by-scene.csv',index=False)
 group=stable.groupby('group').mean(numeric_only=True);group['rows']=stable.groupby('group').n.sum()
 group['scenes']=stable.groupby('group').scene.nunique()
 group.to_csv(base/'phase.csv')
 stats=pd.DataFrame({'mean':frame.mean(numeric_only=True),'min':frame.min(numeric_only=True),'max':frame.max(numeric_only=True),'negative':(frame.select_dtypes(include='number')<0).sum()})
 stats.to_csv(base/'summary.csv')
 print(stats.round(6));print(group[['rows','mean_error','grad','contribution']].round(6))

