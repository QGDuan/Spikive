"""The readout forecasts evidence in disjoint views, never a class, IoU, or pixel label."""
import numpy as np
def context(x):
    return np.asarray([x['contrast'],x['whole_count'],x['middle_coverage'],x['part_coverage'],x['whole_coverage'],
           *[np.mean([x[n+'_'+k]for k in ('confidence','preference','persistent')])for n in ('part','middle','whole')]])
class Readout:
 def __init__(self,cfg):
    self.features=cfg['features']
    self.norm,self.scale,self.base,self.std=map(np.asarray,[cfg[k]for k in ['mean','scale','base','std']])
    self.layers=[(np.asarray(w),np.asarray(b)) for w,b in cfg['layers']]
    self.steps=cfg['steps']
 def expect(self,x,method='if'):
    raw=context(x)
    if method=='mean':return raw
    v=(np.asarray([x[k]for k in self.features])-self.norm)/self.scale
    v=v.clip(-3.,3.)
    for i,(w,b) in enumerate(self.layers):
        v=v@w+b
        if i+1<len(self.layers):
            v=v.clip(0.)
            # Soft reset subtracts one unit per spike. Initial residual charge 1/2.
            if method=='if':v=np.floor(v*self.steps+.5)/self.steps
    return raw+self.std*v*.5
 def decision(self,x,method='if'):
    y=self.expect(x,method)
    raw=context(x);pred=2.*y-raw
    z=(y-self.base)/self.std
    i=self.features.index('whole_log_count')
    active=(x['whole_log_count']-self.norm[i])/self.scale[i]
    breadth=float((np.mean(z[:3])+z[4]+active)/3.)
    # Two mechanistically distinct routes to expansion: broad activation or
    # positive evidence at the exterior under both measured and forecast views.
    margin=max(breadth,float(min(raw[7],pred[7])/self.std[7]))
    # Compare retained support against support lost across the first boundary.
    gain=float(min(2*raw[6]-raw[5],2*pred[6]-pred[5]))
    choose=2 if margin>=0. else (1 if gain>=0. else 0)
    return choose,dict(margin=margin,breadth=breadth,gain=gain,inner=float(y[5]),intermediate=float(y[6]),outer=float(y[7]))
