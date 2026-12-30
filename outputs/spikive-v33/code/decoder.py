"""Interactive, single-origin three-level decoding. No camera masks or reference version needed."""
from sense import *
from readout import Readout
class Decoder(Three):
 @t.inference_mode()
 def __init__(self,s,cfg):
    super().__init__(s,cfg)
    h=T/'learn/readout.json'
    if hd(h)!=read(T/'lock.json')['head']:raise ValueError('层级读出校验失败')
    self.gate=Readout(read(h))
    self.level='auto';self.hierarchy={}
    self.prepare('V33')
 @t.inference_mode()
 def respond3(self,seed,mode):
    heads,d=self.branches(seed,mode)
    x=describe(self.ctx,seed,d,heads)
    return heads,d,x
 @t.inference_mode()
 def choose(self,seed,mode,state,level='auto',method='if',report=True):
    heads,d,x=state
    auto,scores=self.gate.decision(x,method)
    which=auto if level=='auto' else names.index(level)
    out=dict(heads[which])
    out['propagate_ms']=sum(z['propagate_ms']for z in heads)
    out['hierarchy']=dict(requested=level,selected=names[which],automatic=names[auto],
        **{k:len(o['ids'])for k,o in zip(names,heads)},**{k+'_tick':int(o['ticks'][-1])for k,o in zip(names,heads)},**scores)
    if report:
        self.hierarchy[seed]=out['hierarchy']
        rep=cpu(d['counts']>1)
        self.detail[seed]=dict(seed_views=int(d['counts'][seed]),repeated=float((out['seen']*rep).sum()/max(1,int(out['seen'].sum()))),
               active_repeated=float(rep[out['ids']].mean()),extent=float(d['span']),launch=float(self.models[mode]['launch']))
    return out
 def one(self,seed,mode='V33',report=True):
    return self.choose(seed,mode,self.respond3(seed,mode),self.level,report=report)
 def multi(self,pts,mode='V33',level='auto'):
    if level not in ('auto',*names):raise ValueError('层级有误')
    self.level=level;self.hierarchy.clear()
    try:
        y=super().multi(pts,mode)
        y['hierarchy']=self.hierarchy[y['synapse']['origin']]
        y['prompts_hierarchy']=[dict(id=i,label=l,**self.hierarchy[i])for i,l in pts]
        return y
    finally:self.level='auto'

