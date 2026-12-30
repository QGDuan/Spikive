"""Same W/B circuit. Optional learned across-view spike-population quality."""
from decoder import *
from score33 import Auto,gains
class Ranked(Decoder):
 def __init__(self,s,cfg):
    super().__init__(s,cfg)
    lock=read(T/'supplement/lock.json')
    for k in ('code/current33.py','code/score33.py','lock.json','supplement/score.json'):
        if hd(T/k)!=lock['names'][k]:raise ValueError('学习评分校验错误')
    self.score33=Auto(read(T/'supplement/score.json'))
    self.scoring=False
 @t.inference_mode()
 def one(self,seed,mode='V33',report=True):
    if not self.scoring:return super().one(seed,mode,report)
    state=self.respond3(seed,mode)
    h,d,x=state
    idx,scores=self.score33.choose(x,gains(self.ctx,d,h,seed))
    out=self.choose(seed,mode,state,names[idx],'if',report)
    a=out['hierarchy']
    for key in ['gain','inner','intermediate','outer','breadth']:del a[key]
    a.update(requested='score',automatic=names[idx],margin=float(scores[2]-max(scores[:2])),scores=scores)
    return out
 def multi(self,pts,mode='V33',level='auto'):
    self.scoring=level=='score'
    try:return super().multi(pts,mode,'auto' if self.scoring else level)
    finally:self.scoring=False

