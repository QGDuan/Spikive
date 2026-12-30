"""Isolated, deployable inference for V33M. Only V33 frozen features, geometry and weights are opened."""
from m33base import *
sys.addaudithook(guard_decode)
from decoder import *
from q33 import Quality,group,gains,split
ARMS={'V33':('V33Mid','V33Q'),'V33M':('V33M','V33MQ','V33MFloat','V33MMid'),
      'V33Sham':('V33Sham',),'V33Top':('V33Top',),'V33D':('V33D','V33DQ','V33DMid')}
LEVEL={'V33Q':'score','V33Mid':'middle','V33MQ':'score','V33MMid':'middle','V33MFloat':'float','V33DQ':'score','V33DMid':'middle'}
def verify(p,digest):
 assert file_sha(p)==digest,p
 return read(p)
class Model(Decoder):
 def __init__(self,s):
    lock=read(M/'lock.json')
    cfg=verify(M/f'runtime/{s}.json',lock['weights'][s])
    assert cfg['scene']==s
    super().__init__(s,cfg)
    self.scored={}
    for mode in ('V33','V33M'):
        path=f'quality/{mode}/{group(s)}.json'
        head=verify(M/path,lock['scores'][path])
        assert split(s) not in head['included']
        self.scored[mode]=Quality(head)
    self.policy='auto'
 @t.inference_mode()
 def decide(self,seed,mode,state,level='auto',report=False):
    if level not in ('score','float'):return self.choose(seed,mode,state,level,report=report)
    heads,d,x=state
    net=self.scored['V33' if mode=='V33' else 'V33M']
    layer,scores=net.choose(x,gains(self.ctx,d,heads,seed),digital=(level=='score'))
    res=self.choose(seed,mode,state,names[layer],report=report)
    hi=res['hierarchy']
    for item in ('inner','gain','intermediate','outer','breadth'):del hi[item]
    hi.update(automatic=names[layer],scores=scores,requested=level,margin=float(scores[2]-max(scores[:2])))
    return res
 def one(self,seed,mode='V33M',report=True):
    return self.decide(seed,mode,self.respond3(seed,mode),self.policy,report)
 def multi(self,pts,mode='V33M',level='auto'):
    if mode not in self.models or level not in ('auto','score','float',*names):raise ValueError('invalid mode or level')
    if not 1<=len(pts)<=32 or len({i for i,y in pts})!=len(pts) or not any(y==1 for i,y in pts):raise ValueError('invalid prompt list')
    if any(not (type(i)==type(y)==int and 0<=i<self.n and y in (0,1)) for i,y in pts):raise ValueError('invalid prompt')
    self.policy=level
    try:return super().multi(pts,mode,'auto')
    finally:self.policy='auto'
if __name__=='__main__':
 setup()
 request=json.load(sys.stdin)
 model=Model(request['scene'])
 res={k:model.multi(g['points'],g.get('mode','V33M'),g.get('level','auto')) for k,g in request['groups'].items()}
 json.dump(res,sys.stdout,ensure_ascii=False,allow_nan=False)
