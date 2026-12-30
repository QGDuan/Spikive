"""Offline single-model click API. Load exactly the requested channel file. Read no evaluation data."""
from chan_infer import Model,Decoder,Tuned,t,linear,M,read,verify,file_sha,names,np,gpu,setup,sys,json,SC
class Online(Decoder):
 @t.inference_mode()
 def __init__(self,s,mode):
    if s not in SC:raise ValueError('Unknown reconstruction')
    self.mode=mode
    allowed=[b+'C'+str(k) for b in 'UMDT' for k in (1,8,576)]
    if mode in allowed:
        lock=read(M/'channel_models/lock.json')
        assert lock['v33m']==file_sha(M/'lock.json')
        key=mode[0]+'/'+s
        z=verify(M/f'channel_models/{key}.json',lock['models'][key])
        m=z['models'][mode]
    elif mode in ('V33','V33M','V33Top','V33D'):
        lock=read(M/'lock.json')
        z=verify(M/f'runtime/{s}.json',lock['weights'][s])
        m=z['models'][mode]
    else:raise ValueError('Unknown method')
    assert z['scene']==s
    super().__init__(s,dict(source=z['source'],models={'V33':m}))
    self.term=None
    if 'beta'in m:
        self.ctx.__class__=Tuned
        tok=self.e.token.view(15,4096,576)
        self.stats=(tok,tok.mean(1),tok.square().mean(1))
        b=np.array(m['beta']);n=len(b)
        # Single output, independent of all other trained regimes.
        self.term=gpu((np.repeat(b,576//n)*np.sqrt(n)/576.).astype('f4')[:,None])
 @t.inference_mode()
 def branches(self,seed,k,d=None):
    if self.term is not None:
        if d is None:d=self.ctx.query(seed)
        d['term']=linear(self.e,seed,self.term,self.stats)[:,0]
    return super().branches(seed,k,d)
 @t.inference_mode()
 def query3d(self,pts,level='auto'):
    if not 1<=len(pts)<=32 or len({i for i,v in pts})!=len(pts) or not any(v==1 for i,v in pts):raise ValueError('Invalid points')
    if not all(type(i)==type(v)==int and 0<=i<self.n and v in (0,1) for i,v in pts):raise ValueError('Invalid point')
    if level not in ('auto',*names):raise ValueError('Invalid level')
    result=super().multi(pts,'V33',level)
    result['mode']=self.mode
    return result
if __name__=='__main__':
 setup()
 req=json.load(sys.stdin)
 model=Online(req['scene'],req['mode'])
 json.dump({k:model.query3d(v['points'],v.get('level','auto'))for k,v in req['groups'].items()},sys.stdout,allow_nan=False,ensure_ascii=False)
