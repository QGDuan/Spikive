"""Serve sealed V31 and a separately labeled, post-hoc recalibration. Keep exactly one active scene."""
from pathlib import Path
import sys,hashlib,contextlib,traceback,json
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T/'free/code'))
from session import Runtime
from core31 import read,now,Context,t
class QueryContext(Context):
    """Share resident tensors. The three policies differ only in this scalar readout and their learned coefficients."""
    def __init__(self,base):
        vars(self).update(vars(base))
    def inputs(self,seed):
        if self.policy!='Conditional':return super().inputs(seed)
        a=self.e.sim(self.i,self.i.new_full(self.i.shape,seed),self.sub)
        valid=self.visible&(self.i!=seed)&(a>-2.)
        n=valid.sum()
        r=t.where(n>0,t.where(valid,a,0.).sum()/n.clamp_min(1),self.mean)
        z=(self.wide[seed]-self.pop)-(r-self.mean)
        return a,self.center[seed],z

class Session(Runtime):
    def field(self,s):
        field,load=super().field(s)
        key=self.revised or 'OnePass'
        if not isinstance(field.ctx,QueryContext):field.ctx=QueryContext(field.ctx)
        if self.revised and key not in field.models:
            t=now()
            file=T/f'policy/{s}.json' if key=='V31C' else T/f'study/live/{s}.json'
            assert hashlib.sha256(file.read_bytes()).hexdigest()==read(self.lock)['models'][s]
            cfg=read(file);assert cfg['source']==field.e.lock
            field.policy[key]=cfg['policy'];field.models[key]=cfg['parameters']
            field.prepare(key)
            load+=now()-t
        field.base=key
        return field,load
    def process(self,method,body):
        self.revised=body.get('mode') if isinstance(body,dict)and body.get('mode')in ('V31R','V31C')else None
        self.lock=T/('policy.json'if self.revised=='V31C'else'study/live.json')
        if self.revised:body={**body,'mode':'V31'}
        reply=super().process(method,body)
        if self.revised:reply.update(mode=self.revised,model='SAM2 '+self.revised,calibration=read(self.lock)['candidate'])
        return reply
if __name__=='__main__':
    runtime=Session()
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if not isinstance(req,dict)or set(req)!={'method','body'}:raise ValueError('无效的请求结构')
            with contextlib.redirect_stdout(sys.stderr):
                out=runtime.process(req['method'],req['body'])
            reply=json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        except ValueError as e:
            reply=json.dumps(dict(status=400,error=str(e)))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            reply=json.dumps(dict(status=500,error='V31 解码或校验失败'))
        print(reply,flush=True)
    runtime.close()

