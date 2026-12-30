"""Optional corrected worker. The protocol and all three model configurations are unchanged."""
from session import Runtime,now,json,sys,traceback,contextlib
from observed import Observed

class Corrected(Runtime):
    def field(self,s):
        if self.active is not None and self.active.s==s:
            return self.active,0.
        start=now()
        if self.active is not None:
            self.close()
        self.active=Observed(s)
        return self.active, now()-start
    def process(self,method,body):
        reply=super().process(method,body)
        reply['reference']='V30Observed'
        if 'synapse' in reply:
            reply['observed_rivals']=int(self.active.present[reply['synapse']['origin']])
        return reply

if __name__=='__main__':
    runtime=Corrected()
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if not isinstance(req,dict)or set(req)!={'method','body'}:
                raise ValueError('无效的请求结构')
            with contextlib.redirect_stdout(sys.stderr):
                out=runtime.process(req['method'],req['body'])
            reply=json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        except ValueError as e:
            reply=json.dumps(dict(status=400,error=str(e)))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            reply=json.dumps(dict(status=500,error='V30 解码或校验失败'))
        print(reply,flush=True)
    runtime.close()
