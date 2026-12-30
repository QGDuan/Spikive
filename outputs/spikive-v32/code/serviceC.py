"""SAM2 V32 isolated runtime. One cached physical scene, one sealed model, local stdin/stdout."""
import gc, sys, json, traceback, contextlib
from compass import ModelC,now,t,all_scenes,setup,T,read,hd
MODES=('V32','V32B','V32C')

class Runtime:
    def __init__(self):
        setup()
        self.active = None

    def field(self, s):
        if self.active is not None and self.active.s == s:
            return self.active, 0.
        start = now()
        if self.active is not None:
            self.close()
        p=T/f'runtime/{s}.json'
        if hd(p)!=read(T/'lock.json')['runtime'][s]:raise ValueError('版本参数校验失败')
        cfg=read(p)
        assert cfg['scene']==s and list(cfg['models'])==['V32']
        bp=T/f'runtimeB/{s}.json'
        if hd(bp)!=read(T/'lockB.json')['runtime'][s]:raise ValueError('V32B 参数校验失败')
        rev=read(bp)
        if rev['scene']!=s or rev['source']!=cfg['source']or list(rev['models'])!=['V32B']:raise ValueError('数据源不匹配')
        cfg['models'].update(rev['models'])
        cp=T/f'runtimeC/{s}.json'
        if hd(cp)!=read(T/'lockC.json')['runtime'][s]:raise ValueError('V32C 参数校验失败')
        candidate=read(cp)
        if candidate['scene']!=s or candidate['source']!=cfg['source']or list(candidate['models'])!=['V32C']:raise ValueError('数据源不匹配')
        cfg['models'].update(candidate['models'])
        self.active = ModelC(s,cfg)
        self.active.prepare('V32C')
        self.active.prepare('V32B')
        t.cuda.synchronize()
        return self.active, now()-start

    def process(self, method, body):
        if not isinstance(body,dict) or body.get('scene') not in all_scenes:
            raise ValueError('需要已发布场景')
        scene, mode = body['scene'], body.get('mode','V32')
        if mode not in MODES or method not in ('warm','click'):
            raise ValueError('不支持的请求或版本')
        attrs = {'scene','mode'} | ({'prompts'} if method=='click' else set())
        if set(body)-attrs:
            raise ValueError('请求中有多余字段')
        pts = []
        if method=='click':
            rows = body.get('prompts')
            if not isinstance(rows,list) or not 1<=len(rows)<=32:
                raise ValueError('需要 1 到 32 个三维点')
            for row in rows:
                if (not isinstance(row,dict) or set(row)!={'id','label'} or
                    type(row['id'])!=int or type(row['label'])!=int or
                    not 0<=row['id']<1048576 or row['label'] not in (0,1)):
                    raise ValueError('点号或正负标记有误')
                pts.append((row['id'],row['label']))
            if not any(l for _,l in pts) or len(set(z for z,_ in pts))!=len(pts):
                raise ValueError('点号不可重复且至少需要一个正点')
        f,ms = self.field(scene)
        if any(z>=f.n for z,_ in pts):
            raise ValueError('点号越界')
        reply = dict(scene=scene,mode=mode,n=f.n,load_ms=ms,model='SAM2 '+mode,release=32,reference="V32",
                     xyz_sha=f.e.lock['xyz'],token_sha=f.e.lock['token'])
        if pts:
            reply.update(f.multi(pts,mode))
            reply["observed_rivals"]=int(f.present[reply["synapse"]["origin"]])
        return reply

    def close(self):
        self.active = None
        gc.collect()
        t.cuda.empty_cache()

if __name__=='__main__':
    runtime = Runtime()
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if not isinstance(req,dict) or set(req)!={'method','body'}:
                raise ValueError('无效的请求结构')
            with contextlib.redirect_stdout(sys.stderr):
                out = runtime.process(req['method'],req['body'])
            reply = json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        except ValueError as e:
            reply = json.dumps(dict(status=400,error=str(e)))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            reply = json.dumps(dict(status=500,error='V32 解码或校验失败'))
        print(reply,flush=True)
    runtime.close()
