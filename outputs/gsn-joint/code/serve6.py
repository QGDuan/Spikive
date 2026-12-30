"""Local GSN 6 CPU workbench. Reuse V5 camera rays, geometry, PLY attributes and previews."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import time
from urllib.parse import urlsplit
import numpy as np
from http.server import ThreadingHTTPServer
from click5 import OUT as SOURCE, vertices, graph_files
from serve5 import Handler as Http5, Scene as Projection5
from render6_apply import apply as apply_appearance, digest

HERE=Path(__file__).resolve().parents[1]
LIVE=HERE/'live'
METHODS=('v5','base','surface','boundary','joint','observed')
APPEARANCE=HERE/'render/consensus'


class Engine:
    """Feed a sequence of ray hits to the learner, timing only the decoding call."""
    def __init__(self, decoder, count):
        self.decoder=decoder
        self.count=count
        self.used=0
        self.method=None

    def clicks(self,seeds):
        started=time.perf_counter_ns()
        cpu=time.process_time_ns()
        result=self.decoder.clicks(seeds,method=self.method)
        self.cpu=(time.process_time_ns()-cpu)*1e-6
        self.ms=(time.perf_counter_ns()-started)*1e-6
        if len(result)!=len(seeds):
            raise RuntimeError('invalid batch size')
        ids=[]
        for seed,v in zip(seeds,result):
            x=np.asarray(v)
            if x.ndim!=1 or (x.size and (seed<0 or x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=self.count)):
                raise RuntimeError('invalid vertex IDs')
            ids.append(np.ascontiguousarray(x,dtype='<i4'))
        self.sha=[hashlib.sha256(x.tobytes()).hexdigest()for x in ids]
        return ids


class Scene(Projection5):
    def __init__(self,name,decoder):
        self.name=name
        self.points,self.lines=vertices(name,'shared','relief')
        self.appearance='consensus'
        self.points=apply_appearance(name,self.points,folder=APPEARANCE)
        info=json.loads((HERE/'render/direction_manifest.json').read_text())[name][self.appearance]
        if digest(self.points)!=info['after']:
            raise RuntimeError('外观增量校验失败')
        self.pick={}
        with graph_files('relief',name,archive=True,picks_only=True)as path:
            for f in (path/'obs').glob('pick*.npz'):
                with np.load(f)as a:
                    self.pick[int(f.stem[4:])]=a['ids'].copy()
        for p in self.pick.values():
            if p.min() < -1 or p.max() >= len(self.points):
                raise ValueError('射线索引越界')
        self.engine=Engine(decoder(name),len(self.points))

    def get(self,args,export=False):
        self.engine.method=args['method']
        body=super().get(args,export)
        if export:return body
        size=struct.unpack_from('<I',body)[0]
        head=json.loads(body[4:size+4])
        # Legacy thread count is not necessarily available from the learner.
        head.pop('used',None)
        head.update(ms=self.engine.ms,cpu_ms=self.engine.cpu,method=args['method'],scene=self.name,appearance=self.appearance)
        for row,sha in zip(head['rows'],self.engine.sha):
            row['sha256']=sha
        data=json.dumps(head,separators=(',',':')).encode()
        return b''.join((struct.pack('<I',len(data)),data,memoryview(body)[size+4:]))


class Pool:
    """Keep only the active scene. Never switch training weights by scene ID."""
    def __init__(self,decoder):
        self.decoder=decoder
        self.lock=threading.Lock()
        self.current=None
        catalog=json.loads((SOURCE/'cameras5.json').read_text())
        self.items={s:v for s,v in catalog.items()if (SOURCE/f'checkpoints/relief/{s}.zip').is_file()}
        self.files={'/':(LIVE/'index.html','text/html'),'/live.js':(LIVE/'live.js','text/javascript'),
                    '/live.css':(LIVE/'live.css','text/css'),'/render5.js':(SOURCE/'code/render5.js','text/javascript'),
                    '/examples':(LIVE/'examples.json','application/json')}
        for s,views in self.items.items():
            for camera in views:
                key='photos/'+s+'_'+str(camera['view'])+'.js'
                self.files['/'+key]=(SOURCE/key,'text/javascript')

    def get(self,args,export=False):
        if not isinstance(args,dict):raise ValueError('请求体格式错误')
        sc=args.get('scene')
        method=args.get('method',args.get('mode','observed'))
        if not isinstance(sc,str)or sc not in self.items:raise ValueError('未知场景')
        if method not in METHODS:raise ValueError('未知解码方法')
        pts=args.get('points')
        if not isinstance(pts,list) or not 1<=len(pts)<=8:raise ValueError('请给出一至八个点击')
        if export and len(pts)!=1:raise ValueError('只可导出一个选区')
        with self.lock:
            if self.current is None or self.current.name!=sc:
                self.current=None
                self.current=Scene(sc,self.decoder)
            return self.current.get(dict(method=method,points=pts),export)


class Handler(Http5):
    def do_GET(self):
        if not self.local():return self.send_error(403)
        pool=self.server.pool
        path=urlsplit(self.path).path
        if path=='/catalog':return self.reply(200,json.dumps(pool.items).encode(),'application/json')
        if path=='/methods':return self.reply(200,json.dumps(METHODS).encode(),'application/json')
        if path not in pool.files:return self.send_error(404)
        f,mime=pool.files[path]
        return self.reply(200,f.read_bytes(),mime)


def serve(port=8756,decoder=None):
    if port==8755:raise ValueError('8755 已留给 V5')
    if decoder is None:
        from joint6 import Decoder
        decoder=Decoder
    with ThreadingHTTPServer(('127.0.0.1',port),Handler)as s:
        s.pool=Pool(decoder)
        if not s.pool.items:raise RuntimeError('未找到 relief 场景')
        print(f'http://127.0.0.1:{s.server_port}/',list(s.pool.items),flush=True)
        try:s.serve_forever()
        except KeyboardInterrupt:pass


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8756)
    serve(p.parse_args().port)
