"""One independent 3D result per object. Python standard library; local workbench only.
Each key starts an independent positive/negative competition, analogous to SAM's batch axis.
Different keys can share points. The existing HTTP runtime handles one object per call."""
import http.client,json,hashlib,array,sys

def ray(camera,label=1):
    return dict(id=camera.get('seed',-1),label=label,ray={k:camera[k] for k in ('x','y','size','K','R','T')})

def objects(scene,groups):
    """groups = {object_id: {"prompts":[...], "level":"auto"}}"""
    if not isinstance(groups,dict) or not groups:raise ValueError('每个对象需要一个独立的名字和提示组')
    conn=http.client.HTTPConnection('127.0.0.1',8793,timeout=75)
    output={}
    try:
        for identifier,params in groups.items():
            body=dict(scene=scene,mode='V33',prompts=params['prompts'],level=params.get('level','auto'))
            conn.request('POST','/api/free33/click',json.dumps(body),{'Content-Type':'application/json'})
            res=conn.getresponse();response=json.loads(res.read())
            if res.status!=200:raise ValueError((identifier,response.get('error')))
            if response['scene']!=scene or response['mode']!='V33' or response['hierarchy']['requested']!=body['level']:
                raise RuntimeError('场景、版本或层级不符')
            idx=array.array('i',response['ids'])
            if sys.byteorder!='little':idx.byteswap()
            if response['fired']!=len(idx) or hashlib.sha256(idx.tobytes()).hexdigest()!=response['sha']:
                raise RuntimeError('三维返回点与校验值不符')
            output[identifier]=response
    finally:conn.close()
    return output

if __name__=='__main__':
    request=json.load(sys.stdin)
    json.dump(objects(request['scene'],request['groups']),sys.stdout,ensure_ascii=False)

