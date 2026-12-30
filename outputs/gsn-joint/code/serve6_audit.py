"""Exercise the running UI's HTTP API on held-out prompt traces.

Compare all returned ordered 3-D ID hashes against the saved metrics. Check
that each method has the same camera set, and that per-scene PLY exports are
byte-exact excerpts of the consensus-calibrated, frozen-feature geometry.
"""
import argparse,hashlib,json,csv,struct,urllib.request,tempfile
from pathlib import Path
import numpy as np
from serve6 import METHODS,HERE,APPEARANCE
from click5 import vertices,ply_bytes
from render6_apply import apply,digest
from joint6 import Decoder
from eval6 import tasks,read_csv,SCENES

def main(port=8756):
    base='http://127.0.0.1:'+str(port)
    def request(route,**payload):
        r=urllib.request.Request(base+route,data=json.dumps(payload).encode()if payload else None,
                                headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(r,timeout=90)as reply:
            assert reply.status==200
            return reply.read()
    catalog=json.loads(request('/catalog'))
    assert set(catalog)==set(SCENES) and sum(map(len,catalog.values()))==18
    assert tuple(json.loads(request('/methods')))==METHODS
    entries=read_csv(HERE/'metrics/ids6.csv')
    updates=json.loads((HERE/'render/direction_manifest.json').read_text())
    logs=[];requests=0;rows=0
    for sc in SCENES:
        prompts=tasks(sc)
        sized={str(v['view']):(int(np.prod(v['size']))+7)//8 for v in catalog[sc]}
        for method in METHODS:
            refs=[r for r in entries if r['method']==method and r['scene']==sc]
            assert len(prompts)==len(refs)
            for i in range(0,len(refs),8):
                items=refs[i:i+8]
                pts=[]
                for ix,r in enumerate(items):
                    assert all(str(v)==r[k]for k,v in prompts[i+ix].items())
                    pts.append([int(r[k])for k in ('src','x','y')])
                raw=request('/decode',scene=sc,method=method,points=pts)
                n=struct.unpack_from('<I',raw)[0]+4
                header=json.loads(raw[4:n])
                assert header['scene']==sc and header['method']==method and header['appearance']=='consensus'
                assert header['ms']>=0 and header['cpu_ms']>=0
                assert len(header['rows'])==len(items)
                requests+=1
                for q,r in zip(header['rows'],items):
                    assert q['seed']==int(r['seed']) and q['n']==int(r['n'])
                    assert q['sha256']==r['sha256'],(sc,method,r['idx'],r['click'])
                    assert q['vertices'][1]==44*q['n']
                    assert {k:v[1]for k,v in q['masks'].items()}==sized
                    for start,size in [q['vertices'],*q['masks'].values()]:
                        assert 0<=start<=start+size<=len(raw)-n
                    rows+=1
            print('HTTP',sc,method,len(refs),flush=True)
        sample=next(t for t in prompts if t['idx']==(7 if sc=='truck' else 0) and t['direction']=='A' and t['click']==0)
        x,y,v,key=(sample[k]for k in ('x','y','src','seed'))
        export=request('/export',scene=sc,method='observed',points=[[v,x,y]])
        data,lines=vertices(sc,'shared','relief')
        apply(sc,data,folder=APPEARANCE)
        assert digest(data)==updates[sc]['consensus']['after']
        ids=Decoder(sc).clicks([key],method='observed')[0]
        assert export==ply_bytes(data,lines,ids),sc
        logs.append(dict(scene=sc,queries=len(prompts),methods=len(METHODS),verified=len(prompts)*len(METHODS),
                         export_camera=v,x=x,y=y,n=len(ids),ply=hashlib.sha256(export).hexdigest()))
        del data,lines,ids,export
        print('PLY',sc,len(prompts),logs[-1]['n'],flush=True)
    assert rows==402*len(METHODS)
    file=HERE/'live/checks/http.csv'
    with file.open('w',encoding='utf-8-sig',newline='')as stream:
        w=csv.DictWriter(stream,list(logs[0]));w.writeheader();w.writerows(logs)
    print('OK',requests,'batches',rows,'matching 3-D ID hashes,',len(logs),'consensus PLYs')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8756)
    main(p.parse_args().port)
