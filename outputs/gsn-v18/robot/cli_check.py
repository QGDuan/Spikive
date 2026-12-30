"""Exercise the headless JSON bridge without any reference reading before each query."""
from pathlib import Path
import json,subprocess,hashlib
import numpy as np
here=Path(__file__).resolve().parent
camera=json.loads((here/'../ray/cameras9.json').read_text())['scan97'][0]
pixel=dict(x=462,y=369)
commands=[dict(request=0,view=23,**pixel),
          dict(request=1,R=camera['R'],K=camera['K'],T=camera['T'],**pixel),
          dict(request=2,origin=[.5364735,.573556,-1.07991843],direction=[-.04849362,.02938348,.9983912],up=[0,-1,0],fx=1627.72,fy=1627.72),
          dict(request=3,origin=[0,0,0],direction=[0,0,0],up=[0,-1,0],fx=500,fy=500),
          dict(request=4,view=23,x=-1,y=3),dict(request=5,view=23,**pixel),
          dict(request=6,origin=[0,0,1000],direction=[0,0,1],up=[0,-1,0],fx=600,fy=600)]
for flag in ([],['--static']):
    data=''.join(json.dumps(q)+'\n'for q in commands)
    p=subprocess.run(['node',here/'serve.cjs','scan97','sam1','source','--arrays',*flag],input=data,text=True,capture_output=True,check=True)
    records=[json.loads(s)for s in p.stdout.splitlines()]
    assert [q['request']for q in records]==list(range(len(commands)))
    assert [q['ok']for q in records]==[True,True,True,False,False,True,False]
    assert records[6]['reason']=='miss' and records[6]['scores']is None and not records[6]['ids']
    assert records[0]['ids']==records[1]['ids']==records[5]['ids']
    assert records[0]['scores']==records[1]['scores']==records[5]['scores']
    base=json.loads((here/'traces/scan97_sam1_source.json').read_bytes())['rows'][0]
    assert hashlib.sha256(np.asarray(records[0]['ids'],dtype='<i4')).hexdigest()==base['id']
    assert hashlib.sha256(np.asarray(records[0]['scores'],dtype='<f8')).hexdigest()==base['score']
    assert len(records[0]['scores'])==159
    print('CLI OK',flag,records[0]['n'],records[0]['category']['zh'],records[2]['n'],records[2]['category']['zh'])
