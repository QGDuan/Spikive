from pathlib import Path
import tempfile,sys
src=Path(__file__).with_name('edge14.py').read_text()
exec(src.replace('exec(r.replace(\'env=dict(vars(renderer))\',content))','exec(r.replace("env=dict(vars(renderer))",content).split("run(sys.argv[1:])")[0])'))
tags=sys.argv[1:]
from collections import defaultdict
S=ev._runtime()
torch.cuda.set_per_process_memory_fraction(.08)
import cv2,statistics
for scene in ('scan97','scan24'):
 with torch.no_grad(),tempfile.TemporaryDirectory() as d:
    rows,pf=score(scene,S,tags,Path(d))
 for tag in tags:
    def m(t,k):return round(100*statistics.mean(x[k] for x in rows if x['teacher']==t and x['method']==tag),2)
    print(scene,tag,*['%s/%s'%(m(t,'iou'),m(t,'biou')) for t in T],flush=True)
