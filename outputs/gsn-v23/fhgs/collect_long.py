"""Check exported files against their atomic training snapshots before releasing the transient binary."""
from short23 import collect
from archive23 import R,J
from pathlib import Path
import torch,json,time,sys
def collect_long(scene,phase):
    assert phase in ('Frozen15','Frozen30') and scene in ('scan97','horse')
    end=15000 if phase=='Frozen15'else 30000
    p=R/'tmp'/(scene+'_sam1.pth')
    meta=torch.load(p,map_location='cpu',weights_only=True)
    assert meta['last']>=end
    ref=meta['meta']['exports'][phase]
    collect(scene,'sam1',phase)
    stored=json.loads((J/'models'/phase/(scene+'_sam1.json')).read_text())['export']
    assert ref==stored
    print(scene,phase,stored['ply_sha'],'verified, transient released')
if __name__=='__main__':
    phase=sys.argv[1]
    for scene in sys.argv[2:]or['horse','scan97']:collect_long(scene,phase)

