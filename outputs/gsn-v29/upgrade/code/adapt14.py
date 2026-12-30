"""Port the unmodified historical equations. Only rebind local inputs, scenes and view counts."""
from pathlib import Path
import json,hashlib
U=Path(__file__).resolve().parents[1];Z=U.parent
B=U/'w14';D=B/'recipe';D.mkdir(exist_ok=True)
m=json.loads((Z/'extended/metrics/maps.json').read_bytes())
plan={s:dict(train=c['train'],test=c['held'],files={str(v):f'{v}.png'for v in c['train']})for s,c in m.items()}
(B/'plan.json').write_text(json.dumps(plan,indent=1)+'\n')
for k in ['stim','stim3']:
    if not (B/k).exists():(B/k).symlink_to('../'+k)
for k in ['link24','hlarge','hsmall','hwide','hmid','heat24']:
    (B/'learn').mkdir(exist_ok=True)
    if not (B/'learn'/k).is_symlink():(B/'learn'/k).symlink_to('../../heat/'+k)
records={}
for name in ['spatial12','groups12','fit12','ensembles12','syn12','fusion12','calibrate12','release_fit12']:
    version=14 if name in ['spatial12','groups12','fit12','ensembles12']else 12
    source=Z.parent/f'gsn-v{version}/code/{name}.py'
    code=source.read_text()
    # No production main loops or old hard-wired experiment directories.
    code=code.split("if __name__")[0]
    code=code.replace('from input5_geometry import workspace',"def workspace(sc):return Z/'rgb'/sc")
    code=code.replace("R=Path(os.environ['R12'])","R=Z").replace("Z.parent/'gsn-features/plan.json'","Z/'plan.json'")
    code=code.replace("Path('/dev/shm/gsn12/self12')","R/'learn'").replace('from sparse12 import sparse','')
    if name=='syn12':code=code.replace('range(15)',"range(len(plan[sc]['train']))")
    dest=D/source.name;dest.write_text(code)
    records[name]=dict(file=str(source),source=hashlib.sha256(source.read_bytes()).hexdigest(),actual=hashlib.sha256(dest.read_bytes()).hexdigest())
(B/'metrics/recipe.json').write_text(json.dumps(records,indent=1)+'\n')
