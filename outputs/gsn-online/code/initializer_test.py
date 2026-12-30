from stage5 import OUT,TMP
from pathlib import Path
import os,json,tempfile,subprocess,sys,hashlib,zipfile
from holdout5 import held
from input5_geometry import workspace
import numpy as np
with tempfile.TemporaryDirectory(dir=TMP) as tmp:
    root=Path(tmp);env=dict(os.environ);env.pop('PYTHONPATH',None)
    with zipfile.ZipFile(OUT/'FHGS-online-addon.zip')as sdk:sdk.extractall(root)
    for sc in held:
        for u in (True,False):
            pre='U'if u else 'M';m=OUT/f'models/holdout_{pre}_{sc}.json'
            if not m.is_file():continue
            actual=root/(sc+pre)
            (root/'data.json').write_text(json.dumps(dict(workspace=str(workspace(sc)),grids='teachers',
                withheld=[f'{v:04d}' for v in held[sc]])))
            args=[sys.executable,'-m','fhgs_online.initialize','data.json','--project',str(OUT.parents[1]/'work/interactive/corrected'),'--threads','4','--out',str(actual)]
            if u:args+=['--uniform']
            subprocess.run(args,env=env,cwd=root,check=True)
            h=hashlib.sha256((actual/'points3d_with_features.ply').read_bytes()).hexdigest()
            assert h==json.loads(m.read_text())['inputs']['init_sha']
            print('exact',sc,pre,h,flush=True)
