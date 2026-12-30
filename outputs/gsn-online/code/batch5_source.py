"""Read only the V5 CPU graph and optional ray maps, with a ZIP fallback."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,tempfile,zipfile
from pulse5 import Pulse5
from stage5 import OUT,SCENES,TMP,path_for,pref,post,root
from temporal import Temporal

def _layouts(sc):
    return [f'net/models/{sc}_{k}.bin' for k in ('rbf','relay','stats','trust')]+[
            'net/metrics/gates.json',f'net/tokens/{sc}.bin']

@contextmanager
def graph_files(arm,sc,*,archive=False,picks_only=False,shared=False):
    if sc not in SCENES or not arm.replace('_','').isalnum():
        raise ValueError('invalid experiment or scene')
    files=[] if picks_only else _layouts(sc)
    if shared and not picks_only:files=[f for f in files if not f.endswith(('gates.json','_stats.bin'))]
    if not archive and (root(arm,sc)/'training.json').is_file():
        path=path_for(arm,sc)
        if all((path/k).is_file()for k in files) and (not picks_only or list((path/'obs').glob('pick*.npz'))):
            yield path
            return
    # Read a fixed allowlist into an ephemeral directory. Never extract PLY
    # columns, never materialize the much larger training contact arrays.
    checkpoint=OUT/'checkpoints'/arm/f'{sc}.zip'
    TMP.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(checkpoint)as z,tempfile.TemporaryDirectory(prefix='batch5-',dir=TMP)as temp:
        checks=json.loads(z.read('sha256.json'))
        def read(k):
            data=z.read(k)
            if hashlib.sha256(data).hexdigest()!=checks[k]:
                raise ValueError(f'checkpoint mismatch {k}')
            return data
        success=json.loads(read('success.json'))
        if success['online']['scene']!=sc or success['online']['sha256']!=hashlib.sha256(
               (OUT/'models'/f'{pref(arm)}{sc}.bin').read_bytes()).hexdigest():
            raise ValueError('online weights do not correspond to checkpoint')
        step=int(json.loads(read('training.json'))['checkpoints'][0])
        index=f'samples/{step}/'
        if picks_only:
            for k in checks:
                if k.startswith(index+'obs/pick') and k.endswith('.npz') and k[len(index+'obs/pick'):-4].isdecimal():
                    files.append(k[len(index):])
        path=Path(temp)
        for f in files:
            k=index+('tokens.bin' if f==f'net/tokens/{sc}.bin' else f)
            dst=path/f
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(read(k))
        yield path

class TrainingGraph:
    """V5-only runtime. No legacy decoder, fold selection or per-scene gate files."""
    def __init__(self,base,sc):
        import numpy as np
        from temporal import _graph,_table
        self.graph=_graph(base/f"models/{sc}_rbf.bin")
        self.remote=_graph(base/f"models/{sc}_relay.bin")
        self.trust=np.fromfile(base/f"models/{sc}_trust.bin","u1")
        self.n=int(self.graph[0])
        if self.n!=self.remote[0] or self.trust.shape!=(self.n,):raise ValueError("misaligned graphs")
        self.buf=_table(base/f"tokens/{sc}.bin",self.n)
        self.stats=None

def load_pulse(arm,sc,*,archive=False,gate="fold"):
    """Keep the compact graph in RAM, then release temporary archive files."""
    simple=gate in ('teacher','shared')
    with graph_files(arm,sc,archive=archive,shared=simple)as path:
        d=TrainingGraph(path/'net',sc) if simple else Temporal(sc,path/'net',post(arm,sc))
        return Pulse5(arm,sc,d,gate=gate)
