"""Lightweight conditional readout of a pair of pulse sets.

NumPy and a frozen 4-input linear neuron are sufficient at inference. The
scene name only selects weights that *excluded* this physical environment.
No camera, identity, target size, label or prompt coordinate is a feature.
"""
from pathlib import Path
import math, json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
METRICS=ROOT/'metrics'
MODEL=METRICS/'route5_weights.json'
FEATURES=('log_count_ratio','inverse_sqrt_count_delta','trust_gap_local','trust_gap_relay')

def physical(sc):
    return 'room' if sc=='lounge' else sc

class Evidence:
    """Dimensionless count and confidence comparisons from matched candidates.

    trust is the byte-quantized TP/(union+2) on random held-out *training*
    anchors of the RBF-SH surrogate, computed before any evaluation query.
    """
    def __init__(self,d):
        n=self.n=int(d.n)
        if d.trust.shape!=(n,) or d.trust.dtype != np.uint8:
            raise ValueError('expected one quantized training confidence per Gaussian')
        self.trust=d.trust
    def features(self,seed,local_ids,relay_ids):
        l,r=len(local_ids),len(relay_ids)
        if not 0<=seed<self.n or l<1 or r<1:
            raise ValueError('missing click or empty candidate')
        if local_ids[0]!=seed or relay_ids[0]!=seed:
            raise ValueError('each candidate must start with the selected neuron')
        t=int(self.trust[seed])
        return np.array([math.log1p(l)-math.log1p(r),1/math.sqrt(l)-1/math.sqrt(r),
             (t-int(self.trust[local_ids].sum())/l)/255.,
             (t-int(self.trust[relay_ids].sum())/r)/255.],dtype='f8')

class SharedRouter(Evidence):
    """One linear gate. No scene argument or environment lookup."""
    def __init__(self,d,path=METRICS/"shared5_weights.json"):
        super().__init__(d)
        z=json.loads(Path(path).read_text())
        self.w=np.asarray(z["W"],dtype="f8")
        self.b=float(z["B"])
        if z["features"]!=list(FEATURES) or self.w.shape!=(len(FEATURES),) or not np.isfinite(self.w).all() or not math.isfinite(self.b):
            raise ValueError("invalid shared gate")
    def margin(self,seed,local_ids,relay_ids):
        return float(self.features(seed,local_ids,relay_ids)@self.w+self.b)
    def choose(self,seed,local_ids,relay_ids):
        return seed!=-1 and self.margin(seed,local_ids,relay_ids)>0

class Router(Evidence):
    def __init__(self,sc,d,path=MODEL):
        super().__init__(d)
        z=json.loads(Path(path).read_text())
        if z['features']!=list(FEATURES):raise ValueError('wrong feature version')
        self.excluded=physical(sc)
        m=z['folds'][self.excluded]
        if self.excluded in m['trained_on']:raise ValueError('held-out scene leakage')
        self.w=np.asarray(m['W'],dtype=float)
        self.b=float(m['B'])
        if self.w.shape!=(len(FEATURES),) or not np.isfinite(self.w).all() or not math.isfinite(self.b):
            raise ValueError('invalid gate')
    def margin(self,seed,local_ids,relay_ids):
        return float(self.features(seed,local_ids,relay_ids)@self.w+self.b)
    def choose(self,seed,local_ids,relay_ids):
        if seed==-1:return False
        return self.margin(seed,local_ids,relay_ids)>0
