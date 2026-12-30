"""Numpy-only appearance delta for V5 relief (shared calibrated DC), same PLY order."""
from pathlib import Path
import hashlib
import numpy as np
BASE=Path(__file__).resolve().parents[1]/'render/consensus'
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
def apply(sc,points,folder=BASE):
    """Apply DC and first-order SH in place. All other PLY attributes are bit-identical."""
    if not(isinstance(points,np.ndarray) and points.ndim==2 and points.shape[1]==110 and points.dtype=='<f4' and points.flags.writeable):
        raise ValueError('need writable 110-field float32 V5 points')
    with np.load(Path(folder)/(sc+'.npz'),allow_pickle=False)as m:
        if str(m['scene'])!=sc or digest(points)!=str(m['original']):
            raise ValueError('expected unmodified V5 relief shared-calibration PLY')
        delta=m['delta'].astype('f4')
        if delta.shape!=(len(points),4,3) or not np.isfinite(delta).all() or digest(m['delta'])!=str(m['checksum']):
            raise ValueError('invalid appearance')
    points[:,6:9]+=delta[:,0]
    for c in range(3):points[:,9+c*15:12+c*15]+=delta[:,1:,c]
    return points
