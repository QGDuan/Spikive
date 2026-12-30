"""Common paths and immutable inputs. No legacy weights are used as training inputs."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import hashlib, json, os, sys, time
import numpy as np

C = Path(__file__).resolve().parents[1]
O = C.parent
D = Path(os.environ.get('SPIKIVE_DATA', (_sp_data)))
E, J = D/'spikive-0', D/C.name
N, S = O/'spikive-0', O/'gsn-v01-direct-release/ray'
PLAN = O/'spikive-v33m/labels/plan.json'

def read(p):
    return json.loads(Path(p).read_bytes())

def save(p, x):
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=1, allow_nan=False))
    t.replace(p)

def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else np.ascontiguousarray(x)).hexdigest()

def root(s):
    return D/('gsn-v35/fit' if s.startswith('d_') else 'gsn-v34/full14')

def train_dir(s):
    return E/'training'/s

scenes = sorted(read(PLAN)['scenes']) if PLAN.is_file() else []

def protect():
    permitted = {PLAN}
    for s, cameras in read(PLAN)['scenes'].items():
        permitted.update(train_dir(s)/k for k in ('xyz.f32', 'f.f32', 'adj.u32'))
        permitted.add(E/f'with-mask/{s}/target.npz')
        permitted.add(root(s)/f'eval/rays/{s}.npz')
        permitted.update(root(s)/f"stim/sam2/{s}/{v['view']}.npz" for v in cameras if v['allow'])
    def check(kind, args):
        if kind != 'open' or not isinstance(args[0], str):
            return
        p = Path(os.path.abspath(args[0]))
        if (D in p.parents or O in p.parents) and p not in permitted:
            if J/'work' in p.parents or C/'code' in p.parents:
                return
            if (J/'model' in p.parents or C/'fit' in p.parents) and args[2] & os.O_WRONLY:
                return
            raise PermissionError(str(p))
    sys.addaudithook(check)

def raw(s):
    a = {k: np.fromfile(train_dir(s)/f'{k}.{t}', t[0]+'4').reshape(-1, d)
         for k,t,d in [('f','f32',32), ('xyz','f32',3), ('adj','u32',12)]}
    assert len(set(map(len,a.values()))) == 1 and a['adj'].max() < len(a['f'])
    return a

def labels(s):
    """Only project a prompt to an actually visible Gaussian in its own pixel.
    The winning Gaussian is determined by optical contribution, never the mask.
    """
    with np.load(E/f'with-mask/{s}/target.npz') as z:
        physical = {k:z[k] for k in ('seeds','den','yes')}
    with np.load(root(s)/f'eval/rays/{s}.npz') as z:
        peaks, xy, vv = z['peak'], z['xy'], z['views']
    grid, ids = [], []
    for j,c in enumerate(read(PLAN)['scenes'][s]):
        if not c['allow']:
            continue
        v, (W,H) = c['view'], c['size']
        assert vv[j] == v
        with np.load(root(s)/f'stim/sam2/{s}/{v}.npz') as z:
            assert str(z['rgb']) == c['rgb'] and z['shape'].tolist()==[H,W]
            bits, w, xyq = z['signal'], int(z['w']), z['xy'].astype(np.int32)
        h, stride = bits.shape[1:]
        good = np.flatnonzero(peaks[j] > 0).astype(np.int32)
        x,y = xy[j,good].astype(np.int32).T
        u, r = (2*x+1)*w//(2*W), (2*y+1)*h//(2*H)
        idx = r*stride*8+u
        assert min(idx)>=0 and max(idx)<h*stride*8
        peak = np.zeros(h*stride*8, np.float32)
        np.maximum.at(peak,idx,peaks[j,good])
        win = peak[idx] == peaks[j,good]
        seed = np.full(len(peak),len(peaks[j]),np.int32)
        np.minimum.at(seed,idx[win],good[win])
        q = seed[np.minimum(h-1,xyq[:,1])*stride*8+np.minimum(w-1,xyq[:,0])]
        ok = q < len(peaks[j])
        if ok.any():
            grid.append((q[ok],good,idx,bits[ok].reshape(ok.sum(),-1)))
            ids.append((v, int(ok.sum()), sha(q[ok]), sha(bits)))
    return physical, grid, ids
