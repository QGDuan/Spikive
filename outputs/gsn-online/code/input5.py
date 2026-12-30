"""Diverse training keyframes for FHGS. No labels, masks, click data or new RNG state.

Use install(tr, scene) after make_trainer(). Old registered poses are held fixed.
An exposure group contributes one base draw, irrespective of virtual projections.
"""
from collections import Counter
from pathlib import Path
import random
import numpy as np
from PIL import Image
from input5_geometry import M, workspace, buffers, group_map, stem


def observation(d,i):
    return slice(int(d['ptr'][i]),int(d['ptr'][i+1]))


def load(sc):
    with np.load(M/f'input5_{sc}.npz',allow_pickle=False) as db:
        return {k:db[k] for k in db.files}


def sharpness(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert('L'),dtype='f4')
    center = a[1:-1,1:-1]
    lap = a[1:-1,:-2]+a[1:-1,2:]+a[:-2,1:-1]+a[2:,1:-1]-4*center
    diff = np.diff(a,axis=1).var()+np.diff(a,axis=0).var()
    return float(lap.var()),float(lap.var()/max(diff,1.e-8)),a.shape[::-1]


def grid_indices(uv, dim):
    q = np.clip(np.floor(uv/np.asarray(dim)*[12,8]).astype('i4'),0,[11,7])
    return q[:,0]+12*q[:,1]


def keyframe_scores(d, folder):
    """Score training photos. Concavity prevents one textured tile taking all weight."""
    n = len(d['names'])
    records = []
    seen = np.zeros((n,len(d['pids'])),bool)
    pix = {p.stem:p for p in Path(folder).iterdir() if p.is_file()}
    ids = np.argsort(d['pids'])
    ordered = d['pids'][ids]
    for i,name in enumerate(d['names']):
        lap,sharp,dim = sharpness(pix[name])
        if tuple(dim)!=tuple(d['dim'][i]):
            raise ValueError((name,'calibration size disagrees with image'))
        s = observation(d,i)
        obs = d['track'][s]
        if len(obs):
            seen[i,ids[np.searchsorted(ordered,obs)]]=True
        cells = grid_indices(d['uv'][s],dim)
        strength = d['w'][s]/d['times'][s]
        info = np.bincount(cells,weights=strength,minlength=96)
        occ = np.bincount(cells,minlength=96).reshape(8,12)>0
        records.append(dict(name=str(name),exposure=str(d['exposure'][i]),
            lap_var=lap,sharp=sharp,information=float(np.sqrt(info).sum()),
            grid_coverage=float(occ.mean()) if len(obs) else None,
            grid_upper=float(occ[:4].mean()) if len(obs) else None,
            grid_lower=float(occ[4:].mean()) if len(obs) else None))
    # Information is a sum of square roots over a grid. Squaring gives a
    # mass-like score, then modulate by normalized high-frequency energy.
    x = np.array([r['information'] for r in records])
    y = np.array([r['sharp'] for r in records])
    if not x.any():
        x[:] = 1.
    if not y.any():
        y[:] = 1.
    proposal = (x*y)**2
    proposal /= max(proposal.mean(),1.e-12)
    for r,v in zip(records,proposal):
        r['proposal'] = float(v)
    a = seen.astype('f4')
    a /= np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-8)
    overlap = a@a.T
    C = d['centers']
    gap = np.linalg.norm(C[:,None]-C[None,:],axis=2)
    nn = np.where(gap>0,gap,np.inf).min(axis=1)
    step = float(np.median(nn[np.isfinite(nn)])) if np.isfinite(nn).any() else 1.
    similarity = overlap*np.exp(-.5*(gap/step)**2)
    return records,similarity.clip(0.,1.)


class KeyframeSampler:
    """A complete random permutation plus a diverse weighted subset per epoch."""
    def __init__(self, manager, records, similarity, seed=24, mode='keyframes', interval=100):
        if mode not in ('keyframes','uniform'):
            raise ValueError(mode)
        self.mode = mode
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.interval = int(interval)
        if self.interval<=0:
            raise ValueError('invalid densification interval')
        self.manager = manager
        self.records = records
        self.groups = sorted(set(r['exposure'] for r in records))
        self.members = [[i for i,r in enumerate(records) if r['exposure']==g] for g in self.groups]
        self.by_name = {stem(c.image_name):int(c.uid) for c in manager.ready_cameras('train')}
        if not self.groups or any(r['name'] not in self.by_name for r in records):
            raise ValueError('missing cameras')
        self.weights = np.array([max(records[k]['proposal'] for k in m) for m in self.members])
        self.sim = np.array([[similarity[np.ix_(a,b)].max() for b in self.members] for a in self.members])
        self.ng = len(self.groups)
        self.nextra = self.ng//3 if mode=='keyframes' else 0
        self._plan = []
        self._pos = self.epochs_completed = self.steps = 0
        self.draws = Counter()
        self.last = None

    def _rebuild(self):
        if self._plan:
            self.epochs_completed += 1
        base = list(range(self.ng))
        self.rng.shuffle(base)
        if len(base)>1 and base[0]==self.last:
            base[0],base[-1] = base[-1],base[0]
        available = np.ones(self.ng,dtype=bool)
        novelty = np.ones(self.ng)
        extra = []
        for k in range(self.nextra):
            p = self.weights*novelty*available
            if not k and self.ng>1:
                p[base[-1]]=0
            if p.sum()<=0:
                p = available.astype(float)
                if not k and self.ng>1:
                    p[base[-1]]=0
            idx = self.rng.choices(range(self.ng),weights=p.tolist(),k=1)[0]
            extra.append(idx)
            novelty = np.minimum(novelty,1-self.sim[idx])
            available[idx] = False
        self._plan = base+extra
        self._pos = 0

    def _uid(self,group,step):
        members = self.members[group]
        # At most one virtual projection per exposure in each growth interval.
        k = members[(step//self.interval + group)%len(members)]
        return self.by_name[self.records[k]['name']]

    def next_camera(self):
        if self._pos>=len(self._plan):
            self._rebuild()
        self.last = self._plan[self._pos]
        cam = self.manager.get_camera(self._uid(self.last,self.steps))
        self._pos += 1
        self.steps += 1
        self.draws[stem(cam.image_name)] += 1
        return cam

    @property
    def remaining(self):
        return len(self._plan)-self._pos

    @property
    def plan(self):
        return tuple(self._uid(g,self.steps-self._pos+i) for i,g in enumerate(self._plan))

    def summary(self):
        return dict(kind=self.mode, seed=self.seed, exposures=self.ng, projections=len(self.records),
                    extra_per_epoch=self.nextra, steps=self.steps, counts=dict(self.draws),
                    exposure_ids={r['name']:r['exposure'] for r in self.records})


def install(tr, sc, mode='keyframes', *, exposure_ids=None, withheld=(), seed=None):
    """Replace only the existing training camera sampler. Held-out IDs are stems.

    Exposure metadata maps each stem to a physical exposure or synchronized
    capture ID. For stereo use only the intended appearance stream as ready
    cameras, holding all same-time siblings out together when splitting.
    """
    names = sorted(stem(c.image_name) for c in tr.cameras.ready_cameras('train'))
    kept = group_map(names,exposure_ids,withheld)
    if not exposure_ids and not withheld:
        d = load(sc)
        if sorted(d['names'].tolist())!=names:
            d = buffers(sc,names)
    else:
        d = buffers(sc,names,exposure_ids,withheld)
    if not kept or set(kept)!=set(d['names'].tolist()):
        raise ValueError('incorrect training groups')
    rec,sim = keyframe_scores(d,workspace(sc)/'images_undistorted')
    if seed is None:
        seed = getattr(tr.camera_sampler,'seed',None)
    sampler = KeyframeSampler(tr.cameras,rec,sim,24 if seed is None else seed,
                               mode,tr.densification.densification_interval)
    tr.camera_sampler = sampler
    return sampler
