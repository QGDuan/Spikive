"""V8 score invariants shared by projection and CPU-only paired statistics."""
from __future__ import annotations
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

HOME=Path(__file__).resolve().parents[1]
V6=HOME.parent/'gsn-joint'
V7=HOME.parent/'gsn-features'
if str(V6/'code') not in sys.path:sys.path.insert(0,str(V6/'code'))
import eval6
import table6
SCENES=eval6.SCENES
REFS={'observed':V6/'eval','sam1_full':V7/'eval/first','sam2_full':V7/'eval/sam2',
      'dinov3_full':V7/'eval/first','sam1_full_fit':V7/'eval/refit',
      'sam2_full_fit':V7/'eval/refit','dinov3_full_fit':V7/'eval/dual',
      'radio_full':V7/'eval/radio','radio_full_fit':V7/'eval/dual'}
TMP=Path('/dev/shm/gsn8/score')
PRED=TMP.parent/'pred'
FIXED=(*eval6.KEYS,'arm','name','size','env','view','source','gt_px','coverage')
VERSION=1


def require(cond,text):
    if not cond:raise ValueError(text)


def check_tag(tag):
    require(bool(re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]*',tag)) and
            tag not in (*REFS,'gt','negative','file','allow_pickle'),f'reserved or invalid method: {tag}')


def check_root(root):
    root=Path(root).resolve()
    require(root==HOME or str(root).startswith(str(TMP)),'test destinations must be under /dev/shm/gsn8/score*')
    return root


@contextmanager
def lock(root=HOME):
    folder=TMP if root==HOME else root
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'score8.lock').open('a') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX)
        yield


def digest(p):
    with p.open('rb')as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
        return h.hexdigest()


def save_csv(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


def save_json(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)


def key(r):
    return r['scene'],r['direction'],int(r['idx']),int(r['click']),int(r['src']),int(r['view'])


def maskkey(r):
    return f"{r['scene']}_{r['idx']}_{r['view']}.npz"


@lru_cache(None)
def reference(sc):
    rows=[r for r in eval6.read_csv(REFS['observed']/f'{sc}.csv')if r['method']=='observed']
    d={key(r):r for r in rows}
    require(len(d)==len(rows)>0,f'duplicate V6 projections: {sc}')
    query=[{k:str(q[k])for k in eval6.KEYS}for q in eval6.tasks(sc)]
    source=[{k:r[k]for k in eval6.KEYS}for r in rows if r['source']=='True']
    require(query==source,f'V6 prompts or ray seeds changed: {sc}')
    return d


@lru_cache(None)
def masks(sc):
    return {maskkey(r):k for k,r in reference(sc).items()if r['direction']=='A' and r['click']=='0'}


@lru_cache(None)
def protocol(sc):
    # The raw V5 checkpoint is validated by eval6 on projection. A cached score
    # is bound to the same metadata, prompts, reference metrics, GT and code.
    h=hashlib.sha256()
    paths=[V6/'code/eval6.py',V6/f'eval/{sc}.csv',
           eval6.BASE/'metrics/archive_replay_relief.csv',
           eval6.BASE/f'models/graph_relief_{sc}.json',
           HOME.parent/'gsn-adaptive/code/eval_extended.py',
           HOME.parent/'gsn-rbf-pulse/code/score_rbf.py',
           HOME.parent/'gsn-interactive/code/common.py']
    for p in paths:h.update(p.read_bytes())
    for name in masks(sc):h.update((V6/'eval/masks'/name).read_bytes())
    return h.hexdigest()


def check_rows(sc,tag,rows):
    ref=reference(sc)
    data={key(r):r for r in rows}
    require(len(rows)==len(data) and data.keys()==ref.keys(),f'{tag}/{sc}: projection keys differ')
    by_click={}
    for k,r in data.items():
        require(r['method']==tag and all(ref[k][f]==str(r[f])for f in FIXED),
                f'{tag}/{k}: changed prompt, seed, target or evaluation geometry')
        info=(int(r['n']),int(r['hash']))
        require(info==by_click.setdefault(k[:-1],info),f'{tag}/{k}: 3D selection changed between views')
        px,gt,fp,fn=[int(r[z])for z in ('px','gt_px','fp','fn')]
        hit=gt-fn
        require(min(fp,fn,hit)>=0 and hit==px-fp and gt>0,f'{tag}/{k}: bad pixels')
        expected=(hit/(gt+fp),hit/max(1,px),hit/gt)
        require(all(math.isclose(float(r[j]),q,abs_tol=1e-12,rel_tol=1e-12)
                    for j,q in zip(('iou','precision','recall'),expected)),f'{tag}/{k}: inconsistent score')
        require((r['bleed']=='')==(r['size']!='dtu'),f'{tag}/{k}: missing DTU bleed')
    return {k:data[k]for k in ref}


def check_mask(sc,name,tag,row,z):
    expected={'gt',tag}
    if row['size']=='dtu':expected.add('negative')
    require(expected<=set(z),f'{tag}/{name}: missing masks')
    gt,pred=z['gt'],z[tag]
    require(gt.shape==pred.shape and gt.dtype==pred.dtype==np.bool_,f'{tag}/{name}: type or shape mismatch')
    with np.load(V6/'eval/masks'/name,allow_pickle=False)as ref:
        for field in expected-{tag}:
            require(np.array_equal(z[field],ref[field]),f'{tag}/{name}: changed {field}')
    require(int(pred.sum())==int(row['px']) and int((pred & gt).sum())==int(row['gt_px'])-int(row['fn']),
            f'{tag}/{name}: mask and scores disagree')
    if 'negative'in expected:
        require(int((pred&z['negative']).sum())==int(row['bleed']),f'{tag}/{name}: neighbor error mismatch')


def receipt(dest,sc):
    return dest/'.score8'/f'{sc}.json'


def valid(dest,sc,pred=None):
    """Only complete receipts count; a partial prior run is never a cache hit."""
    try:
        a=json.loads(receipt(dest,sc).read_text())
        if a['version']!=VERSION or a['tag']!=dest.name or a['scene']!=sc or a['protocol']!=protocol(sc):return False
        if pred is not None and a['prediction']!=digest(pred):return False
        if a['csv']!=digest(dest/f'{sc}.csv'):return False
        if set(a['masks'])!=set(masks(sc)):return False
        return all(a['masks'][name]==digest(dest/'masks'/name)for name in masks(sc))
    except (OSError,KeyError,ValueError,TypeError):
        return False
