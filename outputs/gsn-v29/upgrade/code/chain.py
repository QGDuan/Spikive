"""Recover achieved iterations, training cameras and parents from archives, never from run names."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import csv,hashlib,zipfile,json
import numpy as np
U=Path(__file__).resolve().parents[1];Z=U.parent;O=Z.parent
def js(p):return json.loads(p.read_bytes())
a={};cameras=js(O/'gsn-v23/objects/cameras.json')
for s,c in cameras.items():
    with zipfile.ZipFile(O/f'gsn-online/checkpoints/relief/{s}.zip')as z:
        r=json.loads(z.read('success.json'));it=r['checkpoints'][-1];assert f'samples/{it}/DONE'in z.namelist()and r['start']==0
    g=js(O/f'gsn-split/render/models/{s}/rgb.json')
    h,w=[js(O/f'gsn-v10/render/models/{s}/{k}.json')for k in ('warm','sam2')]
    assert h['parent_sha']==g['ply_sha256'] and w['parent_sha']==h['ply_sha']
    assert r['n']==g['n']==h['n']==w['n']
    assert h['held']==w['held']==g['held']and len(w['train'])==g['train'] and h['train']==w['train']
    assert set(w['train']).isdisjoint(w['held']) and set(w['train']+w['held'])==set(t['view']for t in c)
    src=O/f'gsn-v14/ply/{s}/sam2.ply'
    assert src.samefile(O/f'gsn-v10/ply/{s}/sam2.ply')
    assert js(src.with_suffix('.json'))['ply_sha']==hashlib.sha256(src.read_bytes()).hexdigest()
    q=js(O/f'gsn-v10/render/models/{s}/reliability.json')
    a[s]=dict(n=g['n'],path='W14',principal=[it,g['steps'],h['steps'],w['steps']],semantic_steps=w['semantic_steps'],
         train=w['train'],held=w['held'],auxiliary_crossfit=q['steps'],geometry=js(src.with_suffix('.json'))['ply_sha'])
for s,c in js(Z/'extended/metrics/maps.json').items():
    p=Path((_sp_data + '/gsn-v26/sam2'))/s[2:]
    q=js(p/'camera.json');meta=js(p/'sam2.json')
    assert q['train']==c['train']and q['held']==c['held']and meta['n']==c['points']
    a[s]=dict(n=c['points'],path='D26',principal=[q['steps']],train=q['train'],held=q['held'],geometry=meta['ply_sha'])
(U/'metrics/lineage.json').write_text(json.dumps(a,indent=1)+'\n')
for src in ('W14','D26'):
    x=[q for q in a.values() if q['path']==src];print(src,len(x),set(sum(q['principal'])for q in x),sum(len(q['train'])for q in x),sum(len(q['held'])for q in x))
