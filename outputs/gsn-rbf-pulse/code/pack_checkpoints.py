"""Offline checkpoint viewer. CPU only.

Run python code/pack_checkpoints.py again to include newly completed snapshots.
A ready model needs both net/ready and its result CSV. The package contains
only graph weights, relay data, original RGB photographs, true top-1 pick
maps, and labels/locations for sample clicks. No masks or cached answers.
"""
from argparse import ArgumentParser
from pathlib import Path
import base64
import csv
import hashlib
import json
import re
import shutil
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'checkpoints'
DATA = DEST/'data'
LONG = ROOT.parents[1]/'work/interactive/rbf/long'
INDEX = DEST/'catalog.js'
SCENES = ('room', 'scan97', 'truck')
KINDS = ('fixed', 'fixed_mass', 'fixed_low', 'repeat', 'repeat_mass')
TAGS = dict(zip(KINDS,('base','mass','low','repeat','repeatmass')))
VERSION = 1


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'))


def inventory():
    for scene in SCENES:
        for kind in KINDS:
            found = []
            for ready in (LONG/kind/scene/'samples').glob('*/net/ready'):
                folder = ready.parents[1]
                step = int(folder.name)
                scores = ROOT/'metrics'/f'long_{kind}_{scene}_{step}.csv'
                if not scores.exists():
                    continue
                with scores.open(encoding='utf-8-sig') as f:
                    seeds = [z for z in csv.DictReader(f)
                             if z['method']=='relay' and z['source']=='True']
                if not seeds:
                    continue
                info = json.loads((folder/'meta.json').read_text())
                if info['name']!=scene or info['iteration']!=step or info['version']!=kind:
                    raise ValueError(folder)
                found.append((step, folder, info, seeds))
            if not found:
                continue
            latest = max(a[0] for a in found)
            for step,folder,info,seeds in found:
                # Always prioritize directly comparable early/late checkpoints.
                top = step in (1500, latest, 8500)
                rank = (int(not top), SCENES.index(scene), step, KINDS.index(kind))
                yield rank, scene, kind, step, folder, info, seeds


def shuffled(a, width):
    """Lossless byte-plane shuffle improves compression of unsorted IDs."""
    return a.astype('<u4', copy=False).view('u1').reshape(-1,4)[:,:width].T.tobytes()


def encode(scene, folder, n, views):
    core = folder/'net/models'
    def raw(suffix):
        return (core/f'{scene}_{suffix}.bin').read_bytes()
    stats, trust = raw('stats'), raw('trust')
    if len(stats)!=8*n or len(trust)!=n:
        raise ValueError('invalid stats')
    body = bytearray(stats)
    body.extend(trust)
    counts = []
    for name in ('rbf', 'relay'):
        vec = np.frombuffer(raw(name), dtype='<u4')
        row, code = vec[2:n+3], vec[n+3:]
        assert vec[0]==n and vec[1]==row[-1]==len(code) and row[0]==0
        assert np.all((code>>12)<n) and np.all((code&4095)>0)
        degree = np.diff(row)
        assert degree.max()<65536
        body.extend(degree.astype('<u2').tobytes())
        body.extend(shuffled(code, 4))
        counts.append(len(code))
    for view in views:
        ids = np.load(folder/'obs'/f'pick{view["id"]}.npz')['ids']
        assert ids.shape==(view['h'],view['w']) and ids.min()>=-1 and ids.max()<n<1<<20
        body.extend(shuffled((ids.ravel()+1).astype('<u4'), 3))
    tokens = zlib.decompress((folder/'tokens.bin').read_bytes())
    assert int.from_bytes(tokens[:4],'little')==n
    body.extend(tokens)
    stream = zlib.compress(body, 5)
    return dict(counts=counts, raw=len(body), crc=zlib.crc32(body)), stream


def manifest():
    if not INDEX.exists():
        return {}
    return json.loads(INDEX.read_text().split('=',1)[1].strip().rstrip(';'))


def file_key(folder, scene, view_ids):
    paths = [folder/'tokens.bin', *(folder/'obs'/f'pick{i}.npz' for i in view_ids),
             *(folder/'net/models'/f'{scene}_{k}.bin' for k in ['trust','stats','rbf','relay'])]
    digest = hashlib.sha256(str(VERSION).encode())
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def pack(max_mib):
    DATA.mkdir(exist_ok=True, parents=True)
    previous = manifest().get('models', {})
    scenes, models = {}, {}
    used = 0
    for _,scene,kind,step,folder,info,seeds in sorted(inventory()):
        view_ids = info['eval_views']
        n = info['n']
        name = f"{scene}-{TAGS[kind]}-{step}"
        samples = [dict(id=int(z['idx']),name=z['name'],x=int(z['x']),y=int(z['y']))
                   for z in seeds if int(z['click'])==0]
        gates = json.loads((folder/'net/metrics/gates.json').read_text())['pulse']
        gate = gates.get(scene, gates['full'])
        if scene not in scenes:
            views = []
            for i in view_ids:
                h,w = np.load(folder/'obs'/f'pick{i}.npz')['ids'].shape
                photo = DATA/f'{scene}-{i}.png'
                shutil.copyfile(folder/'scene/images_undistorted'/f'{i:04d}.png', photo)
                used += photo.stat().st_size
                views.append(dict(id=i,w=w,h=h,img='data/'+photo.name))
            assert int(seeds[0]['view'])==view_ids[0]
            scenes[scene]=dict(views=views,samples=samples,gate=gate)
        current = scenes[scene]
        assert current['samples']==samples and current['gate']==gate
        assert [v['id'] for v in current['views']]==view_ids
        for view in current['views']:
            src=folder/'scene/images_undistorted'/f'{view["id"]:04d}.png'
            assert src.read_bytes()==(DEST/view['img']).read_bytes()
        key = file_key(folder, scene, view_ids)
        path = DATA/f'{name}.js'
        old = previous.get(name, {})
        if old.get('key')==key and path.exists() and path.stat().st_size==old['bytes']:
            meta = old
            source = None
        else:
            meta, stream = encode(scene, folder, n, current['views'])
            source = f'supplyCheckpoint("{name}","{base64.b64encode(stream).decode()}");\n'
            meta.update(scene=scene,kind=kind,step=step,n=n,bytes=len(source),key=key)
        if used + meta['bytes'] > max_mib*2**20:
            print('Skipped at size limit:', name)
            continue
        if source:
            path.write_text(source)
        used += meta['bytes']
        models[name] = meta
        print(name, n, round(meta['bytes']/2**20,2), 'MiB', flush=True)
    if not models:
        raise ValueError('No ready model')
    selected = {k:v for k,v in scenes.items() if any(m['scene']==k for m in models.values())}
    if 'room-base-1500' not in models or 'room-mass-1500' not in models:
        raise ValueError('The default Room pair is required')
    INDEX.write_text('const checkpoints='+compact(dict(scenes=selected, models=models))+';\n')
    for name in previous.keys()-models.keys():
        if re.fullmatch(r'(?:room|scan97|truck)-(?:mass|base)-[0-9]+',name):
            (DATA/f'{name}.js').unlink(missing_ok=True)
    for photo in DATA.glob('*.png'):
        if photo.stem.split('-')[0] in SCENES and photo.stem.split('-')[0] not in selected:
            photo.unlink()
    print('Packaged',len(models),'models and shared photos,',round(used/2**20,2),'MiB')


def digest(ids):
    h = 2166136261
    for i in ids:
        h=((h^int(i))*16777619)&0xffffffff
    return h


def reference():
    """Run external C++ oracles in the test process, never in the viewer."""
    import relay_engine as engine
    result = {}
    catalog = manifest()
    for _,sc,kind,step,folder,info,seeds in inventory():
        key = f"{sc}-{TAGS[kind]}-{step}"
        if key not in catalog['models']:
            continue
        engine.OUT=engine.LAB=folder/'net'
        net=engine.Relay(sc,*engine.TESTS['relay'])
        batch=[]
        for i in info['eval_views']:
            ids=np.load(folder/'obs'/f'pick{i}.npz')['ids']
            h,w=ids.shape
            trials=[(int(z['x']),int(z['y']),z) for z in seeds if int(z['view'])==i]
            trials.extend([(w//2,h//2,None),(w//3,2*h//3,None),(0,0,None)])
            for x,y,z in trials:
                s=int(ids[y,x])
                if z is not None:
                    assert int(z['seed'])==s
                row=dict(cam=i,x=x,y=y,seed=s)
                for mode,model in [('fast',net.core),('relay',net)]:
                    picked,waves,reads=model.click(s)
                    if mode=='relay' and z is not None:
                        assert len(picked)==int(z['n'])
                    row[mode]=[digest(picked),len(picked),waves.tolist(),reads]
                batch.append(row)
        result[key]=batch
    assert result.keys()==catalog['models'].keys()
    print(compact(result))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--max-mib',type=float,default=512)
    p.add_argument('--reference',action='store_true')
    args=p.parse_args()
    if args.reference:
        reference()
    else:
        pack(args.max_mib)
