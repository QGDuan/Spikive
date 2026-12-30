"""Lossless cold-start PLYs. Run 'queue' during training, 'verify' independently
and 'unpack horse input /dev/shm/rebuilt' to recover complete PLYs.
Uses CPU + numpy, zstandard, plyfile only. No renderer or CUDA import.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
from plyfile import PlyData
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'cold-models'
CACHE = Path('/dev/shm/gsn6/inputs')
EVAL = ROOT / 'input'
SCENES = ('bonsai', 'horse', 'scan24', 'scan97', 'garden', 'truck', 'room', 'lounge')
ARMS = ('input', 'raw')
STEPS = (1000, 2000, 2999, 3100, 3500, 5500)
MIB = 1 << 20
FLOOR = (14 * (1 << 30) + 9) // 10
EXTRA = 96 * MIB  # concurrent log and image writes
FORMAT = 'gsn6-cold-v1'
BLOB = ('header', 'geometry.zst', 'index.zst', 'synapse.zst', 'seed.zst', 'views.csv', 'split.json')


def sha(x):
    return hashlib.sha256(x).hexdigest()


def expect(valid, detail):
    if not valid:
        raise ValueError(detail)


def room(path, n):
    return shutil.disk_usage(path).free >= FLOOR + EXTRA + n


def log(*parts):
    print(time.strftime('%F %T'), *parts, flush=True)


def meta_json(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + '\n').encode()


def parse_training(scene, arm, cv, split):
    s = json.loads(split)
    rows = list(csv.DictReader(io.StringIO(cv.decode('utf-8-sig'))))
    train, held = s['train'], s['held']
    expect(s['scene'] == scene and not set(train).intersection(held), 'camera overlap or scene mismatch')
    expect(len(set(train + held)) == s['registered'], 'camera count')
    expect([(int(r['step']),r['view']) for r in rows] == [(k,v) for k in STEPS for v in held], 'incomplete CSV')
    rng = np.random.default_rng(24)
    seq = sum([list(rng.permutation(train)) for _ in range(STEPS[-1]//len(train)+1)], [])[:STEPS[-1]]
    key = sha(','.join(seq).encode())
    expect(all(r['scene']==scene and r['arm']==arm and r['train_order']==key and int(r['init'])==s['tracks']
               for r in rows), 'scene, arm, initial count or training order mismatch')
    n = int(rows[-1]['n'])
    expect(all(int(r['n']) == n for r in rows[-len(held):]), 'final count mismatch')
    return {'scene':scene,'arm':arm,'n':n,'init':s['tracks'],'train_order':key,'steps':STEPS[-1],
            'n_train':len(train),'n_held':len(held),'format':FORMAT}


def semantic_table(seed, count):
    points = PlyData.read(io.BytesIO(seed))['vertex'].data
    expect(len(points) == count, 'seed count differs')
    return np.stack([points[f'semantic_{k}'] for k in range(32)], axis=1).astype('<f4', copy=False).view('u1')


def check_header(header, n):
    lines = header.decode('ascii').splitlines()
    props = ['x','y','z','nx','ny','nz'] + [f'f_dc_{k}' for k in range(3)] + [f'f_rest_{k}' for k in range(45)]
    props += ['opacity','scale_0','scale_1'] + [f'rot_{k}' for k in range(4)]
    props += [f'semantic_{k}' for k in range(32)] + [f'snn_sh_weight_{k}' for k in range(16)] + ['snn_threshold']
    expect(lines == ['ply','format binary_little_endian 1.0',f'element vertex {n}'] +
           ['property float '+p for p in props] + ['end_header'], 'unexpected PLY format')


def encode(scene, arm):
    stem = scene + '_' + arm
    cv = (EVAL / f'{stem}.csv').read_bytes()
    split = (EVAL / f'{scene}.json').read_bytes()
    info = parse_training(scene, arm, cv, split)
    seed = (CACHE / scene / f'{arm}.ply').read_bytes()
    raw = (CACHE / f'{stem}.ply').read_bytes()
    n = info['n']
    offset = raw.index(b'end_header\n') + 11
    header = raw[:offset]
    check_header(header, n)
    mat = np.frombuffer(raw, 'u1', offset=offset).reshape(n,110,4)
    # Match each child against a bit-identical seed. Duplicate seed vectors
    # can give multiple valid matches, so this is NOT a genealogical label.
    table = semantic_table(seed, info['init'])
    row = lambda x: np.ascontiguousarray(x).reshape(len(x),128).view('V128').ravel()
    keys = row(table)
    values = row(mat[:,61:93,:])
    order = np.argsort(keys, kind='stable')
    index = order[np.searchsorted(keys[order], values)].astype('<u4')
    expect(np.array_equal(keys[index], values), 'non-frozen feature')
    info.update(ply_sha256=sha(raw), seed_sha256=sha(seed), semantic_sha256=sha(values),
                ply_bytes=len(raw), seed_bytes=len(seed), n_distinct_semantics=int(len(np.unique(index))))
    codec = zstd.ZstdCompressor(level=5, write_checksum=True)
    parts = {'header':header, 'geometry.zst':codec.compress(mat[:,:61].transpose(1,2,0).copy()),
             'index.zst':codec.compress(index), 'synapse.zst':codec.compress(mat[:,93:].copy()),
             'seed.zst':codec.compress(seed), 'views.csv':cv, 'split.json':split}
    info['members'] = {p:sha(x) for p,x in parts.items()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as archive:
        for p in BLOB:
            archive.writestr(zipfile.ZipInfo(p), parts[p])
        archive.writestr(zipfile.ZipInfo('metadata.json'), meta_json(info))
    return buf.getvalue(), info


def decode(data, scene, arm):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        expect(archive.namelist() == [*BLOB, 'metadata.json'], 'unexpected members')
        info = json.loads(archive.read('metadata.json'))
        parts = {p:archive.read(p) for p in BLOB}
    expect({p:sha(x) for p,x in parts.items()} == info['members'], 'member SHA256 mismatch')
    report = parse_training(scene, arm, parts['views.csv'], parts['split.json'])
    expect(all(report[k]==info[k] for k in report), 'invalid metadata')
    n = info['n']
    check_header(parts['header'], n)
    codec = zstd.ZstdDecompressor()
    seed = codec.decompress(parts['seed.zst'])
    expect(len(seed)==info['seed_bytes'] and sha(seed)==info['seed_sha256'], 'seed SHA256 mismatch')
    table = semantic_table(seed, info['init'])
    index = np.frombuffer(codec.decompress(parts['index.zst']), '<u4')
    expect(len(index)==n and int(index.max())<len(table), 'bad feature indices')
    expect(len(np.unique(index))==info['n_distinct_semantics'], 'bad feature count')
    mat = np.empty((n,110,4),dtype='u1')
    mat[:,:61] = np.frombuffer(codec.decompress(parts['geometry.zst']), 'u1').reshape(61,4,n).transpose(2,0,1)
    mat[:,61:93] = table[index].reshape(n,32,4)
    mat[:,93:] = np.frombuffer(codec.decompress(parts['synapse.zst']), 'u1').reshape(n,17,4)
    expect(sha(mat[:,61:93].copy()) == info['semantic_sha256'], 'semantic SHA256 mismatch')
    raw = parts['header'] + mat.tobytes()
    expect(sha(raw) == info['ply_sha256'] and len(raw) == info['ply_bytes'], 'full PLY SHA256 mismatch')
    return info, raw, seed


def verify(data, scene, arm, original=False):
    info, raw, seed = decode(data, scene, arm)
    if original:
        expect(raw == (CACHE / f'{scene}_{arm}.ply').read_bytes(), 'source bytes mismatch')
        expect(seed == (CACHE / scene / f'{arm}.ply').read_bytes(), 'seed bytes mismatch')
        expect(info['members']['views.csv']==sha((EVAL/f'{scene}_{arm}.csv').read_bytes()), 'CSV mismatch')
        expect(info['members']['split.json']==sha((EVAL/f'{scene}.json').read_bytes()), 'split mismatch')
    row = {k:v for k,v in info.items() if k!='members'}
    row.update(archive_sha256=sha(data),archive_bytes=len(data),restored_sha256=sha(raw))
    return row


def atomic_new(dst, data):
    # Write a private new file, then publish by link. Never replace a user's PLY.
    if not room(dst.parent, len(data)):
        raise OSError('would breach disk reserve')
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix='.cold6-') as part:
        part.write(data)
        part.flush()
        os.fsync(part.fileno())
        part.seek(0)
        expect(sha(part.read())==sha(data), 'on-disk checksum error')
        os.link(part.name, dst)


def pack(scene, arm):
    name = f'{scene}_{arm}.zip'
    path = STORE / name
    data = path.read_bytes() if path.is_file() else encode(scene, arm)[0]
    # A full round-trip check before publishing, independent of codec checksums.
    row = verify(data, scene, arm, original=True)
    if not path.is_file() and room(STORE, len(data)):
        atomic_new(path, data)
        expect(sha(path.read_bytes()) == row['archive_sha256'], 'archive changed')
    row['storage'] = name if path.is_file() else 'tmpfs-source-only'
    log(name, row['storage'], row['n'], row['archive_bytes'], row['ply_sha256'],
        'free MiB', shutil.disk_usage(STORE).free//MIB)
    return row


def journal(rows):
    dst = STORE / 'manifest.json'
    buf = meta_json(rows)
    if not room(STORE, len(buf)) and shutil.disk_usage(STORE).free < FLOOR + len(buf) + MIB:
        raise OSError('insufficient room even for journal')
    with tempfile.NamedTemporaryFile(dir=STORE, prefix='.manifest-', delete=False) as part:
        part.write(buf)
        part.flush()
        os.fsync(part.fileno())
    os.replace(part.name, dst)


def queue():
    os.nice(10)
    STORE.mkdir(exist_ok=True)
    previous = STORE / 'manifest.json'
    rows = json.loads(previous.read_text()) if previous.is_file() else {}
    for arm in ARMS:
        todo = list(SCENES)
        while todo:
            for scene in todo.copy():
                key = f'{scene}_{arm}'
                if not (EVAL / f'{key}.csv').is_file():
                    continue
                if not (CACHE / f'{key}.ply').is_file():
                    continue
                if time.time() - (EVAL / f'{key}.csv').stat().st_mtime < 1:
                    continue
                result = pack(scene, arm)
                prior = rows.get(key)
                if prior:
                    expect(result['ply_sha256']==prior['ply_sha256'], 'source differs from previous run')
                rows[key] = result
                journal(rows)
                todo.remove(scene)
            if todo:
                log('awaiting',arm,*todo)
                time.sleep(30)
    log('total', len(rows), 'stored', sum(r['storage']!='tmpfs-source-only' for r in rows.values()))


def read_data(scene, arm, rows):
    key = f'{scene}_{arm}'
    data = (STORE / (key+'.zip')).read_bytes()
    expect(sha(data)==rows[key]['archive_sha256'], 'archive SHA256 mismatch')
    return data


def audit(original, partial=False):
    rows = json.loads((STORE/'manifest.json').read_text())
    for key, r in rows.items():
        if r['storage']=='tmpfs-source-only':
            expect(sha((CACHE / f'{key}.ply').read_bytes())==r['ply_sha256'],'missing tmpfs source')
            log(key, 'tmpfs source only')
            continue
        s,a = r['scene'], r['arm']
        info = verify(read_data(s,a,rows), s,a,original)
        expect(dict(info,storage=key+'.zip') == r, 'manifest mismatch')
        if a=='raw' and s+'_input' in rows:
            expect(r['train_order'] == rows[s+'_input']['train_order'], 'unequal training orders')
        log(key,'OK',info['ply_sha256'])
    needed = {f'{scene}_{arm}' for scene in SCENES for arm in ARMS}
    missing = sorted(key for key in needed if key not in rows or rows[key]['storage']=='tmpfs-source-only')
    log('verified',len(needed)-len(missing),'archives of',len(needed))
    if missing and not partial:
        raise ValueError('archives missing on disk: ' + ', '.join(missing))



def seed_pairs(original, output):
    """Use the two matching seed arrays in original track order."""
    rows = None if original else json.loads((STORE / 'manifest.json').read_text())
    writer = None
    for scene in SCENES:
        arrays, splits = [], []
        for arm in ARMS:
            if original:
                seed = (CACHE / scene / f'{arm}.ply').read_bytes()
                split = (EVAL / f'{scene}.json').read_bytes()
            else:
                data = read_data(scene,arm,rows)
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    seed = zstd.ZstdDecompressor().decompress(archive.read('seed.zst'))
                    split = archive.read('split.json')
                expect(sha(seed) == rows[f'{scene}_{arm}']['seed_sha256'], 'seed mismatch')
            arrays.append(PlyData.read(io.BytesIO(seed))['vertex'].data)
            splits.append(split)
        info = json.loads(splits[0])
        expect(splits[0]==splits[1], 'split or metadata differs')
        expect(len(arrays[0])==len(arrays[1])==info['tracks'], 'seed count')
        def changed(names):
            return np.logical_or.reduce([arrays[0][x]!=arrays[1][x] for x in names])
        xyz = changed('xyz')
        rgb = changed(('red','green','blue'))
        feat = changed([f'semantic_{x}' for x in range(32)])
        expect(not rgb.any() and feat.sum()==info['changed'], 'color or donor mismatch')
        result=dict(scene=scene,seeds=len(arrays[0]),xyz_changed=xyz.sum(),rgb_changed=rgb.sum(),
                    feature_changed=feat.sum(),both_changed=(xyz&feat).sum(),xyz_only=(xyz&~feat).sum(),
                    feature_only=(feat&~xyz).sum(),neither=(~xyz&~feat).sum())
        if writer is None:
            writer = csv.DictWriter(output, fieldnames=list(result))
            writer.writeheader()
        writer.writerow(result)

def unpack(scene, arm, folder):
    rows = json.loads((STORE/'manifest.json').read_text())
    info, raw, seed = decode(read_data(scene, arm, rows), scene, arm)
    folder.mkdir(exist_ok=True,parents=True)
    ply = folder/f'{scene}_{arm}.ply'
    init = folder/f'{scene}_{arm}_seed.ply'
    if ply.exists() or init.exists():
        raise FileExistsError('output already exists')
    if not room(folder, len(raw)+len(seed)):
        raise OSError('choose an output path with more free space')
    atomic_new(ply,raw)
    atomic_new(init,seed)
    log(ply,info['ply_sha256'])
    log(init,info['seed_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest='action', required=True)
    cli.add_parser('queue')
    cli.add_parser('seeds').add_argument('--original',action='store_true')
    verifier = cli.add_parser('verify')
    verifier.add_argument('--original',action='store_true')
    verifier.add_argument('--partial',action='store_true')
    unpacker = cli.add_parser('unpack')
    unpacker.add_argument('scene',choices=SCENES)
    unpacker.add_argument('arm',choices=ARMS)
    unpacker.add_argument('folder',type=Path)
    args = parser.parse_args()
    if args.action=='queue': queue()
    if args.action=='seeds': seed_pairs(args.original, sys.stdout)
    if args.action=='verify': audit(args.original, args.partial)
    if args.action=='unpack': unpack(args.scene,args.arm,args.folder)
