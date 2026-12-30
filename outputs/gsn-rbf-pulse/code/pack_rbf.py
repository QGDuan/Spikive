"""Build the additional offline payload for the continuous SH pulse viewer.

Raw 32-bit CSR is kept lossless. Fields use the same precision as training
exports. No camera, label, query or expected answer is packed here. The older
comparison methods use the original gsn-synapse/viewer files.
"""
import argparse
import base64
import json
from pathlib import Path
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'viewer'
MODELS = ROOT / 'models'
SCENES = ('scan97', 'scan24', 'garden', 'truck', 'room', 'bonsai', 'horse', 'lounge')


def payload(sc, blob, prefix):
    packed = zlib.compress(blob, 5)
    urls = []
    for i in range(0, len(packed), 4 << 20):
        url = f'./context/{prefix}-{sc}-{len(urls)}.bin'
        urls.append(url)
        data = base64.b64encode(packed[i:i+(4 << 20)]).decode('ascii')
        (DEST / (url+'.js')).write_text(f'supplyPart("{url}","{data}");\n')
    return dict(parts=urls, crc=zlib.crc32(blob), size=len(blob), packed=len(packed))


def validate_graph(graph, n):
    raw = np.frombuffer(graph, dtype='<u4')
    if len(raw) < 3 + n or raw[0] != n or len(raw) != 3 + n + raw[1] or n > (1 << 20):
        raise ValueError('Wrong graph header')
    row, edge = raw[2:3+n], raw[3+n:]
    if row[0] or row[-1] != len(edge) or (row[1:] < row[:-1]).any():
        raise ValueError('Wrong CSR offsets')
    if ((edge >> 12) >= n).any():
        raise ValueError('Wrong graph ID')
    return len(edge)


def pack(sc, config, expected):
    with np.load(MODELS / f'{sc}_field.npz') as f:
        r, c = f['r'].astype('<f4').reshape(-1), f['c'].astype('<f2')
    n = len(r)
    if expected != n or c.shape != (n, 5, 9) or not np.isfinite(c).all() or not np.isfinite(r).all():
        raise ValueError('Wrong field values or shape')
    graph = config.graph.format(scene=sc)
    blob = (MODELS / graph).read_bytes()
    e = validate_graph(blob, n)
    trust = (MODELS / f'{sc}_trust.bin').read_bytes()
    if len(trust) != n:
        raise ValueError('Wrong continuous field confidence')
    field = payload(sc, r.tobytes()+c.tobytes()+trust, 'rbf')
    edges = payload(sc, blob, 'spikes')
    print(f'{sc:8} N={n:6} E={e:8}  files={field["packed"] + edges["packed"]:,}', flush=True)
    entry = dict(n=n, e=e, field=field, graph=edges)
    if config.relay:
        blob = (MODELS / config.relay.format(scene=sc)).read_bytes()
        ne = validate_graph(blob, n)
        stats = np.fromfile(MODELS / f'{sc}_stats.bin', dtype='<f4')
        if len(stats) != 2*n or not np.isfinite(stats).all():
            raise ValueError('Wrong relay stats')
        entry['relay'] = dict(e=ne, data=payload(sc, blob+stats.tobytes(), 'relay'))
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph', default='{scene}_rbf.bin', help='model path with {scene} placeholder')
    p.add_argument('--relay', default='{scene}_relay.bin', help='additional relay graph path, empty string disables relay')
    p.add_argument('scenes', nargs='*', default=list(SCENES))
    config = p.parse_args()
    manifest = DEST/'rbf-data.js'
    catalog = json.loads((DEST/'catalog.js').read_text().split('=',1)[1].split(';',1)[0])
    data = json.loads(manifest.read_text().split('=',1)[1].split(';',1)[0]) if manifest.exists() else {}
    for sc in config.scenes:
        if sc not in SCENES:
            p.error('Unknown scene ' + sc)
        data[sc] = pack(sc, config, catalog[sc]['n'])
    manifest.write_text('const rbfData='+json.dumps(data, separators=(',',':'))+';\n')
    for sc in config.scenes:
        active = {DEST/(url+'.js')
                  for prop in [data[sc]['graph'], data[sc]['field'], data[sc].get('relay', {}).get('data', {})]
                  for url in prop.get('parts', [])}
        for prefix in ('rbf', 'spikes', 'relay'):
            for part in (DEST/'context').glob(f'{prefix}-{sc}-[0-9]*.bin.js'):
                if part not in active:
                    part.unlink()


if __name__ == '__main__':
    main()
