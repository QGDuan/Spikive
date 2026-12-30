"""Audit original frozen 3D fields and every on-disk post-click vocabulary/head."""
from pathlib import Path
import csv,json,zlib,hashlib,numpy as np
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
V14=OUT/'gsn-v14'
V11=OUT/'gsn-v11'
WEB=V14/'ray'
def digest(x):return hashlib.sha256(x).hexdigest()
def physical(path):
    with path.open('rb')as f:
        h=hashlib.sha256()
        while x:=f.read(2**20):h.update(x)
        return h.hexdigest()
def load(p):return json.loads(p.read_bytes())
def read(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def inflate(path,d):
    raw=b''.join((path/p).read_bytes()for p in d['parts'])
    assert digest(raw)==d['sha'] and len(raw)==d['packed']
    data=zlib.decompress(raw)
    assert len(data)==d['raw']
    return data
def run():
    boot=json.JSONDecoder().raw_decode((WEB/'boot12.js').read_text().split('=',1)[1])[0]
    heads=V11/'models/r4sem'
    idx=load(heads/'index.json')
    vocab=inflate(WEB,boot['latent']['vocabulary'])
    assert vocab==(heads/'vocabulary.bin').read_bytes() and len(vocab)==159*1536*4
    origins={r['scene']:r['sha']for r in read(V11/'metrics/r4_fields.csv')}
    rows=[];models={}
    for r in read(HERE/'manifest.csv'):
        sc,t=r['scene'],r['teacher']
        pair=sc+'-'+t
        if t=='sam1':
            source=next(x['sha']for x in read(V11/f'metrics/u11_sources_{sc}.csv') if x['mode']=='U0')
        elif t=='sam2':source=load(OUT/f'gsn-v10/ply/{sc}/{t}.json')['feature_sha']
        elif t=='dinov3':source=read(V11/f'metrics/d311_sources_{sc}_LG.csv')[0]['sha']
        elif t=='radio':source=origins[sc]
        else:raise ValueError(t)
        path=V14/f'ply/{sc}/{t}.ply'
        original=load(path.with_suffix('.json'))
        a=np.memmap(path,'<f4','r',offset=original['header'],shape=(original['n'],110))
        raw=digest(np.ascontiguousarray(a[:,61:93]))
        assert raw==original['feature_sha']==source==r['feature']
        base=boot['packs'][pair];syn=boot['packs'][pair+'-syn']
        assert base['featureSha']==syn['featureSha']==raw and base['teacher']==syn['teacher']==t
        assert original['ply_sha']==base['plySha'] and original['geometry_sha']==base['geometrySha']
        h=idx[pair]
        assert h['align']=='radio_v4_h_3d_siglip2_g' and h['featureSha']==raw
        b=inflate(WEB/'data10',base)
        off,dtype,n,tr=base['map']['readout']
        assert np.dtype(dtype)==np.dtype('u1') and not tr and n==264836
        payload=b[off:off+n]
        assert payload==(heads/(pair+'.bin')).read_bytes()
        assert digest(payload)==base['mlpSha']==h['sha']
        def frame_rows():
            return [a for a in read(OUT/f'gsn-v15/feature/metrics/{t}_train_test.csv')if a['scene']==sc and a['subset']=='train']
        links=frame_rows()
        assert len(links)==15 and len({a['weight']for a in links})==1
        ck=Path(links[0]['base'])
        if t not in models:models[t]=physical(ck)
        assert models[t]==links[0]['weight']
        rec=load(HERE/f'models/{sc}_{t}.json')
        assert rec['source']['src'][0]['feature']==raw and rec['source']['W']==r['W']
        current=load(HERE.parent/f'train/checks/{sc}_{t}.json')
        assert current['address']==r['codes'] and current['feature']==rec['source']['src'][3]['feature']
        rows.append(dict(scene=sc,teacher=t,checkpoint=str(ck),weight=models[t],field=raw,
              dense_feature=current['feature'],address=r['codes'],W=r['W'],bias=r['delta'],
              web_synapse=syn['sha'],head=digest(payload),named_space=h['align'],vocabulary=digest(vocab)))
    assert len(rows)==32 and len(models)==4
    for key in ('field','dense_feature','address','W','bias','head'):
        assert len({r[key]for r in rows})==32,key
    with (HERE/'provenance.csv').open('w')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    print('32 field histories, 4 encoder weights, 32 instance synapses and 32 semantic heads verified')
if __name__=='__main__':run()
