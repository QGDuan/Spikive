"""Historical SAM2 ablations on the same physical V14 markers. The legacy fit and new training remain separate."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import sys,json,csv,numpy as np
from pathlib import Path
L=Path(__file__).resolve().parents[1];O=L.parents[1]
V24=Path((_sp_data + '/gsn-v24'))
sys.path[:0]=[str(V24/'code'),str(O/'gsn-v26/raw/code')]
from run import Field,loaded
from click import predict
read=lambda p:json.loads(p.read_bytes())
seeds=read(L/'seeds.json')
rows=read(O/'gsn-v33/judge/legacy/seeds.json')
import click
cams=read(O/"gsn-v23/objects/cameras.json")
click.read=lambda path:{str(c["view"]):c for c in cams[path.stem]} if path.parent==V24/"cameras" else read(path)
for s in seeds:
    path=L/'previous'
    req=[dict(q=r['q'],x=r['x'],y=r['y'],view=r['src'])for r in rows[s]]
    dest=L/'metrics/oldfields'
    arms=['F24','Direct24']
    used=predict(s,'sam2',req,arms,dest)
    assert [r['seed']for r in used]==seeds[s]
    n=read(O/f'gsn-v14/ply/{s}/sam2.json')['n']
    def pack(a):
        b=np.zeros(n,'u1');b[a]=1;return np.packbits(b)
    out={}
    for a in arms:
        data=np.load(dest/a/(s+'_sam2.npz'));ids=data['ids'];offset=data['offset']
        out[a]=np.stack([pack(ids[i:j])for i,j in zip(offset,offset[1:])])
    d=loaded(s,'sam2')
    for a in ['RawWB','RawLeak','Instant']:
        net=Field(d,a);seq=[]
        for seed in seeds[s]:
            r=net.click(seed)
            x=r.pop('ids');r.pop('touch')
            assert x[0]==seed and len(x)==r['n']
            out.setdefault('R26'+a,[]).append(pack(x));seq.append(r)
        net.close()
        (dest/(s+'_26_'+a+'.json')).write_text(json.dumps(seq,indent=1))
    path.mkdir(exist_ok=True)
    np.savez_compressed(path/(s+'.npz'),**out)
    print(s,len(req),flush=True)
