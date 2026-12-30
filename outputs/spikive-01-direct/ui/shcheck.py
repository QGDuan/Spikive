"""Read-only validation of the quantized local weights shown by the 3D dialog."""
from pathlib import Path
import hashlib, json, numpy as np, zlib
base=Path(__file__).resolve().parent
root=base.parents[1]/'gsn-v01-direct-release/ray'
manifest=json.loads((root/'joint01.js').read_text().strip().split('=',1)[1][:-1])['v0.1-m']
def packet(sc,m):
 raw=zlib.decompress(b''.join((root/'joint01'/q).read_bytes() for q in m['parts']))
 offset,dtype,count,split=m['map']['w12']
 assert len(raw)==m['raw'] and dtype=='<u2' and split and count==12*m['n']
 arr=np.frombuffer(raw,offset=offset,dtype='u1',count=count*2).reshape(2,count).T.copy().view(dtype).reshape(-1,12)
 assert hashlib.sha256(arr).hexdigest()==m['fields']['w12'] and arr.max()<=4095
 fields={'edges':arr.size,'neurons':len(arr),'zero':int(np.count_nonzero(arr==0)),'max':int(np.count_nonzero(arr==4095)),
 'allMax':int(np.count_nonzero((arr==4095).all(axis=1))),'allZero':int(np.count_nonzero((arr==0).all(axis=1))),
 'maxRounded3':int(np.count_nonzero(arr>=4093))}
 return fields,arr[3352].tolist() if sc=='scan97' else None
values={}
for sc,m in manifest.items():
 fields,reference=packet(sc,m);values[sc]=fields
 if sc=='scan97':example=reference
assert len(values)==28
totals={k:sum(t[k] for t in values.values()) for k in fields}
output={'seed3352':example,'totals':totals,'perScene':values}
runtime=[r for sc in values for r in json.loads((base.parent/f'runtime/{sc}.json').read_text())['rows'] if r['arm']=='V0.1-M']
output['pulses']={}
for batch in ('main','confirm','clock'):
 rows=[r for r in runtime if r['batch']==batch]
 assert rows and all(r['first']<=r['same'] and r['same']+r['cross']+1==r['selected'] and r['terminal']==0 for r in rows)
 output['pulses'][batch]=dict(prompts=len(rows),firedExcludingSeed=sum(r['selected']-1 for r in rows),first=sum(r['first'] for r in rows),localSame=sum(r['same']-r['first'] for r in rows),cross=sum(r['cross']for r in rows),promptsWithCross=sum(r['cross']>0 for r in rows),noFirst=sum(r['first']==0 for r in rows),seedOnly=sum(r['selected']==1 for r in rows))
(base/'sh.json').write_text(json.dumps(output,indent=2)+'\n')
print(totals, example, {k:totals[k]/totals['edges' if k in ['max','zero']else'neurons'] for k in ['max','zero','allMax','allZero']})
