import os, numpy as np,pandas as pd,json
from pathlib import Path
M=Path(__file__).resolve().parents[1]
d=pd.concat(pd.read_csv(p) for p in sorted(Path(os.environ.get('V33M_SPEED',M/'qa/speed')).glob('*.csv')))
assert len(d)==465 and d.scene.nunique()==28 and d.cold.sum()==28 and not d.duplicated(['scene','batch','i']).any()
info=dict(count=len(d),differences=int((d.xor>0).sum()),xor=int(d.xor.sum()),changes=int((d.old_level!=d.level).sum()),same_sha=int(d.sha_match.sum()),max_MiB=int(d.mem_MiB.max()))
for name,rows in [('all',d),('first',d.query('cold==1')),('warm',d.query('cold==0'))]:
 info[name]=dict(n=len(rows),over100=int((rows.query_ms>100).sum()),single_core_pct=100*float(rows.cpu_ms.sum()/rows.query_ms.sum()))
 for k in ['query_ms','propagate_ms','cpu_ms','load_ms']:
    info[name][k]=dict(zip(['p50','p95','max'],np.percentile(rows[k],[50,95,100])))
dest=Path(os.environ.get('V33M_METRICS',M/'metrics'))
(dest/'latency.json').write_text(json.dumps(info,indent=2))
print(info)
