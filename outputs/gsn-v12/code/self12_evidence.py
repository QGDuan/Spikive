"""Verify per-field isolation and legality of the archived synapse banks."""
from self12_archive import ARCHIVE,ROOT,entries,KINDS,SCENES,TEACHERS,audit
import numpy as np
import csv,hashlib,json,zipfile
rows=[]
with zipfile.ZipFile(ARCHIVE)as archive:
    audit(archive.read)
    for tag,meta in entries():
        pulse=json.loads((ROOT/'models/time12'/(tag+'.json')).read_text())
        sc,t=meta['scene'],meta['teacher']
        assert pulse['scene']==sc and pulse['teacher']==t and pulse['feature_sha']==meta['feature_sha']
        mapped=set()
        for k in KINDS:
            p=f'{k}/{tag}'
            info=json.loads(archive.read(p+'.json'))
            labels=np.frombuffer(archive.read(p+'.idx'),'<u2')
            W=np.frombuffer(archive.read(p+'.aff'),'u1').reshape(2048,2048)
            assert labels.max()<2048 and np.all(W.diagonal()[1:]==255)
            assert not W[0].any() and not W[:,0].any()
            occ=np.bincount(labels,minlength=2048)[1:]
            if k!='heat24':mapped.add(info['idx'])
            rows.append(dict(scene=sc,teacher=t,field=k,points=len(labels),active=int(np.count_nonzero(occ)),
                             unassigned=int(np.count_nonzero(labels==0)),directed=int(np.count_nonzero(W>W.T)),
                             nnz=int(np.count_nonzero(W)),feature=info['feature'],geometry=info['geometry'],
                             graph=pulse['adj_sha'],code=info['idx'],matrix=info['W'],timing=hashlib.sha256(json.dumps(pulse['w']).encode()).hexdigest()))
        assert len(mapped)==1
for sc in SCENES:
    for k in KINDS:
        group=[r for r in rows if r['scene']==sc and r['field']==k]
        assert len(group)==len(TEACHERS)
        assert len({r['graph'] for r in group})==1
        for key in ['feature','matrix','code','timing']:
            assert len({r[key]for r in group})==len(TEACHERS)
with (ROOT/'metrics/self12_fields.csv').open('w',newline='')as stream:
    w=csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
print(len(rows),'legal synapse fields, distinct teacher-specific descriptors, codebooks, synapses, temporal fits')
