"""Bind the current per-cloud MLP and 16 level RVQ feature field, share visual and learned synapse bases."""
from pack11 import *
root=Path('/dev/shm/gsn11/root')
h=Z/'models/r4sem';tmp=Path(os.getenv('RVQ11_HOME',str(root/'vq2')))
def make(entry):
 tag,srcmeta=entry
 s,t=tag.split('-')
 q=json.loads((Z/'ply'/s/(t+'.json')).read_text())
 ck=json.loads((h/'index.json').read_text())[tag]
 assert q['n']==srcmeta['n']==ck['n'] and q['geometry_sha']==srcmeta['geometrySha']
 assert q['feature_sha']==ck['featureSha'] and q['ply_sha']==ck['plySha']
 v=json.loads((tmp/(tag+'.json')).read_bytes())
 body=b''.join((tmp/p).read_bytes()for p in v['parts'])
 assert sha(body)==v['sha'] and v['map']['codes'][2]==16*q['n']
 mlp=(h/(tag+'.bin')).read_bytes()
 assert sha(mlp)==ck['sha'] and len(mlp)==264836 and ck['dimension']==1536
 p=Pack();p.buf=bytearray(zlib.decompress(body));p.map=v['map'];p.add('readout',np.frombuffer(mlp,'u1'))
 p.save(q['n'],dst,tag)
 f=dst/(tag+'.json');out=json.loads(f.read_text());f.unlink()
 out.update(featureSha=q['feature_sha'],plySha=q['ply_sha'],geometrySha=q['geometry_sha'],teacher=t,backbone=q.get('backbone','SAM1 ViT-H'),levels=16,mode='twice',projection=ck['projection'],mlpSha=ck['sha'])
 return tag,out
def stage():
 d=json.loads((Z/'models/base11.json').read_text())
 with ProcessPoolExecutor(max_workers=5)as pool:
    d.update(pool.map(make,[(k,q)for k,q in d.items()if 'featureSha'in q]))
 for s in SCENES:
    tag=s+'-geo'
    folder=Z/'models/weights'
    m=json.loads((folder/(tag+'.json')).read_bytes())
    for f in m['parts']:shutil.copy2(folder/f,dst/f)
    d[tag]=m
 assert len(d)==80 and len(set(v.get('mlpSha')for v in d.values()))==33
 (Z/'models/release11.json').write_text(json.dumps(d))
 rows=[dict(cloud=t,n=m['n'],feature_sha=m['featureSha'],source_sha=m['plySha'],mlp_sha=m['mlpSha'],pack_sha=m['sha'],bytes=m['packed']) for t,m in d.items()if 'mlpSha' in m]
 with (Z/'metrics/cloud11.csv').open('w')as out:
    w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for f in dst.glob('*.bin'):
    if f.name not in {n for m in d.values()for n in m['parts']}:f.unlink()
 (dst/'manifest.json').write_text(json.dumps(d,separators=(',',':')))
 print('total bytes',sum(f.stat().st_size for f in site.rglob('*')if f.is_file()))
def publish():
 d=json.loads((Z/'models/release11.json').read_text())
 known=json.loads((Z/'metrics/web11_sha.json').read_text())
 for k,m in known.items():
    assert d[k]['sha']==m['pack']
    d[k].update(webSha=m['sha'],webBytes=m['bytes'],offset=m['offset'])
 a=(h/'vocabulary.bin').read_bytes()
 assert len(a)==159*1536*4 and np.isfinite(np.frombuffer(a,'<f4')).all()
 z=zlib.compress(a,8)
 leaf='latent/vocabulary-'+sha(z)[:16]+'.bin'
 (site/leaf).write_bytes(z)
 for f in (site/'latent').glob('vocabulary-*.bin'):
    if f.name!=Path(leaf).name:f.unlink()
 b=dict(boot);b['latent']={'vocabulary':dict(raw=len(a),packed=len(z),sha=sha(z),parts=[leaf],kind='deflate')};b['packs']=d
 (dst/'manifest.json').write_text(json.dumps(d,separators=(',',':')))
 (site/'boot11.js').write_text('window.BOOT='+json.dumps(b,ensure_ascii=False,separators=(',',':'))+';')
 total=sum(p.stat().st_size for p in site.rglob('*')if p.is_file());print('static',total,'free',2**28-total)
 assert total<2**28
if __name__=='__main__':(stage if sys.argv[1]=='prepare'else publish)()
