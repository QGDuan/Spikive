"""Crossed 2x2 design. Aggregate performance only after the phase is sealed."""
from run import *
def one(job):
 sc,t=job;tag=sc+'_'+t;stem=tag+'_U15'
 data=SEED/(stem+'.json')
 first,last=[json.loads((Z/'checks'/(tag+'_'+k+'.json')).read_text())for k in ['F15','U15']]
 proof={'input':sha(data.read_bytes()),'decoder':sha((Z/'pair.cjs').read_bytes()),'run':sha(Path(__file__).read_bytes()),'variants':{},'proof':{}}
 assert first['input']==last['input']==proof['input']
 with tempfile.TemporaryDirectory(dir=R)as folder:
  folder=Path(folder)
  graph(sc,t).tofile(folder/'adj')
  parent=np.load(Z.parent/'ply'/sc/(t+'.parent.npy'))
  parent.astype('<i4').tofile(folder/'parent')
  with np.load(Z/'models'/(tag+'.npz'))as z:
   z['codes'].tofile(folder/'codes');z['gain'].tofile(folder/'gain')
   (folder/'link.json').write_text(str(z['link']))
  subprocess.run(['node',Z/'pair.cjs',sc,t,'U15',folder,data],check=True)
  for k in 'gt':
   meta=json.loads((folder/('U15'+k+'.json')).read_text())
   proof['proof'][k]=p=meta['proof']
   for attr in ['sc','t','n','adj','feature','unit','xyz']:
    assert p[attr]==first['proof'][attr]==last['proof'][attr]
   for attr in ['codes','W','weights','read14']:
    donor=(last if (attr in ['codes','W'])==(k=='g')else first)
    assert p[attr]==donor['proof'][attr]
   assert p['hashes'][k]==last['proof']['hashes']['']
   ids=np.fromfile(folder/('U15'+k+'.bin'),'<i4')
   rec=meta['rec']
   a={key:np.array([q.get(key,0)for q in rec],dtype='f8'if key in ('ms','cpu_ms')else 'i4')for key in 'seed N ms cpu_ms waves blocked same cross stop wait terminal terminalStop terminalWait invalid touched events'.split()}
   a['ids']=ids;a['seeds']=a.pop('seed')
   a['offsets']=np.r_[0,a.pop('N')].cumsum(dtype='<i4')
   assert np.array_equal(a['seeds'],[q['seed']for q in json.loads(data.read_text())['rows']])
   assert a['offsets'][-1]==len(ids)
   tmp=OUT/(stem+k+'.part')
   with tmp.open('wb')as f:np.savez(f,**a)
   proof['variants'][k]={'file':sha(tmp.read_bytes()),'ids':sha(ids),'n':len(rec),'stats':meta['stats'],'sum':{j:int(v.sum())for j,v in a.items()if j not in ('seeds','ids','offsets','ms','cpu_ms')}}
   tmp.replace(tmp.with_suffix('.npz'))
 dest=Z/'checks'/(stem+'gt.json')
 dest.with_suffix('.tmp').write_text(json.dumps(proof,indent=1))
 dest.with_suffix('.tmp').replace(dest)
 print('accepted g/t',stem)
if __name__=='__main__':
 jobs=[(s,t)for s in os.getenv('SC','scan97 scan24 room bonsai lounge horse garden truck').split()for t in os.getenv('T','sam1 sam2 dinov3 radio').split()]
 while jobs:
  ready=False
  for j in jobs.copy():
   prefix='_'.join(j)+'_'
   exists=lambda s:(Z/'checks'/(prefix+s+'.json')).exists()
   if exists('U15gt'):jobs.remove(j)
   elif exists('U15') and exists('F15'):
    one(j);jobs.remove(j);ready=True
  if not ready and jobs:time.sleep(1)
