"""Package physical camera evidence separately from teacher-specific candidate memberships."""
from w10base import *
def shared(sc):
 a=order(sc);n=len(a);inv=np.argsort(a).astype('i4')
 with np.load(NET/sc/'geo.npz')as g:
  c=g['c'];surface=g['surface'];adj=g['adj']
 proof=json.loads((V/f'models/general10/proof/{sc}_geo.json').read_text())
 assert all(proof[k]==sha(v)for k,v in [('adj',adj),('c',c),('surface',surface)])
 enc=Pack()
 enc.add('adj',zz(inv[adj[a]]-np.arange(n,dtype='i4')[:,None]))
 enc.add('confidence',c[:,a]);enc.add('surface',surface[:,a])
 size=enc.save(n,T/'graph',sc+'-geo')
 print(sc,'geo',size,flush=True);return size
def tokens(sc,t,kind='native'):
 a=order(sc);n=len(a)
 with np.load(NET/sc/'geo.npz')as g:c=g['c'][:,a]
 dst=NET/sc/f'{t}_{kind}.npz'
 if kind=='native':dst=NET/sc/f'{t}.npz'
 assert dst.is_file(),dst
 d=Pack();meta=[]
 with np.load(dst)as x:
  if kind=='native':
   proof=json.loads((V/f'models/general10/proof/{sc}_{t}.json').read_text())
   assert proof['teacher']==t and proof['scene']==sc and sha(x['label'])==proof['labels']
   assert all(sha(x[f'dict{i}'])==rec['dictionary']and sha(x[f'quality{i}'])==rec['quality']for i,rec in enumerate(proof['views']))
  visible=x['label'][:,a]
  assert np.all(visible[c==0]==0)
  d.add('label',visible[c>0])
  buf=bytearray()
  for i in range(15):
   table=x[f'dict{i}'];q=x[f'quality{i}'];h,width=table.shape
   assert not table[0].any()and visible[i].max()<h
   meta.append((h,width,len(q)))
   buf.extend(q.tobytes());buf.extend(table.tobytes())
  d.add('views',np.asarray(meta,'u4'));d.add('tokens',np.frombuffer(buf,'u1'))
 size=d.save(n,T/'tokens'/kind,f'{sc}-{t}')
 return size
def scene(sc):
 s=shared(sc);counts={t:tokens(sc,t)for t in TEACHERS}
 print(sc,counts,flush=True);return s+sum(counts.values())
def teacher(sc,t,kind='native',field='vectors',tokens_name='native',dest='native',hold=None):
 hold=hold or ('room_lounge' if sc in ('room','lounge') else sc)
 tag=f'{sc}-{t}';n,g=unpack(T/field,tag)
 if not (T/'tokens'/tokens_name/(tag+'.json')).is_file():tokens(sc,t,tokens_name)
 m,data=unpack(T/'tokens'/tokens_name,tag)
 assert m==n
 pack=Pack()
 for k,v in {**g,**data}.items():pack.add(k,v)
 first=V/'models/general10'/kind/t/hold
 for key in ('stop','reliability'):
  p=first/(key+'.bin')
  v=np.fromfile(p,'<f4')
  check=json.loads(p.with_suffix('.json').read_text())
  assert len(v)==417 and check['teacher']==t and check['held']==hold and check['sha256']==sha(v)
  assert check['kind']==kind and sc not in check['train']
  if key=='stop':
   assert sc in check['test']
   stop_sha=sha(v)
  else:assert check['stop']==stop_sha
  pack.add(key,v)
 size=pack.save(n,T/dest,tag)
 print(sc,t,kind,field,tokens_name,size,flush=True);return size
def one(job):
 sc,t,branch,field,label,dest=job
 return teacher(sc,t,branch,field,label,dest)
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=int(os.environ.get('W10_JOBS','3')))as pool:
  if sys.argv[1:]==['shared']:counts=pool.map(shared,SCENES)
  elif not sys.argv[1:]:counts=pool.map(scene,SCENES)
  else:
   kind,field,labels,dest=sys.argv[1:5]
   jobs=[]
   def choose(k,t):
    pair=k.split('+')
    if len(pair)==1:return k
    assert len(pair)==2 and t in TEACHERS
    return pair[int(t in ('dinov3','radio'))]
   for sc in SCENES:
    for t in TEACHERS:
     jobs.append((sc,t,choose(kind,t),field,choose(labels,t),dest))
   counts=pool.map(one,jobs)
  print('total',sum(counts),flush=True)
