"""Independent controls. Keep original inputs and compare full ID sets, never task scores."""
from run import *
import concurrent.futures
def one(args):
 sc,t,mode=args
 tag=sc+'_'+t;stem=tag+'_'+mode
 data=SEED/(stem+'.json')
 old=json.loads((Z/'checks'/(stem+'.json')).read_text())
 proof={'input':sha(data.read_bytes()),'decoder':sha((Z/'extra.cjs').read_bytes()),'run':sha(Path(__file__).read_bytes()),'variants':{}}
 assert old['input']==proof['input']
 with tempfile.TemporaryDirectory(dir=R) as folder:
  folder=Path(folder)
  if mode=='U15':
   graph(sc,t).tofile(folder/'adj')
   with np.load(Z/'models'/(tag+'.npz'))as z:
    z['codes'].tofile(folder/'codes');z['gain'].tofile(folder/'gain')
    (folder/'link.json').write_text(str(z['link']))
  subprocess.run(['node',Z/'extra.cjs',sc,t,mode,folder,data],check=True)
  with np.load(OUT/(stem+'r.npz'))as z:static={k:z[k]for k in ('seeds','ids','offsets')}
  for k in ('p','n'):
   meta=json.loads((folder/(mode+k+'.json')).read_text())
   proof['proof']=meta['proof']
   for attr in ('condition','sc','t','n','adj','feature','xyz','codes','W','weights','read14'):
    assert old['proof'][attr]==meta['proof'][attr]
   assert meta['proof']['hashes'][k]==old['proof']['hashes']['']
   ids=np.fromfile(folder/(mode+k+'.bin'),'<i4')
   rec=meta['rec']
   a={key:np.array([q.get(key,0)for q in rec],dtype='f8'if key in ('ms','cpu_ms')else 'i4')for key in 'seed N ms cpu_ms waves blocked same cross stop wait terminal terminalStop terminalWait invalid touched events'.split()}
   a['ids']=ids;a['seeds']=a.pop('seed')
   a['offsets']=np.r_[0,a.pop('N')].cumsum(dtype='<i4')
   assert np.array_equal(a['seeds'],static['seeds']) and a['offsets'][-1]==len(ids)
   if k=='p':
    drift=[]
    active=np.zeros(old['proof']['n'],np.int32)
    for i,(x,y,u,v)in enumerate(zip(a['offsets'],a['offsets'][1:],static['offsets'],static['offsets'][1:]),1):
     active[static['ids'][u:v]]=i
     # Connected posterior must be a subset of the same threshold applied to every point.
     for j in ids[x:y][active[ids[x:y]]!=i]:
      drift.append((i-1,int(j)))
    if drift:
     cmd=['node',Z/'rounding.cjs',sc,t,mode,folder,data]
     check=subprocess.run(cmd,check=True,capture_output=True,text=True)
     exact={(o['seed'],o['j']):o for o in map(json.loads,check.stdout.splitlines())}
     with np.errstate(all='raise'):
      evidence=[]
      for idx,j in drift:
       key=(int(a['seeds'][idx]),j);row=exact[key]
       assert row['p2']<.5 and np.float32(row['p2'])==row['rounded']==.5
       evidence.append(dict(q=idx,**row))
     proof['rounding']=evidence
     proof['rounding_script']=sha((Z/'rounding.cjs').read_bytes())
     print('Float32 boundary',stem,evidence[:3])
    proof['subset_verified']=len(rec)-len({q for q,j in drift})
   tmp=OUT/(stem+k+'.part')
   with tmp.open('wb')as f:np.savez(f,**a)
   proof['variants'][k]={'file':sha(tmp.read_bytes()),'ids':sha(ids),'n':len(rec),'stats':meta['stats'],'sum':{j:int(v.sum())for j,v in a.items()if j not in ('seeds','ids','offsets','ms','cpu_ms')}}
   tmp.replace(tmp.with_suffix('.npz'))
 dest=Z/'checks'/(stem+'pn.json')
 dest.with_suffix('.tmp').write_text(json.dumps(proof,indent=1))
 dest.with_suffix('.tmp').replace(dest)
 print('accepted p/n',stem)
if __name__=='__main__':
 jobs=[(s,t,m)for m in sys.argv[1:]for s in os.getenv('SC','scan97 scan24 room bonsai lounge horse garden truck').split()for t in os.getenv('T','sam1 sam2 dinov3 radio').split()]
 with ThreadPoolExecutor(max_workers=int(os.getenv('JOBS','2')))as pool:
  while jobs:
   jobs=[j for j in jobs if not (Z/'checks'/('_'.join(j)+'pn.json')).exists()]
   available=[j for j in jobs if (Z/'checks'/('_'.join(j)+'.json')).is_file()]
   if available:list(pool.map(one,available))
   elif jobs:time.sleep(1)
