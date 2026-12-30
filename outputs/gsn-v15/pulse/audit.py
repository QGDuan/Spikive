"""Checks that a crossed decoder only exchanges the declared quantities.
Read the surviving model receipts and native results; old and new IDs need not match.
"""
from analysis import *
import zlib, subprocess
V=Z.parents[1]/'gsn-v14';WEB=V/'ray/data10'
catalog=json.loads((WEB/'manifest.json').read_text())
plan=json.loads((Z.parents[1]/'gsn-features/plan.json').read_text())
def sha(data):return hashlib.sha256(data).hexdigest()
def load14(sc,t):
 spec=catalog[f'{sc}-{t}-syn']
 b=b''.join((WEB/p).read_bytes()for p in spec['parts'])
 assert sha(b)==spec['sha']
 blob=zlib.decompress(b);assert len(blob)==spec['raw']
 def get(k):
  off,dtype,n,flipped=spec['map'][k]
  if not flipped:return np.frombuffer(blob,dtype,count=n,offset=off)
  d=np.dtype(dtype).itemsize
  return np.frombuffer(blob,'u1',count=n*d,offset=off).reshape(d,n).T.copy().view(dtype).ravel()
 perm=get('perm')
 c=perm[get('cells')]
 W=np.empty((2048,2048),'u1')
 W[perm[:,None],perm]=get('gain').reshape(W.shape)
 assert spec['levels']==255 and sha(W)==spec['sourceW']
 # Cell mass is invariant to the serialization order. The original-order hash is checked in decode.cjs.
 return c,W,get('temporal'),get('end14')
def compare(sc,t):
 name=f'{sc}_{t}'
 def read(k):return json.loads((Z/'checks'/f'{name}_{k}.json').read_text())
 records={k:read(k)for k in ('U14','U14pn','X15','I15','F15','U15','U15pn','U15gt')}
 release=sha((V/'ray/decode12.js').read_bytes())
 traces={}
 for k,o in records.items():
  src='extra'if k.endswith('pn')else 'pair'if k.endswith('gt')else'decode'
  assert o['decoder']==sha((Z/(src+'.cjs')).read_bytes())
  runs={'extra':['extra.py','extra_checked.py'],'pair':['pair.py'],'decode':['run.py']}[src]
  assert o['run'] in {sha((Z/p).read_bytes())for p in runs}
  if o.get('rounding'):assert o['rounding_script']==sha((Z/'rounding.cjs').read_bytes())
  if k.endswith('gt'):
   for s,q in o['proof'].items():traces[k[:3]+s]=q
  else:traces[k]=o['proof']
  if k.startswith('U15') or k in ('I15','F15'):
   assert o['input']==records['U15']['input']
  if k.endswith('pn'):
   assert o['input']==records[k[:3]]['input']
  if k.endswith('pn')or k.endswith('gt'):
   for suffix,variant in o['variants'].items():
    p=o['proof'][suffix]if k.endswith('gt')else o['proof']
    assert p['hashes'][suffix]==release
  else:assert o['proof']['hashes']['']==release
  for suffix,q in o['variants'].items():
   assert q['n']==records['U14']['variants']['']['n']
   if '--ids' in sys.argv:
    mem=Path(os.environ['PULSE'])/'out'/(name+'_'+k[:3]+suffix+'.npz')
    assert sha(mem.read_bytes())==q['file'],mem
    with np.load(mem) as z:
     assert sha(z['ids'])==q['ids'] and len(z['seeds'])==q['n']
 def identical(group,names):
  for k in names:
   assert len({json.dumps(traces[item][k],sort_keys=True)for item in group})==1,(group,k)
 identical(['U14','U14pn','X15'],['feature','n','adj','W','codes','weights','read14'])
 identical(['U14','I15','F15'],['W','weights','read14'])
 identical(['I15','F15'],['codes','adj','xyz','n'])
 identical(['U15','U15pn','U15g','U15t','F15'],['feature','unit','n','xyz','adj'])
 identical(['U15','U15pn','U15g'],['codes','W'])
 identical(['U15','U15t','U15pn'],['weights','read14'])
 identical(['U15g','F15'],['weights','read14'])
 identical(['U15t','F15'],['codes','W'])
 packed=Z/'models'/f'{name}.npz'
 info=json.loads((Z/'models'/f'{name}.json').read_text())
 assert sha(packed.read_bytes())==info['packed']
 assert info['views']==plan[sc]['train']and len(info['views'])==15 and set(info['views']).isdisjoint(plan[sc]['test'])
 # Independent peak and pixel selection by the GSN ray tracer and FHGS lift.
 lift=json.loads((Z.parent/'metrics'/f'{name}_lift.json').read_text())
 assert (lift['scene'],lift['teacher'],lift['views'])==(sc,t,info['views'])
 assert (lift['n0'],lift['n'])==(traces['U14']['n'],info['n'])
 assert lift['old']==traces['I15']['feature'] and lift['frozen']==info['feature']
 assert lift['siblings']==2*(lift['n']-lift['n0'])==lift['observed']+lift['inherited']
 assert lift['sha']['peak']==info['peak'] and lift['sha']['xy']==info['xy']
 with np.load(packed)as z:
  link=json.loads(str(z['link']));c=z['codes'];W=z['gain'].reshape(2048,2048)
 assert sha(c)==info['weights']['idx']==traces['U15']['codes'] and sha(W)==info['weights']['W']==traces['U15']['W']
 assert link['feature_sha']==info['feature']==traces['U15']['feature']==info['end']['feature']==info['time']['feature_sha']
 assert link['adj_sha']==traces['U15']['adj']==info['end']['adj']==info['time']['adj_sha']
 assert link['weights']==info['time']['w']==traces['U15']['weights']and link['read14']==info['end']['sphere']==traces['U15']['read14']
 assert info['time']['scales']==[1,4,16,64,256,1024,4096]
 assert info['time']['valid']==sum(info['time'][k] for k in ('same','cross','stop','wait'))
 assert info['terminal']['n_test']==info['end']['valid']
 def stats(k,c,W,gate,end):
  q=traces[k]
  assert len(c)==q['n'] and c.max()<=2047 and sha(W)==q['W']
  assert np.array_equal(gate,q['weights'])and np.array_equal(end,q['read14'])
  size=np.bincount(c,minlength=2048).astype(float)
  ineligible=size[0];size[0]=0;m=size/size.sum()
  spread=(np.square(W.astype(np.float32)/255)@m)
  b,a,h,g,rho=gate
  assert a>0
  return dict(teacher=t,scene=sc,method=k,n=len(c),addressed_pct=100*(1.-ineligible/len(c)),channels=int((size>0).sum()),
              active_pairs_pct=100*float(((W>0)@m)@m),mass_W2_pct=100*float(spread@m),
              bias=b,prior=a,cos=h,gain=g,decay=rho,p_stop_cos0=(1-(b+g)/a)/2,p_fire_cos0=(1-b/a)/2,
              dynamic_width=g/(2*a),cos_shift=h/(2*a),terminal_bias=end[0],terminal_address=end[1],
              terminal_adjacent=end[2],terminal_feature=end[3],f=q['feature'],W=q['W'],codes=q['codes'],adj=q['adj'])
 payload=dict(scene=sc,teacher=t,old_n=traces['U14']['n'],new_n=info['n'],coverage_pct=100*info['visibility'],
   siblings=lift['siblings'],observed=lift['observed'],inherited=lift['inherited'],visibility_peak_match=True,visibility_xy_match=True,
   peak_gpu_mib=info['peak_memory'],reserved_gpu_mib=info['peak_reserved'],time_examples=info['time']['train'],
   terminal_examples=info['terminal']['n_fit'],teacher_views=len(info['views']),
   proxy_time_valid=info['time']['valid'],proxy_time_bce=info['time']['bce'],
   proxy_time_same_only=info['time']['bce_same'],proxy_time_static=info['time']['bce_static'],
   proxy_terminal_valid=info['terminal']['n_test'],proxy_terminal_bce=info['terminal']['sphere'],
   proxy_terminal_no_neighbor=info['terminal']['sphere_single'],
   rays=records['U14']['variants']['']['n'],archive_matched=records['U14']['archive_match'],
   model_sha=info['packed'],new_geometry=info['geometry'],stimulus_peak=info['peak'],stimulus_xy=info['xy'])
 return payload,[stats('U14',*load14(sc,t)),stats('U15',c,W,link['weights'],link['read14'])]
if __name__=='__main__':
 for tag in ['lock','extra','pair','refit','precision']:subprocess.run(['sha256sum','--quiet','-c',Z/'checks'/(tag+'.sha256')],cwd=Z,check=True)
 out=[];rows=[]
 for sc,t in itertools.product(S,T):
  if '--partial' in sys.argv and not all((Z/'checks'/f'{sc}_{t}_{k}.json').is_file()for k in ['X15','U15gt','U15pn']):continue
  x,r=compare(sc,t)
  out.append(x);rows.extend(r)
 d=pd.DataFrame(out);p=pd.DataFrame(rows)
 print('tested',len(d),'independent fields, queries',d.rays.sum(),'matches',d.archive_matched.sum())
 if '--ids' in sys.argv:print('verified all raw ID files and ordered membership hashes')
 print(p.groupby('method')[['prior','cos','gain','decay','p_stop_cos0','p_fire_cos0','dynamic_width','cos_shift']].mean().round(4).to_string())
 if '--partial'not in sys.argv:
  assert len(d)==32 and d.rays.sum()==2808 and (d.new_n>d.old_n).all()
  assert p.W.nunique()==64 and p.codes.nunique()==64 and p.f.nunique()==64
  save('fit15.csv',d);save('gates15.csv',p)
