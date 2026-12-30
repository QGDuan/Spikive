"""After lock: distinguish adjacency intervention from full retraining, and conserve all contacted receivers."""
from inputs import *
from pathlib import Path
for s in names:
 if len(sys.argv)>1 and s not in sys.argv:continue
 if (HERE/f'edge/{s}.json').is_file():continue
 data=selected(s);qs=data['queries'];inputs=[r['hit']for r in qs if r['hit']>=0]
 t=time.monotonic()
 while not(K/f'ready/d_{s}.json').is_file():
  if time.monotonic()-t>900:raise RuntimeError('missing stride receipt')
  time.sleep(4)
 f=node(HERE/'geometry.cjs',s,input=inputs)
 assert f['n']==data['n']and f['scene']==data['tag']
 for mode in ('stride','edge','cover'):
  previous=iter(f[mode]['events']);events=[];masks={}
  for r in qs:
   q=r['q'];seed=r['hit']
   if seed<0:
    empty=np.packbits(np.zeros(f['n'],'u1'))
    info=dict(q=q,hit=-1,seed=-1,selected=0,events={},waves=[],order=sha(np.zeros(0,'u1')),member_sha=sha(empty),contact_sha=sha(empty),ms=0.)
    array=touch=empty
   else:
    info=next(previous);array=np.frombuffer(base64.b64decode(info.pop('mask')),dtype='u1');touch=np.frombuffer(base64.b64decode(info.pop('touch')),dtype='u1')
    assert sha(array)==info['member_sha']and sha(touch)==info['contact_sha']
    assert int(np.unpackbits(array).sum())==info['selected']and int(np.unpackbits(touch).sum())==info['events']['touched']
    assert info['seed']==seed
    info.update(q=q,hit=seed)
   masks[f'W14_{q}']=array;masks[f'hit_{q}']=touch
   events.append(info)
  f[mode]['events']=events
  savez(T/f'intervention/{s}/{mode}.npz',**masks)
 save(HERE/f'edge/{s}.json',f)
 print('adjacency',s,'sec',round(time.monotonic()-t,1),'changed',f['changed'],flush=True)
