"""Published expanded W14, exact physical selection vs independent offline replay."""
from aggregate34 import *
def check():
 active=set(read(H/'qa/selection.json')['selected']);result=[]
 for f in sorted((H/'gold/expanded').glob('d_*.json')):
  v=read(f);tag=v['tag'];s=tag[2:];d=H/'current'/tag;meta=read(d/'sam2.json')
  assert v['geometry']==meta['geometry_sha']and v['net']==read(H/'identity/gsn-v34'/(tag+'.json'))['sha']
  history=read(H/'qa/surface/clicks'/tag/'done.json')
  for r in v['rows']:
   p=r['panel'];q=r['q']
   if p=='legacy':
    a=X/'pred'/('v34' if tag in active else'v33')/s
    b=[e for e in read(a/'lock.json')['events']if e['q']==q and e['method']=='W14'][0]
    hit=b['hit'];seed=b['seed']
    with np.load(a/'masks.npz')as z:x=z[f'W14_{q}']
   else:
    key=f'{p}_W14_{q}';c=history['clocks'][key]
    if tag in active:
     hit,seed=c['hit'],c['seed']
     with np.load(H/'qa/surface/clicks'/tag/'pred.npz')as z:x=z[key+'_repick']
    else:
     hit,seed=c['old_hit'],c['old']
     with np.load(N/'judge/runs/deployed'/p/(tag+'_sam2_W14.npz'))as z:x=z['picked'][q]
   result.append(dict(scene=tag,panel=p,q=q,src=r['view'],x=r['x'],y=r['y'],browser_pick=p=='extended',hit=r['hit'],seed=r['seed'],match_hit=r['hit']==hit,match_seed=r['seed']==seed,
     selected=r['lit'],match_count=r['lit']==int(np.unpackbits(x).sum()),match_mask=hashlib.sha256(x.tobytes()).hexdigest()==r['sha'],sha=r['sha'],ms=r['ms'],forced=r.get('forced',0)))
 df=pd.DataFrame(result);df.to_csv(H/'gold/expanded.csv',encoding='utf-8-sig',index=False)
 print(df.groupby('panel')[['match_hit','match_seed','match_count','match_mask','browser_pick']].sum(),df[df.hit<0].scene.tolist())
 mis=df[~df[['match_hit','match_seed','match_count','match_mask']].all(axis=1)]
 if len(mis):print(mis.to_string(index=False))
 assert len(df)==179 and df.browser_pick.sum()==104 and len(mis)==0
if __name__=='__main__':check()
