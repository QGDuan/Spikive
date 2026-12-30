"""Read-only release and quantitative cross-check. No camera, reference or prompt may silently go missing."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from release import *
import pandas as pd
import urllib.parse as url
M=T/'metrics'
def data(name):return pd.read_csv(M/name)
def same(a,b):np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=1e-12,rtol=0.)
def locks():
 for root,manifests in [(T,['metrics/optics.lock','metrics/light.lock','metrics/reserve.lock','study/plan.sha256']),
 (T/'judge',['evidence.sha256']),(T/'free',['qa/evidence.sha256']),(T/'calibration',['evidence.sha256']),(T/'receiver',['evidence.sha256'])]:
  subprocess.run(['sha256sum','--quiet','-c',*manifests],cwd=root,check=True)
 leak=js(T/'judge/leak-audit.json')
 assert leak['encoder_grids']==420 and not any(leak[k]for k in ['prior_xy_intersection','prior_rows','trained_orig','trained_repick'])
 assert js(T/'receiver/decision.json')==dict(small_precision=True,small_iou=True,large_recall=False,passed=False)
 for path,info in js(T/'qa/preview-archive.json').items():
  assert (T/path).resolve()==Path(info['archive']) and files(T/path)==info['files']
 assert '8/8 original W14 files' in (T/'qa/origin-final.log').read_text()
 assert js(T/'release.json')==js(release/'release.json')
 assert files(release/'initial/ray')==js(release/'initial/release.json')['sha']
 print('PASS frozen training inputs, held cameras, evaluation and initial package')
def light():
 d=data('color/held.csv')
 assert len(d)==80 and d.groupby('scene').size().eq(4).all()
 L=Path((_sp_data + '/spikive-v31'))
 for name in ['rgb','final']:
  frame=data(name+'/held.csv');assert set(frame['hash'])==set(d['hash'])
  same(frame.set_index('hash').sort_index().old_psnr,d.set_index('hash').sort_index().old_psnr)
 for s in d.scene.unique():
  p=L/'color'/s/'sam2.ply';meta=js(p.with_suffix('.json'))
  prev=L/'final'/s/'sam2.ply'
  assert digest(p)==meta['ply_sha']==js(T/f'studio/proof/optical/{s}.json')['ply']
  assert digest(prev)==meta['parent']
  assert not set(d[d.scene==s]['view']).intersection(js(prev.with_name('train.json'))['train'])
  def mem(f):return np.memmap(f,dtype='<u4',mode='r',offset=meta['header'],shape=(meta['n'],110))
  a,b=mem(prev),mem(p)
  for part in [slice(0,6),slice(9,None)]:assert np.array_equal(a[:,part],b[:,part])
 print('PASS 20 PLY × 107 bit-identical non-DC columns, 80 held cameras, PSNR',d.old_psnr.mean(),d.new_psnr.mean(),flush=True)
def check():
 a=data('links.csv');keys=['panel','scene','i']
 assert a.scene.nunique()==28 and len(a)==220 and not a.duplicated(keys).any() and a.views.sum()==398
 assert a[a.group=='N'].shape[0]==18 and a[a.group=='N'].scene.nunique()==7
 gal=data('atlas/index.csv')
 assert len(gal)==398 and not gal.duplicated(keys+['view']).any()
 for f in gal.image.unique():assert (M/'atlas'/f).stat().st_size>5000
 for r in a.to_dict('records'):
  for arm,mode in [('W14','w14'),('V30Stable','v30stable' if r['scene'].startswith('d_')else 'w14'),('V30Observed','free'),('V31','v31'),('V31R','v31r'),('V31C','v31c')]:
   link=url.urlsplit(r[arm+'_url'])
   assert link.netloc=='127.0.0.1:8793'
   assert dict(url.parse_qsl(link.query))==dict(teacher='sam2',decoder=mode,**{k:str(r[k])for k in ['scene','view','x','y']})
 t=data('liveC/query.csv').rename(columns={'q':'i'})
 b=data('hot/cpu.csv').rename(columns={'q':'i'})
 assert len(t)==1100 and len(b)==880 and len(js(M/'liveC/multi.json'))==28
 idx=keys+['mode']
 assert not b.duplicated(idx).any() and not t.duplicated(idx).any()
 x=b.merge(t,on=idx,validate='1:1');assert len(x)==660 and x.sha_x.eq(x.sha_y).all()
 f=data('projection/production.csv')
 assert len(f)==3090 and f.source.sum()==1100 and not f.duplicated(idx+['view']).any()
 f=f.merge(t,on=idx,validate='m:1',how='left')
 assert f.sha.eq(f.member_sha).all()
 d=data('results28.csv').set_index('scene').sort_index()
 for mode in ['V31','V31C','V31R']:
  p=f[(f['mode']==mode)&(f.source==0)]
  assert len(p)==398
  raw=p.groupby(keys).iou.mean().sort_index()
  same(raw,a.set_index(keys)[mode].sort_index())
  means=raw.loc['main'].groupby('scene').mean()
  same(means,d[mode])
  if mode!='V31R':
   recall=p[p.panel=='main'].groupby(keys).recall.mean().groupby('scene').mean().mean()
   diag=data('touch'+('C'if mode=='V31C'else'')+'.csv')
   same(recall,diag.iloc[0].hit)
  print('PASS',mode,len(raw),'clicks',len(p),'transfers',means.mean())
 for k in ['V30Observed','V30New','V31','W14','V30Stable']:
  diff=d.V31C-d[k];q=np.percentile(np.random.default_rng(3109).choice(diff.values,size=(10000,len(diff))).mean(1),[2.5,97.5])
  print('V31C -',k,' pp',round(diff.mean()*100,3),(100*q).round(3),'positive',int((diff>0).sum()))
 print('PASS release × 1100 HTTP, 28 compound queries, 880 timed queries, 3090 projections, 398 images, 1320 URL parameters')
if __name__=='__main__':
 test()
 locks()
 check()
 light()

