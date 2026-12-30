"""Open only completed 3D predictions, compare them under full optical occlusion, same camera per SAM2 query."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import json,sys,time,os,collections,csv,argparse
from pathlib import Path
H=Path(__file__).resolve().parents[1];O=H.parent;N=O/'gsn-v33';V=O/'gsn-v32'
J=N/'judge';T=Path((_sp_data + '/gsn-v34'))
sys.path.insert(0,str(V/'judge'))
import common32 as c,score
from common32 import digest,rawrows,load,np
torch=score.torch
def csvsave(p,rows):
 p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.part')
 with tmp.open('w',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(p)
@torch.inference_mode()
def measure(s,arm):
 out=H/'metrics'/arm/(s+'.csv')
 if out.exists():return
 src=T/arm/s[2:];p=H/'qa'/arm/'clicks'/s;locked=load(p/'done.json')
 assert digest(p/'pred.npz')==locked['pred'] and digest(src/'sam2.ply')==locked['cloud']
 n=locked['n']; items=collections.defaultdict(list)
 dtu=s not in c.SCENES
 prior=J/('dtu/eval' if dtu else 'runs/deployed/eval')/(s+'.csv')
 for r in rawrows(prior):
  if r.get('mode','dense')!='dense':continue
  if arm.startswith('sense_') and r['method']!='Adaptive':continue
  items[r.get('panel','extended'),int(r['view'])].append(r)
 gcams={k:{v['view']:v for v in load(c.Z/k/'judge/cameras.json')[s]} for k in locked['new']}
 all_m=score.from_ply(src/'sam2.ply',3)
 pipe=score.SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
 bg=torch.zeros(3,device='cuda');cols=torch.zeros(n,3,device='cuda')
 rows=[];masks={}
 with np.load(p/'pred.npz')as z,np.load(J/'references/selected.npz')as refpack:
  for (k,v),records in sorted(items.items()):
   colors={'coverage':np.packbits(np.ones(n,np.uint8))}
   for r in records:
    t=f"{k}_{r['method']}_{r['q']}"
    for label in ['same','repick']:colors[t+'_'+label]=z[t+'_'+label]
   answers=score.project(gcams[k][v],all_m,pipe,bg,cols,colors)
   for r in records:
    m=r['method'];q=int(r['q'])
    t=f"{k}_{m}_{q}";meta=locked['clocks'][t]
    g=locked['new'][k]['points'][q]
    assert all(int(r[f])==g[f] for f in ('x','y','src'))
    assert meta['old']==int(r['seed'])
    ref=refpack[r['ref_sha']];assert digest(ref)==r['ref_sha']
    w,h=int(r['width']),int(r['height']);ref=score.bits(ref,w*h)
    assert int(ref.sum())==int(r['tp'])+int(r['fn'])
    group='DTU' if dtu else ('TT' if s in c.SCENES[:6]else 'Mip')
    row=dict(group=group,scene=s,panel=k,method=m,q=q,source=int(r['source']),name=r['name'],src=g['src'],x=g['x'],y=g['y'],
       view=v,w=w,h=h,ref=r['ref_sha'],refarea=int(ref.sum()),**meta)
    cov=score.bits(answers['coverage'],w*h)
    row.update(old_iou=float(r['iou']),old_precision=float(r['precision']),old_recall=float(r['recall']),old_coverage=float(r['coverage']),
               old_fp=int(r['fp']),old_fn=int(r['fn']),old_tp=int(r['tp']),old_mask=r['pred_sha'])
    for lab in ('same','repick'):
     a=answers[t+'_'+lab];x=score.bits(a,w*h)
     masks[t+'_'+str(v)+'_'+lab]=a
     assert not (x&~cov).any()
     tp=int((ref&x).sum());fp=int(x.sum())-tp;fn=int(ref.sum())-tp
     vals=dict(iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
       coverage=int((ref&cov).sum())/max(1,tp+fn),fp=fp,fn=fn,tp=tp,mask=digest(a))
     row.update({lab+'_'+k_:v_ for k_,v_ in vals.items()})
    rows.append(row)
 f=p/'rendered.npz';np.savez_compressed(f,**masks)
 csvsave(out,rows)
 print(s,len(rows),*[round(np.mean([r[l+'_iou'] for r in rows if r['method']==mm and not r['source']]),5) for mm in (['Adaptive'] if arm.startswith('sense_') else ['W14','Adaptive'])for l in ['old','same','repick']],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('scenes',nargs='+');a.add_argument('--arm',default='surface');a.add_argument('--follow',action='store_true')
 x=a.parse_args();torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.20)
 pending=x.scenes.copy()
 while pending:
  for s in pending.copy():
   if (H/'qa'/x.arm/'clicks'/('d_'+s)/'done.json').exists():
    measure('d_'+s,x.arm);pending.remove(s);torch.cuda.empty_cache()
  if not x.follow:break
  if pending:time.sleep(3)
