"""Stage a single offline workbench. No mutation of active files or shared inodes."""
from pack import *
import pandas as pd
L=H.parents[1]/'local-gsn';C=H/'current';S=H/'studio';R=H/'ray'
def mirror(src,dst):
 if dst.exists():
  if dst.samefile(src):return
  dst.unlink()
 dst.parent.mkdir(exist_ok=True,parents=True)
 os.link(src,dst)
def field(tag,proof):
 s=tag[2:];d=C/tag;d.mkdir(exist_ok=True,parents=True);head=N/'current'/tag
 src=T/proof['arm']/s;info=read(src/'sam2.json');arm=T/'surface'/s
 assert proof['sha']==info['ply_sha']==filehash(src/'sam2.ply')
 if not (d/'sam2.ply').exists() or filehash(d/'sam2.ply')!=info['ply_sha']:
  temp=d/'sam2.pending'
  shutil.copyfile(src/'sam2.ply',temp);assert filehash(temp)==info['ply_sha'];temp.replace(d/'sam2.ply')
 readout=read(H/'qa/features'/(s+'.json'))
 assert readout['feature']==info['feature_sha'] and readout['checked']==info['n']
 for i in ['basis.npz','input.json']:mirror(head/i,d/i)
 for i in ['surface.i32','seed_w14.i32']:mirror(H/'parts'/tag/i,d/i)
 for f in ['parent.i32','done.json']:
  shutil.copyfile(arm/f,d/('v33.i32' if f=='parent.i32' else 'training.json'))
 if proof['arm']=='sensor':shutil.copyfile(src/'done.json',d/'sensor.json')
 info.update(scene=s,field_role='Frozen FHGS inherited by optical split. Decoder uses the existing per-scene raw SAM2 address bank.',
  base=read(head/'sam2.json')['ply_sha'],parent_v33=filehash(d/'v33.i32'),steps=proof['pack']['totalSteps'])
 write(d/'sam2.json',info)
def publish_files(selected):
 C.mkdir(exist_ok=True)
 assert (L/'current').resolve()!=R,'Never modify a published site'
 scores=pd.read_csv(H/'metrics/by_scene.csv');scores=scores[scores.batch!='extra']
 old=N/'ray';db=read(old/'bench33.json')
 a=json.loads(manifest.splitlines()[0][13:-1])
 required=set()
 for i in old.rglob('*'):
  k=i.relative_to(old)
  if not i.is_file() or k.parts[0] in ['boot33.js','bench33.json','play29.js','parents33','data33']:continue
  mirror(i,R/k);required.add(k)
 for d in sorted((N/'current').iterdir()):
  tag=d.name
  if tag not in selected:
   if (C/tag).exists():
    assert (C/tag).is_symlink()and (C/tag).resolve()==d
   else:(C/tag).symlink_to(d,target_is_directory=True)
   if tag not in a['surfaces']:continue
   pack=a['surfaces'][tag]
   src=old
  else:
   if (C/tag).is_symlink():(C/tag).unlink()
   src=H/'parts';proof=read(src/tag/'proof.json')
   assert proof['scene']==tag and not proof['diff'],(tag,proof['diff'])
   field(tag,proof);pack=proof['pack']
   a['surfaces'][tag]=pack
   a['packs'][tag].update(geometrySha=pack['geometrySha'],sha=pack['sha'])
   db['surfaces'][tag]=pack['geometrySha']
   db['parents'][tag]=pack['parentSha'];db['seeds'][tag]=pack['w14Sha']
   block=scores[scores.scene==tag];assert len(block)==4
   for entry in block.itertuples(index=False):
    rec=db['scenes'][tag][entry.method]
    assert (entry.points,entry.views)==(rec['points'],rec['views']),(tag,entry,rec)
    assert abs(entry.old_iou-rec['iou'])<1e-6,(tag,entry.old_iou,rec)
    rec.update(iou=entry.repick_iou,recall=entry.repick_recall,p50=entry.p50)
  for bundle in [pack,pack.get('parentTable')]:
   if not bundle:continue
   for name in bundle['parts']:
    path=Path(bundle['dir'])/name;mirror(src/path,R/path);required.add(path)
 for f in ['parents33','data33']:
  for item in (R/f).glob('*.bin'):
   if item.relative_to(R) not in required:item.unlink()
 write(R/'bench33.json',db)
 write(R/'boot33.js','window.GSN29='+json.dumps(a,ensure_ascii=False,separators=(',',':'))+';\n'+'\n'.join(manifest.splitlines()[1:]))
 script=(old/'play29.js').read_text()
 # Retain each DTU reference camera's own K. Only the photo-backed pinhole indices are rescaled.
 script=script.replace("const calibrated=!!m.intrinsic32;", "const calibrated=!!m.intrinsic32;")
 script=script.replace("'8,000 步 · '+catalog[scene()].length+' 个参考机位'", "m.totalSteps?'累计 '+format(m.totalSteps)+' 步 · '+format(m.trainViews)+' 个训练机位 · 逐帧标定':'8,000 步 · '+catalog[scene()].length+' 个参考机位'")
 script=script.replace('normalizedK:m.intrinsic32,referenceK:',"normalizedK:m.intrinsic32||camera().K.map((v,i)=>v/camera().size[i%2]),referenceK:")
 script=script.replace('if(calibrated)cloud.dataset.intrinsic32=JSON.stringify(m.intrinsic32);',"""if(calibrated)cloud.dataset.intrinsic32=JSON.stringify(m.intrinsic32);
 else if(m.parentSha)cloud.dataset.cameraMode='per-view';""")
 script=script.replace("['intrinsic32','optics','geometrySha'", "['cameraMode','intrinsic32','optics','geometrySha'")
 write(R/'play29.js',script)
 write(H/'qa/selection.json',dict(selected=sorted(selected),unchanged=sorted(set(db['scenes'])-set(selected))))
def checks():
 d=S/'checks';d.mkdir(parents=True,exist_ok=True);(S/'work').mkdir(exist_ok=True)
 for name in ['base.cjs','bench33.cjs','scenes.cjs','pins33.cjs','layout.cjs','w14.cjs','transitions33.cjs','assets33.cjs']:
  txt=(N/'studio/checks'/name).read_text().replace("18733","18734").replace("'gsn-v33'","'gsn-v34'")
  if name=='bench33.cjs':
   txt=txt.replace("A.equal(JSON.parse(info.intrinsic32).length,4);A.ok((await p.textContent('#opticsNote29')).includes('16,000'))", """const m=await p.evaluate(s=>GSN29.surfaces[s],scene);if(m.group==='DTU'){A.equal(info.cameraMode,'per-view');A.equal(m.totalSteps,10400)}else{A.equal(JSON.parse(info.intrinsic32).length,4);A.ok([16000,18400].includes(m.totalSteps))}A.ok((await p.textContent('#opticsNote29')).includes(m.totalSteps.toLocaleString('en-US')))""")
   txt=txt.replace('A.equal(tables.length,12)','A.equal(tables.length,20)')
  if name=='assets33.cjs':
   txt=txt.replace('Object.keys(db.parents).length,12','Object.keys(db.parents).length,20')
   txt=txt.replace("A.equal(m.checkpoint,'accurate');A.equal(m.totalSteps,16000);","A.equal(m.totalSteps,m.checkpoint==='accurate'?16000:m.group==='DTU'?10400:18400);")
   txt=txt.replace('A.equal(m.intrinsic32.length,4);',"""if(m.group==='DTU'){A.ok(!m.intrinsic32);for(const c of GSN29.catalog[sc])A.equal(c.K.length,4)}else A.equal(m.intrinsic32.length,4);""")
   txt=txt.replace('A.equal(info.binding.count,12);A.equal(info.accurate.count,12);A.equal(info.long.count,8);',"A.equal(info.binding.count,20);A.equal((info.accurate?.count||0)+info.refit.count,20);")
  write(d/name,txt)
if __name__=='__main__':
 import summary
 summary.summary(False)
 base={s for s,m in db0['surfaces'].items()if m['group']=='DTU'}
 if 'all'in sys.argv:base=set(db0['surfaces'])
 elif 'test'in sys.argv:base.update(p.parent.name for p in (H/'parts').glob('d_*/proof.json'))
 publish_files(base);checks()
 print('Staged',len(base),'updated scenes,',len(list(C.iterdir())),'total')
