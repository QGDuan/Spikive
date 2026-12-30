from select8 import *
def inference(name,native,limit=None):
 key=name+('_native'if native else '')
 dest=MODELS/key
 stop=np.fromfile(dest/'stop.bin','<f4')
 assert stop.size==417 and j.digest(stop)==json.loads((dest/'stop.json').read_text())['sha256']
 for sc in plan:
  z=open_scene(sc,name,native)
  meta=json.loads((dest/f'surface_{sc}.json').read_text())
  assert meta['semantics']==z.frozen_sha and meta['graph']==j.digest(z.p.remote)
  old=z.params.get('joint',np.zeros_like(stop))
  raw=z.prompts
  if limit!='stop':sel=Selector(z,dest)
  for phase in ['base','stop','sel','split']:
   if limit and phase not in limit:continue
   if phase=='base' and not native:continue
   title=key+('_'+phase if not native or phase!='split'else '')
   if name.endswith(('_refine','_prompt')):
    if phase!='split':continue
    title=key
   z.prompts=sel if phase in ('sel','split')else raw
   use=phase in ('stop','split')
   z.params['joint']=stop if use else old
   if native and not use:run(z,title,False,mode=6)
   else:run(z,title)
  del z;gc.collect()
if __name__=='__main__':inference(sys.argv[1],'native'in sys.argv,sys.argv[3] if len(sys.argv)>3 else None)
