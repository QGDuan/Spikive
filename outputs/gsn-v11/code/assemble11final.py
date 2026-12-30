"""One JS program for all 3D clouds. Keep only V10's visual codec and SH moment visualization."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
old=root.parent/'gsn-v10/code'
code=root/'code';ray=root/'ray'
def patch():
    arr=(old/'w10arrays.js').read_text()
    arr=arr[:arr.index('const word')]+arr[arr.index('function decodeArrays'):]
    graph=(old/'w10graph.js').read_text()
    feat=graph[graph.index('function features('):graph.index('function makeTeacher(')]
    pulse=(old/'w10pulse.js').read_text()
    syn=pulse[pulse.index('function synapse('):]
    js=arr+(code/'bridge11final.js').read_text()+feat+syn+(code/'spike11.js').read_text()+'\n'
    w=(old/'w10worker.js').read_text()
    w=w.replace('makeTeacher,Pulses,decodeModel','makePure11,features,decodeModel,pooled11')
    w=w.replace("['sam1','sam2','dinov3','radio'].includes(teacher)","/^[a-z0-9]+$/.test(teacher)")
    w=w.replace("+manifest[tag].graph+'/'+manifest[tag].calibration","+(q.file?'original':'rvq')")
    w=w.replace('common.policy=manifest[tag].graph;common.calibration=manifest[tag].calibration;','')
    w=w.replace('const cached=!first','const cached=!q.file&&!first')
    w=w.replace('cached?null:load(tag,first?', 'cached||q.file&&q.file.size===manifest[tag].webBytes?null:load(tag,first?')
    w=w.replace('cached?0:manifest[tag].packed+', "cached?0:(q.file&&q.file.size===manifest[tag].webBytes?0:manifest[tag].packed)+")
    w=w.replace('net=cached||makeTeacher(common,pack);',"""const own=q.file?await native11(q.file,manifest[tag]):null;
  if(own)common.xyz=own.xyz;
  const mode=manifest[tag].mode||'twice';
  net=cached||makePure11({n:common.n,xyz:common.xyz,adj:common.adj,...common.history},
    own?.f||features(pack,common.n,common.order),mode);""")
    w=w.replace('const picks=posePicks(common,gs.patch);','''net.head=net.head||own?.readout||pack.readout;
  check(net.head?.length===264836);
  const head=net.head.slice().buffer;
  const picks=posePicks(common,gs.patch);''').replace('},Object.values(picks).map(v=>v.buffer))','},[head,...Object.values(picks).map(v=>v.buffer)])')
    w=w.replace("engine:net.accelerator?'simd':'js',","engine:'sh',policy:net.stats,head,native:!!own,")
    w=w.replace("const fan=seed", """const pooled=pooled11(net.d.dictionary,out.ids);
   const fan=seed""").replace("...out,seed,teacher:q.teacher","...out,pooled,seed,teacher:q.teacher")
    w=w.replace("synapseMs:performance.now()-stop","synapseMs:performance.now()-stop-pooled.ms")
    assert 'makeTeacher(' not in w and 'confidence' not in js+w
    (ray/'decode11.js').write_text(js+w)
if __name__=='__main__':patch()
