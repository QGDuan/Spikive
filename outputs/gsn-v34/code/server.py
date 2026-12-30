from pathlib import Path
H=Path(__file__).resolve().parents[1];L=H.parents[1]/'local-gsn'
f=L/'serve.cjs';t=f.read_text()
if 'gsn-v34' not in t:
 (H/'code/serve.before.cjs').write_text(t)
 t=t.replace("'gsn-v32','gsn-v33']","'gsn-v32','gsn-v33','gsn-v34']").replace("res.gsnRelease==='gsn-v33'?decode33","['gsn-v33','gsn-v34'].includes(res.gsnRelease)?decode33")
 assert t.count('gsn-v34')==2
(H/'code/serve.after.cjs').write_text(t)
t=t.replace('__dirname',repr(str(L))).replace("require('./v", "require('"+str(L)+"/v")
t=t.replace("process.argv.includes('--stage-v33')","true").replace("18733","18734").replace("preview33?'../outputs/gsn-v33/studio/ray'","preview33?'../outputs/gsn-v34/ray'")
t=t.replace("preview33?'gsn-v33'","preview33?'gsn-v34'")
(H/'code/preview.cjs').write_text(t)
