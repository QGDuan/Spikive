"""Instrument U20 without changing its pulse or U21 baseline."""
from pathlib import Path
d=Path(__file__).parent;old=d.parent.parent/'gsn-v21/code'
a=(old/'base21.cjs').read_text()
assert a.count('const src=fs.')==1
a=a.replace('const src=fs.','const src=fs.').replace('closed21(j){return done','firing22,closed21(j){return done')
src=a.index('\nfunction sha')
a=a[:src-1]+""".replace("function predict(seed){","const firing22=new Uint8Array(n),flush22=gate.flush; gate.flush=function(j){const status=flush22(j);firing22[j]=status;return status};function predict(seed){");"""+a[src:]
(d/'base22.cjs').write_text(a)
a=(old/'relay.cjs').read_text().replace("require('./base21.cjs')","require('./base22.cjs')").replace('module.exports={field,sha};','module.exports={field,sha,prepare,attach};')
a=a.replace("C=read(dir,'support21',Uint8Array)","C=m.model21?read(dir,'support21',Uint8Array):null").replace('assert.equal(sha(C),','if(C)assert.equal(sha(C),')
(d/'prior.cjs').write_text(a)
main=(old/'field21.cjs').read_text().split('if(require.main===module)')[1]
s='if(hits!==null)fs.writeFileSync(hits,contact(seed));'
assert main.count(s)==1
main=main.replace(s,s+"""
       if(net.raster22&&tag==='U22'){
         for(const [name,arr] of Object.entries(net.raster22))
             fs.appendFileSync(dir+'/'+name+'.bits',arr);
       }""")
(d/'field22.cjs').write_text((d/'recurrent.cjs').read_text()+'\nif(require.main===module)'+main)
