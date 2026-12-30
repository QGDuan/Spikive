/* Preserve the locked U14/U15 driver and its event checks. The two interventions
 * are the shipped V14 gate with posterior-only eligibility and no terminal (p),
 * or V14 without same-address distal edges (n). */
'use strict';
const crypto=require('node:crypto'),fs0=require('node:fs');
const driver=fs0.readFileSync(__dirname+'/decode.cjs','utf8');
if(crypto.createHash('sha256').update(driver).digest('hex')!=='37c368a54a123fdb7b8d98f6849cc105fa4482b78d079d8b70305a62ba625a2b')throw Error('locked driver changed');
let substituted=driver;
for (const [from,to] of [
 ["const branches=['','b','c','m','r'];","const branches=['p','n'];"],
 ["const rules={'':raw,b:raw,c:fixedDecay,m:raw,r:staticDecoder()};","const rules={p:raw,n:raw};"],
 ["{n,xyz,adj,...link,read14:k==='b'?[-1,0,0,0]:link.read14},f,k==='m'?'same-odds':'learned-odds'","{n,xyz,adj,...link,disableFar:k==='n',read14:k==='p'?[-1,0,0,0]:link.read14},f,k==='p'?'posterior-odds':'learned-odds'"],
 ["if(k==='b')assert.equal(e.terminal,0)","if(k==='p'){assert.equal(e.terminal,0);assert.equal(e.cross,0);assert.equal(e.wait,0)}"]
]) {
 if(substituted.split(from).length!==2)throw Error('ambiguous substitution');
 substituted=substituted.replace(from,to)
}
new Function('__dirname','require',substituted)(__dirname,require);
