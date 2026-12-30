/* Audit the values on an unaltered secondary control, without altering any scored ID.
 * The worker gate reads Float32; the static reference uses a JS double. */
'use strict';
const crypto=require('node:crypto'),io=require('node:fs');
const source=io.readFileSync(__dirname+'/decode.cjs','utf8');
if(crypto.createHash('sha256').update(source).digest('hex')!=='37c368a54a123fdb7b8d98f6849cc105fa4482b78d079d8b70305a62ba625a2b')throw Error('driver drift');
let raw=source;
for (const [a,b] of [
 ["const branches=['','b','c','m','r'];","const branches=['r'];"],
 ["if(p2>=.5)queue[b++]=j;",'if(p2<.5 && Math.fround(p2)>=.5) console.log(JSON.stringify({seed,j,p2,rounded:Math.fround(p2)})); if(Math.fround(p2)>=.5)queue[b++]=j;'],
 ["console.log(sc,t,condition,rows.length,Math.round(performance.now()-started),'ms')",'']
]){
 if(raw.split(a).length!==2)throw Error('ambiguous substitution');
 raw=raw.replace(a,b)
}
new Function('__dirname','require',raw)(__dirname,require)
