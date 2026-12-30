/* Repeat the original native experiment with the same frozen inputs but recomputed W. */
'use strict';
const crypto=require('node:crypto'),io=require('node:fs');
const source=io.readFileSync(__dirname+'/decode.cjs','utf8');
if(crypto.createHash('sha256').update(source).digest('hex')!=='37c368a54a123fdb7b8d98f6849cc105fa4482b78d079d8b70305a62ba625a2b')throw Error('driver drift');
if(process.argv[4]!=='U14')throw Error('U14 only');
const body=`
 const old=link,stem=dir+'/learn/srisk8/'+teacher;
 const gate=JSON.parse(fs.readFileSync(dir+'/models/time12/'+teacher+'.json'));
 const end=JSON.parse(fs.readFileSync(dir+'/models/end14/'+teacher+'.json'));
 link={W:load(stem+'.aff',Uint8Array),codes:load(stem+'.idx',Uint16Array),weights:gate.w,read14:end.sphere};
 assert.equal(sha(link.codes),sha(old.codes));
 assert.deepEqual(link.weights,old.weights);assert.deepEqual(link.read14,old.read14);
 let L1=0,Lmax=0,nchanged=0;
 for(let j=0;j<link.W.length;j++){
   const delta=Math.abs(old.W[j]-link.W[j]);
   if(delta){nchanged++;L1+=delta;Lmax=Math.max(Lmax,delta)}
 }
 fs.writeFileSync(dir+'/drift.json',JSON.stringify({L1,Lmax,nchanged,n:link.W.length,archived:sha(old.W),repeat:sha(link.W)}));
`;
let src=source;
for(const [a,b]of[["const branches=['','b','c','m','r'];","const branches=[''];"],['const inputHash=sha(f);',body+'\nconst inputHash=sha(f);']]){
 if(src.split(a).length!==2)throw Error('ambiguous substitution');
 src=src.replace(a,b)
}
new Function('__dirname','require',src)(__dirname,require)
