/* Same-model crossover of deployed W+addresses and the 5+4 fitted gate/readout weights.
 * No point alignment across unrelated models. Keep the entire new geometry and frozen f. */
'use strict';
const crypto=require('node:crypto'),io=require('node:fs');
const source=io.readFileSync(__dirname+'/decode.cjs','utf8');
if(crypto.createHash('sha256').update(source).digest('hex')!=='37c368a54a123fdb7b8d98f6849cc105fa4482b78d079d8b70305a62ba625a2b')throw Error('driver drift');
if(process.argv[4]!=='U15')throw Error('U15 only');
const body=`
 const past=require(v14+'/code/web12.cjs').loadSynapse(sc,t);
 const parent=load(dir+'/parent',Int32Array);
 assert.equal(parent.length,n);
 const codes=new Uint16Array(n);
 for(let i=0;i<n;i++){
    const j=parent[i];assert(j>=0&&j<past.codes.length);codes[i]=past.codes[j]
 }
 if(scope==='g'){
   link.read14=past.read14;link.weights=past.weights
 }else if(scope==='t'){
   link.codes=codes;link.W=past.W
 }else throw Error('Invalid combination');
`;
let src=source;
for(const [a,b]of[["const branches=['','b','c','m','r'];","const branches=[scope];"],["const rules={'':raw,b:raw,c:fixedDecay,m:raw,r:staticDecoder()};","const rules={[scope]:raw};"],['const inputHash=sha(f);',body+'\nconst inputHash=sha(f);']]){
 if(src.split(a).length!==2)throw Error('ambiguous substitution');
 src=src.replace(a,b)
}
for(const scope of ['g','t'])new Function('__dirname','require','scope',src)(__dirname,require,scope)
