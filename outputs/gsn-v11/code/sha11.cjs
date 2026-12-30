// Round-trip IDs for exported web PLYs. A renamed file matches by its contents.
const {decodeArrays,poseModel,features}=require('../ray/decode11.js'),{modelBlob11}=require('../ray/model11.js');
const fs=require('node:fs'),z=require('node:zlib'),c=require('node:crypto');
const dir=__dirname+'/../ray/data10/',manifest=require(dir+'manifest.json');
function digest(b){return c.createHash('sha256').update(b).digest('hex')}
function get(key){
 const m=manifest[key],b=Buffer.concat(m.parts.map(f=>fs.readFileSync(dir+f)));
 if(m.sha!==digest(b))throw Error(key);
 const x=decodeArrays(m,z.inflateSync(b));
 return x
}
(async()=>{
 const rows={};
 for(const key of Object.keys(manifest).filter(k=>manifest[k].mlpSha)){
  const [s,t]=key.split('-'),m=manifest[key];
  const base=get(s+'-gs'),g=poseModel(base,get(key+'-pose')),pack=get(key);
  const f=features(pack,m.n,base.order);
  if(digest(pack.readout)!==m.mlpSha)throw Error('head');
  const b=await modelBlob11(g,f,s,t,m,pack.readout);
  const offset=b.size-m.n*93*4-264836;
  if(!(await b.slice(0,offset).text()).endsWith('end_header\n'))throw Error('header');
  const h=c.createHash('sha256');
  for await(const part of b.stream())h.update(part)
  rows[key]={pack:m.sha,bytes:b.size,sha:h.digest('hex'),offset};
  console.log(key,b.size)
 }
 if(new Set(Object.values(rows).map(v=>v.sha)).size!==32)throw Error('missing');
 fs.writeFileSync(__dirname+'/../metrics/web11_sha.json',JSON.stringify(rows,null,1));
})().catch(e=>{console.error(e);process.exitCode=1})
