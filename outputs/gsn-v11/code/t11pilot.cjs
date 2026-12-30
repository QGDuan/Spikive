// Run only the archived model with PLY vertex prompts. No image prompts, camera table or evaluation data.
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),zlib=require('node:zlib');
const base=path.resolve(__dirname,'../../gsn-v10/ray');
const {prepare,decodeArrays,poseModel,makeTeacher}=require(base+'/decode9.js'),M=require(base+'/data10/manifest.json');
const [sc,t,dir]=process.argv.slice(2),tag=sc+'-'+t,m=M[tag];
const check=(ok,msg)=>{if(!ok)throw new Error(msg)};
const sha=x=>crypto.createHash('sha256').update(x).digest('hex');
function get(k,fields){
 const meta=M[k],packed=Buffer.concat(meta.parts.map(s=>fs.readFileSync(base+'/data10/'+s)));
 check(sha(packed)===meta.sha,k);
 const map=Object.fromEntries(fields.map(f=>[f,meta.map[f]]));
 check(fields.every(k=>!k.startsWith('pick')),'disallowed field');
 return decodeArrays({...meta,map},zlib.inflateSync(packed));
}
const start=performance.now();
const g=get(sc+'-gs',['order','shape','range','xyz0','xyz1','xyz','dcrange','dc','shbooks','shcodes']);
const geo=get(sc+'-geo',['adj','confidence','surface']);
const patch=get(tag+'-pose',['shapeRun','shapeVal','xyzRun','xyzVal','dcRun','dcVal']);
const d=get(tag,['stats','books','codes','label','views','tokens','stop','reliability']);
const common=prepare(geo,g.order,[]);
common.xyz=poseModel(g,patch).xyz;
common.policy=m.graph;
common.calibration=m.calibration;
check(common.n===m.n&&m.graph==='S'&&m.calibration==='CA','model');
const net=makeTeacher(common,d);
check(net.accelerator,'WASM-SIMD required');
const init=performance.now()-start,buf=fs.readFileSync(dir+'/seeds');
const prompts=new Int32Array(buf.buffer,buf.byteOffset,buf.length/4),row=new BigInt64Array(prompts.length+1);
const out=fs.openSync(dir+'/ids','wx'),seen=new Uint32Array(m.n);
let sum=0;const clk=performance.now();
for(let i=0;i<prompts.length;i++){
 const seed=prompts[i],{ids}=net.predict(seed);
 check(ids[0]===seed,'seed');
 for(let j=0;j<ids.length;j++){
  const k=ids[j];check(k>=0&&k<m.n&&seen[k]!==i+1,'duplicate or invalid ID');seen[k]=i+1;
 }
 check(fs.writeSync(out,ids)===ids.byteLength,'short write');
 sum+=ids.length;row[i+1]=BigInt(sum);
 if(i+1===64||((i+1)&511)===0)console.log(sc,t,i+1,(sum/(i+1)).toFixed(1),'ids',(performance.now()-clk).toFixed(1),'ms',new Date().toTimeString().slice(0,8))
}
fs.closeSync(out);fs.writeFileSync(dir+'/row',row);
const digest=(n,data,row)=>{
 const header=new Uint32Array(n+3);header[0]=n;header[1]=data.length;
 if(row)header.set(row,2);else for(let k=0;k<=n;k++)header[2+k]=12*k;
 return crypto.createHash('sha256').update(header).update(data).digest('hex');
};
const proof={scene:sc,teacher:t,n:m.n,engine:'WASM-SIMD',graph:m.graph,calibration:m.calibration,
 local:digest(m.n,net.d.local),relay:digest(m.n,net.d.relay,net.d.row),Ply:m.plySha,asset:m.sha,
 worker:sha(fs.readFileSync(base+'/decode9.js')),stop:sha(d.stop),reliability:sha(d.reliability),
 init_ms:init,predict_and_write_ms:performance.now()-clk};
fs.writeFileSync(dir+'/proof.json',JSON.stringify(proof));
