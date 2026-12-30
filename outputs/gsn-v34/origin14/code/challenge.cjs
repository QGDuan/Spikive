'use strict';
// Independent historical 3D seeds, additional image rays, and a stress test of quantization changes.
const fs=require('node:fs'),P=require('node:path'),z=require('node:zlib'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const R=P.resolve(__dirname,'..'),O=P.dirname(P.dirname(R)),old=O+'/gsn-v14/ray',dir=process.argv[2]||R+'/models',out=process.argv[3]||R+'/challenge';
const read=p=>fs.readFileSync(p,'utf8'),json=p=>JSON.parse(read(p)),lib=require(old+'/decode12.js');
const b=JSON.parse(read(old+'/boot12.js').trim().slice(12,-1)),packs=json(dir+'/learned.json');
const seeds=json(O+'/gsn-v33/judge/legacy/seeds.json');
fs.mkdirSync(out,{recursive:true});
function get(key,fit=false){
 const m=(fit?packs:b.packs)[key],path=fit?dir:old;
 const buf=Buffer.concat(m.parts.map(f=>fs.readFileSync(path+'/data10/'+f)));
 A.equal(sha(buf),m.sha);return lib.decodeArrays(m,new Uint8Array(z.inflateSync(buf)));
}
const result=[];
function test(s){
 const k=s+'-sam2',g=get(s+'-gs'),shared=lib.prepare(get(s+'-geo'),g.order,b.catalog[s]),patch=get(k+'-pose');
 const xyz=lib.poseModel(g,patch).xyz,picks=lib.posePicks(shared,patch),n=packs[k+'-syn'].n;
 const f=lib.vector12(get(k),n,g.order).f,tag=k+'-syn';
 function build(fit){
  const l=lib.unpackSynapse12(get(tag,fit),n,g.order,(fit?packs:b.packs)[tag]);
  const net=lib.makePure11({n,xyz,adj:shared.adj,topology:shared.topology,...l},f,'learned-odds');
  net.finish();return {net,l}
 }
 const x=build(true),y=build(false);
 const changed=new Set();
 for(let i=0;i<x.l.W.length;i++)if(x.l.W[i]!==y.l.W[i])changed.add(Math.floor(i/2048));
 const seen=new Set();const chunks=[];
 function compare(group,id,q,view=-1,u=-1,v=-1){
  const a=x.net.predict(id),c=y.net.predict(id);
  const pred=Buffer.from(Uint32Array.from(a.ids).buffer),ref=Buffer.from(Uint32Array.from(c.ids).buffer);
  seen.add(id);
  if(group==='legacy')chunks.push(pred);
  const A1=new Set(a.ids);let hit=0;for(const z of c.ids)if(A1.has(z))hit++;
  result.push({scene:s,group,q,seed:id,view,u,v,address:x.l.codes[id],n:a.ids.length,prior:c.ids.length,order:pred.equals(ref),events:JSON.stringify(a.events)===JSON.stringify(c.events),iou:hit/(a.ids.length+c.ids.length-hit||1),sha:sha(pred)});
 }
 for(const q of seeds[s])compare('legacy',q.seed,q.q,q.src,q.x,q.y);
 fs.writeFileSync(out+'/'+s+'.ids',Buffer.concat(chunks));
 // Uniform pixel draws across available calibrated cameras, before reading the historical prediction.
 let state=141208;const random=n=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return Math.floor(state*n/4294967296)};
 for(let i=0,j=0;i<64&&j<2048;j++){
  const v=b.catalog[s][j%b.catalog[s].length],w=v.size[0],h=v.size[1],u=random(w),p=random(h),id=picks[v.view][p*w+u];
  if(id>=0&&id<n&&!seen.has(id))compare('ray',id,i++,v.view,u,p);
 }
 if(process.argv[4]){
  const alt=json(process.argv[4]).filter(x=>x.scene===s&&x.group==='changed');
  for(const {seed,q}of alt)compare('changed',seed,q);
 }else for(const addr of changed){
  const options=[];for(let i=0;i<n;i++)if(x.l.codes[i]===addr&&!seen.has(i))options.push(i);
  const count=Math.min(24,options.length);
  for(let i=0;i<count;i++)compare('changed',options[Math.floor((i+.5)*options.length/count)],i);
 }
 console.log(s,'seeds',seeds[s].length,'different rows',changed.size,'tested',result.filter(x=>x.scene===s).length);
}
for(const s of Object.keys(seeds))test(s);
fs.writeFileSync(out+'/points.json',JSON.stringify(result));
for(const group of ['legacy','ray','changed']){
 const a=result.filter(r=>r.group===group);
 console.log(group,a.length,a.filter(v=>v.order).length,a.filter(v=>v.events).length,Math.min(...a.map(v=>v.iou)));
}
