'use strict';
// Rebuild all W14 edges from the ORIGINAL 23 Dec V14 decoder. No call to a new compiler on that side.
const fs=require('node:fs'),P=require('node:path'),z=require('node:zlib'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const H=P.resolve(__dirname,'..'),O=P.dirname(H),N=O+'/gsn-v33',W=O+'/gsn-v14',U=O+'/gsn-v29/upgrade';
const root=fs.realpathSync(O+'/../local-gsn/current'),tag=P.basename(P.dirname(root)),out=H+'/identity/'+tag;
const read=p=>fs.readFileSync(p,'utf8'),json=p=>JSON.parse(read(p)),origin='http://127.0.0.1:8793/';
fs.mkdirSync(out,{recursive:true});
const provided={};async function get(k){
 const r=await fetch(origin+k,{cache:'no-store'});A.equal(r.status,200);A.equal(r.headers.get('x-gsn-release'),tag);
 const buf=Buffer.from(await r.arrayBuffer());A.equal(sha(buf),sha(fs.readFileSync(root+'/'+k)));provided[k]=sha(buf);return buf
}
const orig=require(W+'/ray/decode12.js'),now=require(root+'/worker29.js'),many=require(root+'/multi29.js').predictMany29;
const seeds=json(N+'/judge/legacy/seeds.json'),past=json(N+'/judge/legacy/live33/live.json').out.filter(o=>o.method==='W14');
async function blob(m,local,base=''){
 const b=Buffer.concat(await Promise.all(m.parts.map(f=>local?fs.readFileSync(local+'/'+base+f):get(base+f))));
 A.equal(sha(b),m.sha);A.equal(b.length,m.packed);const a=new Uint8Array(z.inflateSync(b));A.equal(a.length,m.raw);return a
}
const syn=l=>({codes:sha(l.codes),W:sha(l.W),t:sha(Float64Array.from(l.weights)),end:sha(Float64Array.from(l.read14))});
const recap=r=>({ordered:sha(Uint32Array.from(r.ids)),count:r.ids.length,waves:Array.from(r.waves),events:r.events});
async function core(s,old,prod,graph){
 const key=s+'-sam2',data=[],keys=[s+'-gs',s+'-geo',key+'-pose',key+'-syn',key];
 for(const [lib,b,path,worker]of [[orig,old,W+'/ray','decode12.js'],[now,prod,null,'worker29.js']]){
  const getArray=async k=>lib.decodeArrays(b.packs[k],await blob(b.packs[k],path,'data10/'));
  const g=await getArray(keys[0]),shared=lib.prepare(await getArray(keys[1]),g.order,b.catalog[s]),patch=await getArray(keys[2]);
  const xyz=lib.poseModel(g,patch).xyz,picks=lib.posePicks(shared,patch),meta=b.packs[key+'-syn'],n=meta.n;
  const l=lib.unpackSynapse12(await getArray(keys[3]),n,g.order,meta),f=lib.vector12(await getArray(key),n,g.order).f;
  A.equal(meta.method,'srisk8');A.equal(meta.style,'odds');A.equal(meta.levels,255);
  const src=read((path||root)+'/'+worker),fixed=JSON.parse(src.match(/const frozen14=(.*);/)[1])[key];
  const valid=fixed.field===b.packs[key].sha&&fixed.adjacency===b.packs[keys[1]].sha&&fixed.appearance===b.packs[keys[0]].sha;
  const net=lib.makePure11({n,xyz,adj:shared.adj,topology:shared.topology,...l,histogram14:valid?fixed.values:null},f,'learned-'+meta.style);
  if(path)net.finish();else A.ok(net.hydrate18(await blob(graph[key],null)));
  const h={xyz:sha(xyz),adj:sha(shared.adj),feature:sha(f),...syn(l),graph:sha(net.d.local),row:sha(net.d.row)};
  A.equal(h.W,meta.sourceW);A.equal(h.codes,meta.sourceIx);A.equal(meta.featureSha,json(W+'/ply/'+s+'/sam2.json').feature_sha);
  const queries=seeds[s].map(x=>x.seed).concat(Array.from({length:32},(_,i)=>Math.floor(n*(i+.5)/32)));
  const results=queries.map(id=>recap(path?net.predict(id):many(net,[{id,label:1}])));
  const front=seeds[s].map(q=>{const cam=b.catalog[s].find(c=>q.src===c.view);return cam?picks[q.src][cam.size[0]*q.y+q.x]:null});
  data.push({n,valid,h,front,pack:b.packs[key].sha,weights:meta.sha,results});
 }
 const [a,b]=data;const matched=seeds[s].map((q,i)=>({q:q.q,seed:q.seed,code:a.results[i].ordered===b.results[i].ordered,archive:b.results[i].ordered===past.find(v=>v.scene===s&&v.q===q.q).ids,oldPick:a.front[i],webPick:b.front[i]}));
 const row={scene:s,n:a.n,raw:a.h,live:b.h,frozen:[a.valid,b.valid],featurePackage:[a.pack,b.pack],synPackage:[a.weights,b.weights],hashesEqual:JSON.stringify(a.h)===JSON.stringify(b.h),clicks:matched,agreement:a.results.map((x,i)=>JSON.stringify(x)===JSON.stringify(b.results[i])),original:a.results,web:b.results};
 fs.writeFileSync(out+'/'+s+'.json',JSON.stringify(row));console.log(s,row.hashesEqual,matched.filter(x=>x.code).length,matched.length,row.agreement.filter(Boolean).length,JSON.stringify(Object.keys(a.h).filter(k=>a.h[k]!==b.h[k])));
}
async function extra(s,m){
 const a=now.decodeArrays(m,await blob(m,null,'w14d/')),n=m.n,{xyz,adj,codes,W,temporal,end14}=a;
 const f=a.f||now.vector12({books:a.books,codes:a.fc},n,Uint32Array.from({length:n},(_,i)=>i)).f;
 const opt={n,xyz,adj,codes,W,weights:Array.from(temporal),read14:Array.from(end14)};
 const fit=U+'/w14/models/',base=json(U+'/w14/ray/manifest.json')[s];
 A.equal(base.sha,m.sha);A.equal(sha(f),m.fSha);A.equal(sha(xyz),m.xyzSha);
 const t=json(fit+'time12/'+s+'_sam2.json'),end=json(fit+'end14/'+s+'_sam2.json');
 A.equal(t.feature_sha,m.featureSha);A.equal(t.xyz_sha,m.xyzSha);A.equal(t.adj_sha,sha(adj));A.deepEqual(t.w,opt.weights);A.deepEqual(end.sphere,opt.read14);
 const before=orig.makePure11(opt,f,'learned-odds');before.finish();
 const live=now.makePure11(opt,f,'learned-odds');A.ok(live.hydrate18(await blob(m.edges,null,'w14d/')));
 const left=sha(before.d.local),right=sha(live.d.local);A.equal(right,m.graphSha);
 const seeds=Array.from({length:32},(_,i)=>Math.floor(n*(i+.5)/32));
 const old=seeds.map(i=>recap(before.predict(i))),cur=seeds.map(id=>recap(many(live,[{id,label:1}])));
 const checks=old.map((x,i)=>JSON.stringify(x)===JSON.stringify(cur[i]));
 fs.writeFileSync(out+'/'+s+'.json',JSON.stringify({scene:s,n,raw:left,live:right,agreement:checks,old,cur,f:sha(f),source:m.featureSha,sha:m.sha,...syn(opt)}));
 console.log(s,left===right,checks.filter(Boolean).length)
}
(async()=>{
 for(const k of ['worker29.js','multi29.js','dataset29.js','boot12.js','boot33.js','graph18.js','lineage32.js'])await get(k);
 const boot=p=>JSON.parse(read(p+'/boot12.js').trim().slice(12,-1));
 const g=JSON.parse(read(root+'/graph18.js').trim().slice(14,-1)),old=boot(W+'/ray'),prod=boot(root),ext=JSON.parse(read(root+'/boot33.js').split('\n')[0].slice(13,-1));
 for(const s of Object.keys(seeds))await core(s,old,prod,g);
 for(const [s,m]of Object.entries(ext.w14))await extra(s,m);
 A.equal(root,fs.realpathSync(O+'/../local-gsn/current'));
 fs.writeFileSync(out+'/proof.json',JSON.stringify({tag,provided,old:sha(fs.readFileSync(W+'/ray/decode12.js')),current:provided['worker29.js']},null,1))
})().catch(e=>{console.error(e);process.exitCode=1});
