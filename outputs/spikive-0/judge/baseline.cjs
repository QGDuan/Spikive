'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Regenerate V0.0 from the unmodified pre-release local workstation packets.
const fs=require('node:fs'),P=require('node:path'),A=require('node:assert/strict'),vm=require('node:vm'),z=require('node:zlib');
const J=__dirname,O=P.resolve(J,'../..'),R=O+'/gsn-v33s-release/ray',D=(_spData+'/spikive-0/judge');
const lib=require(R+'/worker29.js'),pick=require(O+'/gsn-v18/robot/picker.node'),{pixelRay}=require(O+'/gsn-v19/runtime/camera.cjs');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const read=p=>fs.readFileSync(p),json=p=>JSON.parse(read(p));
const folders={main:'judge',confirm:'judge/confirm',clock:'timejudge'};
const S=process.argv[2],key=S+'-sam2',batches=Object.keys(folders),T=O+'/spikive-v33';
const ctx={};ctx.window=ctx;
for(const f of ['boot12','boot33','graph18'])vm.runInNewContext(read(R+'/'+f+'.js').toString(),ctx);
const boot=ctx.BOOT,data=ctx.GSN29,graphs=vm.runInNewContext('Graph18',ctx);
const archive=json(T+'/masked-main/'+S+'.json').methods.W14;
const n=archive.n;
function dataBlob(dir,m){
 const pieces=m.parts.map((name,i)=>{const p=read(P.join(R,dir,name));if(m.pieces)A.equal(sha(p),m.pieces[i]);return p});
 const buf=Buffer.concat(pieces);A.equal(buf.length,m.packed);A.equal(sha(buf),m.sha);
 const bytes=new Uint8Array(z.inflateSync(buf));A.equal(bytes.length,m.raw);return bytes
}
function first(){
 const decode=k=>lib.decodeArrays(boot.packs[k],dataBlob('data10',boot.packs[k]));
 const g=decode(S+'-gs'),patch=decode(key+'-pose'),scene=lib.prepare(decode(S+'-geo'),g.order,boot.catalog[S]);
 const xyz=lib.poseModel(g,patch).xyz, picks=lib.posePicks(scene,patch);
 const f=lib.vector12(decode(key),n,g.order).f, adj=scene.adj, syn=boot.packs[key+'-syn'];
 const params=lib.unpackSynapse12(decode(key+'-syn'),n,g.order,syn);
 const m=graphs[key]; for(const [name,h]of m.input)A.equal(h,boot.packs[name].sha);
 return {xyz,adj,f,picks,...params,edges:dataBlob('',m),graph:m.graph,syn:syn.sha}
}
function expanded(){
 const m=data.w14[S], surf=data.surfaces[S];
 A.equal(m.n,n); A.equal(m.mode,'physical35'); A.equal(m.geometrySha,surf.geometrySha); A.equal(m.xyzSha,surf.xyzSha);
 const {xyz,adj,f,codes,W,temporal,end14}=lib.decodeArrays(m,dataBlob('w14d',m));
 A.equal(sha(f),m.fSha);A.equal(sha(xyz),m.xyzSha);
 const optical=lib.decodeArrays(surf,dataBlob(surf.dir,surf));
 A.equal(sha(optical.xyz),m.xyzSha);
 const picks={};for(let cam of data.catalog[S])picks[cam.view]=optical['pick'+cam.view];
 return {xyz,adj,f,codes,W,weights:Array.from(temporal),read14:Array.from(end14),picks,edges:dataBlob('w14d',m.edges),graph:m.graphSha,syn:m.sha}
}
function run(){
 const input=S.startsWith('d_')?expanded():first();
 const {xyz,adj,f,codes,W,weights,read14,picks,edges,graph,syn}=input;
 for(let [name,arr] of Object.entries({xyz,adj,feature:f,codes,W}))A.equal(sha(arr),archive[name],name);
 A.deepEqual(Array.from(weights),archive.weights); A.deepEqual(Array.from(read14),archive.read14);
 const circuit=lib.makePure11({n,xyz,adj,codes,W,weights,read14},f,'learned-odds');
 A.ok(circuit.hydrate18(edges));A.equal(sha(circuit.d.local),graph);
 const name=O+'/gsn-v35/current/'+S+'/sam2',meta=json(name+'.json'),model=read(name+'.ply');
 A.equal(meta.ply_sha,sha(model));A.equal(n,meta.n);A.equal(model.length,meta.header+440*n);
 const tree=pick.prepare(model.subarray(meta.header)),cams=json(T+'/judge/cameras.json')[S];
 const mapping=new Map(cams.map(c=>[c.view,c]));
 const log={scene:S,n,source:meta.ply_sha,syn,graph,worker:sha(read(R+'/worker29.js')),binding:{xyz:sha(xyz),feature:sha(f),adj:sha(adj),codes:sha(codes),W:sha(W)},batches:{},rays:[]};
 const ordered=[];
 for(const b of batches){
   const seeds=json(J+'/seeds/'+b+'.json')[S],plan=json(T+'/'+folders[b]+'/objects.json').ok[S],out=[];
   A.equal(plan.length,seeds.length);
   for(let i=0;i<seeds.length;i++){
     const seed=seeds[i],p=plan[i];A.equal(seed,p.seed);
     for(const q of [p,...p.alt]){
        const view=q.view??q.src,cam=mapping.get(view),x=q.x,y=q.y,ray=pixelRay({view,x,y},mapping,true);
        const [id]=pick.pick(tree,ray.frame,false);
        A.equal(id,q===p?seed:q.peak);
        const browser=picks[view]?.[cam.size[0]*y+x];
        log.rays.push({batch:b,scene:S,i,source:+(p===q),view,x,y,seed,legacy:id,main_seed:p.new_seed,matched:+(id===seed),browser:browser??'',page_match:browser===undefined?'':+(browser===id)});
     }
     const t=performance.now(),u=process.cpuUsage(),r=circuit.predict(seed),ms=performance.now()-t,du=process.cpuUsage(u);
     const a=Buffer.alloc(Math.ceil(n/8));for(let j of r.ids)a[j>>3]|=128>>(j&7);out.push(a);
     const item={batch:b,scene:S,i,seed,n:r.ids.length,sha:sha(r.ids),member:sha(a),ms,cpu_ms:(du.system+du.user)/1000,propagate_ms:r.propagateMs,waves:r.waves.length,...r.events};
     A.equal(r.ids[0],seed);
     if(b==='main'){
        const prev=archive.results[i];A.equal(prev.sha,item.sha);A.equal(prev.seed,seed);A.equal(prev.selected,item.n);
        for(const k of ['waves','same','cross','stop','wait','touched','events','terminal'])A.equal(item[k],prev[k])
     }
     ordered.push(Buffer.from(r.ids.buffer,r.ids.byteOffset,r.ids.byteLength));(log.batches[b]??=[]).push(item);
   }
   fs.writeFileSync(D+'/base/'+b+'/'+S+'.bin',Buffer.concat(out));
 }
 const ord=Buffer.concat(ordered);
 log.order=sha(ord);fs.writeFileSync(D+'/ordered/'+S+'.i32',ord);
 fs.writeFileSync(J+'/base/'+S+'.json',JSON.stringify(log,null,1));
 console.log(S,log.rays.length,log.rays.filter(a=>a.page_match===0).length,log.rays.filter(a=>a.browser==='').length)
}
run()
